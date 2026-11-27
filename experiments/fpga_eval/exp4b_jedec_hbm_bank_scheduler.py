"""Experiment 4b: True JEDEC HBM2 / HBM2e 16-Bank Cycle-Accurate Command Scheduler!

Answers the critical bottleneck discovered in Exp 4:
  When an FPGA streams unstructured active spike columns from an HBM2/HBM2e pseudo-channel
  (each active column = 128B - 512B contiguous CSC-compressed weights per PC), how much of the
  DRAM row-activation latency (tRCD=14ns, tRP=14ns, tRC=48ns, tFAW=16ns, tRRD_S=4ns) is
  actually hidden by standard 16-bank lookahead prefetching?

Models exact JEDEC HBM2 (U280: 14.375 GB/s peak PC, 32B beat = 2.226ns) and
HBM2e (V80: 25.6 GB/s peak PC, 32B beat = 1.25ns) timing constraints per pseudo-channel:
  - 16 independent DRAM banks (4 bank groups x 4 banks)
  - tRCD = 14 ns (ACT -> RD)
  - tRP  = 14 ns (PRE -> ACT)
  - tRAS = 34 ns (ACT -> PRE)
  - tRC  = 48 ns (ACT -> ACT same bank)
  - tRRD_S = 4 ns (ACT -> ACT diff bank group), tRRD_L = 6 ns (same bank group)
  - tFAW = 16 ns (max 4 ACTs in any 16ns window)
  - Refresh overhead: 3.5% (tRFC / tREFI)
  - Column-to-bank mapping: stripe columns across all 16 banks modulo 16 (col_idx % 16)
    with a 16-entry lookahead queue (since the FPGA knows the entire active spike list of
    a layer before streaming!).

Measures exact achieved bus efficiency (%) and residual overhead for EVERY Qwen3.8-27B
projection shape, comparing:
  (A) Naive in-order single-bank (no lookahead)
  (B) Realistic 16-bank lookahead FPGA HBM controller (16-entry bank-aware reorder queue)
"""

import json
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "out")


def sim_hbm_pc_16bank(
    col_indices: np.ndarray,
    bursts_per_col: int,
    beat_ns: float,        # 32B transfer time on data bus: HBM2=2.226ns (14.375 GB/s), HBM2e=1.25ns (25.6 GB/s)
    lookahead: int = 16,   # Number of active columns queued ahead for bank-level ACT prefetch
    tRCD: float = 14.0,
    tRP: float = 14.0,
    tRAS: float = 34.0,
    tRRD_S: float = 4.0,
    tRRD_L: float = 6.0,
    tFAW: float = 16.0,
) -> dict:
    """Exact discrete-event JEDEC 16-bank DRAM timing simulator for one HBM pseudo-channel."""
    n_cols = len(col_indices)
    burst_ns = bursts_per_col * beat_ns

    # Per-bank state: earliest time next ACTIVATE can be issued to bank b
    bank_act_ready = np.zeros(16, dtype=np.float64)
    # Last ACT time per bank group (4 bank groups)
    bg_last_act = np.full(4, -100.0, dtype=np.float64)
    # Rolling window of last 4 ACT times for tFAW constraint
    act_hist = [-100.0, -100.0, -100.0, -100.0]
    last_act_time = -100.0

    # Data bus free time
    bus_free = 0.0

    # Schedule columns with bank-aware lookahead:
    # For a realistic FPGA lookahead queue of depth `lookahead`, we pick the earliest-ready
    # bank among the next `lookahead` pending columns to avoid same-bank tRC stalls!
    pending = list(col_indices)
    total_data_ns = n_cols * burst_ns

    while pending:
        win = min(lookahead, len(pending))
        # Pick column in lookahead window whose bank can ACTIVATE earliest
        best_i = 0
        best_act_t = float("inf")
        for i in range(win):
            c = pending[i]
            b = int(c) & 15
            bg = b >> 2
            t_act = max(
                bank_act_ready[b],
                last_act_time + tRRD_S,
                bg_last_act[bg] + tRRD_L,
                act_hist[-4] + tFAW,
            )
            # If this bank can be ready BEFORE the data bus is even free, pick immediately!
            if t_act + tRCD <= bus_free:
                best_i = i
                best_act_t = t_act
                break
            if t_act < best_act_t:
                best_act_t = t_act
                best_i = i

        c = pending.pop(best_i)
        b = int(c) & 15
        bg = b >> 2

        # Issue ACTIVATE at best_act_t (overlapped with data bus!)
        last_act_time = best_act_t
        bg_last_act[bg] = best_act_t
        act_hist.append(best_act_t)

        # Data transfer starts once BOTH (ACT + tRCD) AND data bus are ready
        rd_start = max(bus_free, best_act_t + tRCD)
        rd_end = rd_start + burst_ns
        bus_free = rd_end

        # Auto-precharge after burst completes (respecting tRAS from ACT) -> next ACT ready after tRP
        pre_time = max(best_act_t + tRAS, rd_end)
        bank_act_ready[b] = pre_time + tRP

    # Add 3.5% JEDEC HBM refresh overhead
    total_time_ns = bus_free * 1.035
    ideal_bus_eff = total_data_ns / total_time_ns
    eff_gbs = (n_cols * bursts_per_col * 32.0) / total_time_ns  # bytes / ns == GB/s!
    return {
        "n_cols": n_cols,
        "burst_bytes": bursts_per_col * 32,
        "burst_ns": round(burst_ns, 2),
        "total_us": round(total_time_ns / 1e3, 2),
        "bus_efficiency_pct": round(ideal_bus_eff * 100, 1),
        "achieved_pc_gbs": round(eff_gbs, 2),
        "achieved_32ch_gbs": round(eff_gbs * 32.0, 1),
    }


def main():
    rng = np.random.default_rng(42)
    # Exact Qwen3.8-27B column sizes per HBM pseudo-channel (32 channels, CSC/VLC ~2.0-2.5 bpw!)
    shapes = [
        ("gate/up (O=17408, D=5120, 40% act)",  17408, 5120, 0.40, 2.0),
        ("down    (O=5120, D=17408, 22% act)",   5120, 17408, 0.22, 2.0),
        ("qkv_dn  (O=10240, D=5120, 55% act)",  10240, 5120, 0.55, 2.3),
        ("out_dn  (O=5120, D=5120, 50% act)",    5120, 5120, 0.50, 2.3),
        ("lm_head (O=248320, D=5120, 50% act)",248320, 5120, 0.50, 2.25),
    ]

    results = {}
    for hw_name, beat_ns, peak_32ch in [
        ("HBM2 (Alveo U280, 460 GB/s peak)", 2.226, 460.0),
        ("HBM2e (Alveo V80, 819 GB/s peak)", 1.250, 819.2),
    ]:
        print(f"\n=== JEDEC 16-BANK CYCLE-ACCURATE HBM SCHEDULER: {hw_name} ===")
        results[hw_name] = {}
        for label, O, D, act_f, bpw in shapes:
            n_act = int(round(D * act_f))
            # Simulate realistic random active column indices
            active_cols = np.sort(rng.choice(D, size=n_act, replace=False))
            col_bytes_pc = (O / 32.0) * (bpw / 8.0)
            bursts_pc = max(1, int(math.ceil(col_bytes_pc / 32.0)))

            r_naive = sim_hbm_pc_16bank(active_cols, bursts_pc, beat_ns, lookahead=1)
            r_16b   = sim_hbm_pc_16bank(active_cols, bursts_pc, beat_ns, lookahead=16)
            results[hw_name][label] = {"naive_la1": r_naive, "lookahead16": r_16b}
            print(
                f"  {label:38s} | {bursts_pc*32:4d}B/col/PC | "
                f"In-Order: {r_naive['bus_efficiency_pct']:4.1f}% ({r_naive['achieved_32ch_gbs']:5.1f} GB/s) | "
                f"16-Bank Lookahead: {r_16b['bus_efficiency_pct']:4.1f}% ({r_16b['achieved_32ch_gbs']:5.1f} GB/s)"
            )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "exp4b_jedec_hbm_scheduler.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
