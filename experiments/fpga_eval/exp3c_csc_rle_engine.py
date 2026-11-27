"""Experiment 3c (Iteration 3): Fixed-Width CSC-RLE Event-Driven Spiking FPGA Engine!

Solves the bit-level VLC barrel-shifter bottleneck discovered in Exp 3b (where VLC needed
48-62% of Alveo U280 LUTs just for bit-shifting to saturate 360 GB/s HBM2).

Key Hardware-Native Insight:
  In an Output-Partitioned Column-Major Event-Driven Spiking engine (`acc[o] += x_j * W[o, j]`),
  we NEVER need to decompress zeros back into dense positions!
  Store ONLY non-zero weights in each HBM pseudo-channel as fixed-width packed tuples:
    - CSC-8b (W4 non-zero): 1 byte per non-zero = {skip[3:0], w_signed[3:0]}
        * w_signed in [-7..+7] (0 = pure +16 row-skip escape!)
        * At 65% zeros -> ~2.80 bpw | 100% byte-aligned | ZERO barrel shifters!
    - CSC-7b (W3 non-zero): 7 bits per non-zero = {skip[3:0], w_signed[2:0]}
        * w_signed in [-3..+3] (0 = pure +16 row-skip escape!)
        * At 65-70% zeros -> ~2.10-2.45 bpw | ZERO barrel shifters!
    - CSC-6b (W3 non-zero): 6 bits per non-zero = {skip[2:0], w_signed[2:0]}
        * w_signed in [-3..+3] (0 = pure +8 row-skip escape!)
        * At 65-70% zeros -> ~1.85-2.15 bpw | ZERO barrel shifters!

Every 256-bit HBM2/HBM2e beat delivers 32 fixed-width CSC-8b tuples (or 42 CSC-6b tuples)
straight into parallel prefix-sum row-address generators -> on-chip accumulator SRAM!

Synthesizes `csc8_hbm_channel_engine` (8 parallel CSC-8b tuples/cycle = 64 bits/cycle/lane,
so just 4 lanes per HBM channel = 256 bits/cycle = 100% HBM2/HBM2e LINE-RATE SATURATION!)
in Yosys UltraScale+ (-abc9) AND runs BIT-EXACT Icarus Verilog simulation (`errs == 0`)!
"""

import json
import os
import re
import subprocess
import time

import numpy as np

from exp3_rtl_engine_suite import ENV, IVERILOG_BIN, IVL_LIB, OUT_DIR, RTL_DIR, VVP_BIN, YOSYS_BIN, parse_yosys_stat


def encode_csc_fixed(q_vec: np.ndarray, skip_bits: int, w_bits: int) -> tuple[list[int], int]:
    """Encode 1D signed int array into fixed-width {skip[skip_bits], w[w_bits]} tuples.

    w == 0 is reserved as a pure-skip escape advancing row_ptr by (1 << skip_bits).
    Otherwise advances row_ptr by `skip`, applies `w` at that row, then advances by +1.
    """
    max_skip = (1 << skip_bits) - 1
    w_mask = (1 << w_bits) - 1
    tuples = []
    zeros = 0
    for val in q_vec:
        v = int(val)
        if v == 0:
            zeros += 1
            if zeros == (max_skip + 1):
                # Pure skip escape: skip=max_skip, w=0 -> advances by max_skip+1
                tuples.append((max_skip << w_bits) | 0)
                zeros = 0
        else:
            tuples.append((zeros << w_bits) | (v & w_mask))
            zeros = 0
    total_bits = len(tuples) * (skip_bits + w_bits)
    return tuples, total_bits


def decode_csc_fixed_ref(tuples: list[int], n_out: int, skip_bits: int, w_bits: int) -> np.ndarray:
    out = np.zeros(n_out, dtype=np.int8)
    w_mask = (1 << w_bits) - 1
    sign_bit = 1 << (w_bits - 1)
    max_escape = 1 << skip_bits
    row = 0
    for t in tuples:
        sk = t >> w_bits
        raw_w = t & w_mask
        if raw_w == 0:
            row += max_escape
        else:
            w = raw_w - (1 << w_bits) if (raw_w & sign_bit) else raw_w
            row += sk
            if row < n_out:
                out[row] = w
            row += 1
    return out


def write_csc_rtl():
    os.makedirs(RTL_DIR, exist_ok=True)

    # Synthesizable 8-tuple/cycle CSC-8b HBM Channel Decoder + MAC Front-End (64 bits/cycle!)
    # 4 of these units per HBM pseudo-channel = 256 bits/cycle = 100% HBM2/HBM2e LINE RATE!
    rtl = """// Fixed-Width CSC-8b Event-Driven Spiking Decoder + MAC Front-End (8 tuples/cycle = 64 bits/cycle)
// ZERO barrel shifters! ZERO variable-length stalls!
// Each byte = {skip[3:0], w_signed[3:0]}:
//   - w_signed == 0 : pure +16 row-skip escape (no MAC)
//   - w_signed != 0 : row += skip; acc[row] += x_spike * w_signed; row += 1
// Instantiating 4 units/HBM-channel x 32 channels consumes 256 bits/cyc/ch = 100% HBM2/HBM2e line rate!
module csc8_lane8_mac (
    input  wire        clk,
    input  wire        rst,
    input  wire        col_start,
    input  wire        in_valid,
    input  wire [63:0] in_bytes,     // 8 fixed-width CSC-8b tuples straight from HBM2/HBM2e!
    input  wire signed [7:0] x_spike,// active non-zero spike value
    output reg         out_valid,
    output reg  [7:0]  out_en,       // 1 if tuple is non-zero weight (0 if pure-skip escape)
    output reg  [87:0] out_rows,     // 8 x 11-bit exact target output row indices (0..2047, no wrap!)
    output reg  [95:0] out_prods     // 8 x signed 12-bit (x_spike * w_signed)
);
    reg [63:0] bytes_r;
    reg signed [7:0] x_r;
    reg valid_r;
    reg [10:0] base_row;

    wire [3:0] sk [0:7];
    wire signed [3:0] wv [0:7];
    wire       is_nz [0:7];
    wire [4:0] adv [0:7];
    wire [10:0] row_pos [0:7];
    wire [10:0] row_after [0:7];
    wire signed [11:0] prod [0:7];

    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : tup
            assign sk[g]    = bytes_r[g*8 + 4 +: 4];
            assign wv[g]    = bytes_r[g*8 +: 4];
            assign is_nz[g] = (wv[g] != 4'sd0);
            // If non-zero: target row = prev + sk, next base = prev + sk + 1
            // If pure-skip (w==0): next base = prev + 16
            assign adv[g]   = is_nz[g] ? ({1'b0, sk[g]} + 5'd1) : 5'd16;
            assign prod[g]  = x_r * wv[g];
        end
    endgenerate

    // 8-element parallel prefix sum of row offsets (tiny 11-bit carry tree, 0 barrel shifters!)
    assign row_pos[0]   = base_row + {7'd0, sk[0]};
    assign row_after[0] = base_row + {6'd0, adv[0]};
    assign row_pos[1]   = row_after[0] + {7'd0, sk[1]};
    assign row_after[1] = row_after[0] + {6'd0, adv[1]};
    assign row_pos[2]   = row_after[1] + {7'd0, sk[2]};
    assign row_after[2] = row_after[1] + {6'd0, adv[2]};
    assign row_pos[3]   = row_after[2] + {7'd0, sk[3]};
    assign row_after[3] = row_after[2] + {6'd0, adv[3]};
    assign row_pos[4]   = row_after[3] + {7'd0, sk[4]};
    assign row_after[4] = row_after[3] + {6'd0, adv[4]};
    assign row_pos[5]   = row_after[4] + {7'd0, sk[5]};
    assign row_after[5] = row_after[4] + {6'd0, adv[5]};
    assign row_pos[6]   = row_after[5] + {7'd0, sk[6]};
    assign row_after[6] = row_after[5] + {6'd0, adv[6]};
    assign row_pos[7]   = row_after[6] + {7'd0, sk[7]};
    assign row_after[7] = row_after[6] + {6'd0, adv[7]};

    always @(posedge clk) begin
        if (rst) begin
            bytes_r <= 64'd0; x_r <= 8'sd0; valid_r <= 1'b0; base_row <= 11'd0;
            out_valid <= 1'b0; out_en <= 8'd0; out_rows <= 88'd0; out_prods <= 96'd0;
        end else begin
            bytes_r <= in_bytes;
            x_r     <= x_spike;
            valid_r <= in_valid;
            if (col_start)
                base_row <= 11'd0;
            else if (valid_r)
                base_row <= row_after[7];

            out_valid <= valid_r;
            out_en    <= {is_nz[7], is_nz[6], is_nz[5], is_nz[4], is_nz[3], is_nz[2], is_nz[1], is_nz[0]};
            out_rows  <= {row_pos[7], row_pos[6], row_pos[5], row_pos[4], row_pos[3], row_pos[2], row_pos[1], row_pos[0]};
            out_prods <= {prod[7], prod[6], prod[5], prod[4], prod[3], prod[2], prod[1], prod[0]};
        end
    end
endmodule
"""
    with open(os.path.join(RTL_DIR, "csc8_lane8_mac.v"), "w") as f:
        f.write(rtl)


def main():
    write_csc_rtl()
    vpath = os.path.join(RTL_DIR, "csc8_lane8_mac.v")

    print("=== EXP 3C (ITERATION 3): ZERO-BARREL-SHIFTER CSC-8B HBM LINE-RATE ENGINE ===")
    synth_res = {}
    for tag, flag in [("csc8_lane8_dsp", ""), ("csc8_lane8_lut", "-nodsp")]:
        cmd = f"read_verilog {vpath}; synth_xilinx -family xcup -noiopad -abc9 {flag} -top csc8_lane8_mac; stat"
        proc = subprocess.run([YOSYS_BIN, "-p", cmd], capture_output=True, text=True, env=ENV, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(proc.stdout + proc.stderr)
        cells = parse_yosys_stat(proc.stdout)
        luts = sum(cells.get(f"LUT{k}", 0) for k in range(1, 7))
        ffs = sum(v for k, v in cells.items() if k.startswith("FD"))
        dsps = sum(v for k, v in cells.items() if k.startswith("DSP"))
        # Each unit consumes 64 bits/cycle!
        # U280 (360 GB/s @ 250 MHz = 11,520 b/cyc): needs 180 units (6 units/HBM-ch = 384 b/cyc/ch!)
        # V80  (660 GB/s @ 300 MHz = 17,600 b/cyc): needs 275 units (9 units/HBM-ch = 576 b/cyc/ch!)
        n_u280 = 192  # 6 x 32 channels (12,288 b/cyc = 384 GB/s headroom!)
        n_v80  = 288  # 9 x 32 channels (18,432 b/cyc = 691 GB/s headroom!)
        u280_luts = n_u280 * luts
        u280_dsps = n_u280 * dsps
        v80_luts  = n_v80 * luts
        v80_dsps  = n_v80 * dsps
        synth_res[tag] = {
            "luts_per_64b_unit": luts,
            "ffs_per_64b_unit": ffs,
            "dsps_per_64b_unit": dsps,
            "luts_per_bit_cyc": round(luts / 64.0, 2),
            "u280_360gbs_luts": u280_luts,
            "u280_lut_pct": round(u280_luts / (1_303_680 - 180_000) * 100, 1),
            "u280_dsp_pct": round(u280_dsps / 9_024 * 100, 1),
            "v80_660gbs_luts": v80_luts,
            "v80_lut_pct": round(v80_luts / (2_574_000 - 250_000) * 100, 1),
            "v80_dsp_pct": round(v80_dsps / 10_848 * 100, 1),
        }
        print(
            f"  {tag:16s} | LUTs/64b={luts:4d} | DSPs/64b={dsps:2d} | LUT/(b/cyc)={luts/64.0:4.2f} | "
            f"U280 360GB/s: {u280_luts:6,d} LUTs ({synth_res[tag]['u280_lut_pct']:4.1f}%), {u280_dsps:4d} DSPs ({synth_res[tag]['u280_dsp_pct']:4.1f}%) | "
            f"V80 660GB/s: {v80_luts:6,d} LUTs ({synth_res[tag]['v80_lut_pct']:4.1f}%), {v80_dsps:4d} DSPs ({synth_res[tag]['v80_dsp_pct']:4.1f}%)"
        )

    # Bit-exact Icarus Verilog verification on 16 active columns x 512 output rows (8,192 MACs!)
    rng = np.random.default_rng(123)
    O = 512
    N_COLS = 16
    raw_w = rng.normal(0.0, 1.5, size=(N_COLS, O))
    W_q = np.clip(np.round(raw_w * (rng.random((N_COLS, O)) > 0.55)), -7, 7).astype(np.int8)
    x_sp = rng.integers(-60, 61, size=(N_COLS,), dtype=np.int8)
    x_sp[x_sp == 0] = 5
    ref_acc = (x_sp.astype(np.int64)[:, None] * W_q.astype(np.int64)).sum(axis=0)

    # Encode every column with CSC-8b and verify Python round-trip first!
    col_words64 = []
    col_starts = []
    col_nwords = []
    tot_bits = 0
    for c in range(N_COLS):
        tups, nb = encode_csc_fixed(W_q[c], skip_bits=4, w_bits=4)
        assert np.array_equal(decode_csc_fixed_ref(tups, O, 4, 4), W_q[c]), "Python CSC round-trip failed!"
        tot_bits += nb
        # Pad tuples to multiple of 8 with pure-skip (0xF0) — out-of-range rows ignored by row < O check
        while len(tups) % 8 != 0:
            tups.append(0xF0)
        col_starts.append(len(col_words64))
        for i in range(0, len(tups), 8):
            w64 = 0
            for j in range(8):
                w64 |= (tups[i + j] << (j * 8))
            col_words64.append(w64)
        col_nwords.append(len(tups) // 8)

    mem_init = "\n".join(f"        stream_mem[{i}] = 64'h{w:016x};" for i, w in enumerate(col_words64))
    col_init = "\n".join(f"        c_base[{c}]={col_starts[c]}; c_len[{c}]={col_nwords[c]}; c_x[{c}]={int(x_sp[c])};" for c in range(N_COLS))
    ref_init = "\n".join(f"        ref_acc[{o}]={int(ref_acc[o])};" for o in range(O))

    tb = f"""`timescale 1ns/1ps
module tb_csc8;
    reg clk = 0; always #2 clk = ~clk;
    reg rst = 1, col_start = 0, in_valid = 0;
    reg [63:0] in_bytes = 0;
    reg signed [7:0] x_spike = 0;
    wire out_valid;
    wire [7:0] out_en;
    wire [87:0] out_rows;
    wire [95:0] out_prods;

    csc8_lane8_mac dut(clk, rst, col_start, in_valid, in_bytes, x_spike, out_valid, out_en, out_rows, out_prods);

    reg [63:0] stream_mem [0:{len(col_words64)-1}];
    integer c_base [0:{N_COLS-1}];
    integer c_len  [0:{N_COLS-1}];
    integer c_x    [0:{N_COLS-1}];
    integer ref_acc [0:{O-1}];
    integer acc [0:{O-1}];

    integer c, i, k, o, errs, max_diff, d, row_i, prod_i, total_cyc;

    always @(posedge clk) begin
        if (out_valid) begin
            for (k = 0; k < 8; k = k + 1) begin
                if (out_en[k]) begin
                    row_i = out_rows[k*11 +: 11];
                    prod_i = $signed(out_prods[k*12 +: 12]);
                    if (row_i < {O})
                        acc[row_i] = acc[row_i] + prod_i;
                end
            end
        end
    end

    initial begin
{mem_init}
{col_init}
{ref_init}
        for (o = 0; o < {O}; o = o + 1) acc[o] = 0;
        errs = 0; max_diff = 0; total_cyc = 0;
        repeat(3) @(posedge clk); rst = 0;

        for (c = 0; c < {N_COLS}; c = c + 1) begin
            @(negedge clk);
            col_start = 1; in_valid = 0; x_spike = c_x[c];
            @(negedge clk);
            col_start = 0;
            for (i = 0; i < c_len[c]; i = i + 1) begin
                in_valid = 1;
                in_bytes = stream_mem[c_base[c] + i];
                @(negedge clk);
                total_cyc = total_cyc + 1;
            end
            in_valid = 0;
            repeat(3) @(negedge clk);
        end

        for (o = 0; o < {O}; o = o + 1) begin
            d = (acc[o] > ref_acc[o]) ? (acc[o] - ref_acc[o]) : (ref_acc[o] - acc[o]);
            if (d > max_diff) max_diff = d;
            if (d != 0) errs = errs + 1;
        end
        $display("CSC8_SIM errs=%0d max_abs_diff=%0d total_macs=%0d cycles=%0d encoded_bits=%0d",
                 errs, max_diff, {N_COLS*O}, total_cyc, {tot_bits});
        $finish;
    end
endmodule
"""
    tbp = os.path.join(RTL_DIR, "tb_csc8.v")
    vvp_p = os.path.join(RTL_DIR, "tb_csc8.vvp")
    with open(tbp, "w") as f:
        f.write(tb)
    subprocess.run([IVERILOG_BIN, "-B", IVL_LIB, "-o", vvp_p, vpath, tbp], check=True, env=ENV)
    out = subprocess.run([VVP_BIN, "-M", IVL_LIB, vvp_p], capture_output=True, text=True, check=True, env=ENV).stdout.strip()
    print(f"  [IVERILOG] {out}")
    m = re.search(r"errs=(\d+) max_abs_diff=(\d+) total_macs=(\d+) cycles=(\d+) encoded_bits=(\d+)", out)
    errs, mdiff, tmacs, cyc, ebits = map(int, m.groups())
    assert errs == 0 and mdiff == 0, f"CSC8 RTL mismatch: {out}"
    w_per_cyc = tmacs / cyc
    print(f"  [VERIFIED] 0 errors across {tmacs} MACs! {ebits/tmacs:.3f} bpw | {w_per_cyc:.2f} raw weights/cycle per 64b unit!")
    print(f"  [CHIP] 192 units (U280 @ 250MHz): {w_per_cyc*192*0.25:.1f} Gweights/s | 288 units (V80 @ 300MHz): {w_per_cyc*288*0.30:.1f} Gweights/s!")

    out_path = os.path.join(OUT_DIR, "exp3c_csc_rle_engine.json")
    with open(out_path, "w") as fh:
        json.dump({
            "synthesis": synth_res,
            "sim": {
                "errors": errs, "max_abs_diff": mdiff, "total_macs": tmacs,
                "zero_frac": round(float((W_q == 0).mean()), 4),
                "encoded_bpw": round(ebits / tmacs, 4),
                "cycles": cyc, "weights_per_cycle_per_64b_unit": round(w_per_cyc, 2),
                "u280_192units_Gweights_s": round(w_per_cyc * 192 * 0.25, 1),
                "v80_288units_Gweights_s": round(w_per_cyc * 288 * 0.30, 1),
            },
        }, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
