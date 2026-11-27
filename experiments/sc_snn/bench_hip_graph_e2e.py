"""Head-to-Head Zero-Python-Overhead HIP-Graph E2E Decode Benchmark on AMD Radeon VII (gfx906).

Benchmarks BOTH Qwen2.5-1.5B and Qwen2.5-7B-Instruct across:
  - FP16 custom GEMV (1.5B)
  - Q4_0 unrotated (4.500 bpw)
  - H-W4A16-SYM (4.125 bpw, exact bit-matched & kernel-matched scalar control)
  - H-W4A16-ASYM (4.250 bpw, identically-optimized asymmetric scalar control)
  - SF-2D-64 g=128 (4.125 bpw, both fp16 and w8a16 lm_head)
  - SF-2D-64 g=32  (4.500 bpw, exact Q4_0 bit-match, w8a16 lm_head)

Measures median of 5 runs at tg128 (from short prompt AND from 512-token context),
true peak VRAM (torch.cuda.max_memory_allocated), active HBM2 bytes/token, and sample generations.
Saves to experiments/sc_snn/results/hip_graph_e2e_15b_7b.json.
"""

import gc
import json
import os
import statistics
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_graph_qwen2 import HipGraphQwen2Runner


def bench_model(model_path: str, label: str, include_fp16: bool):
    print(f"\n==================== {label} ====================")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prompt = "Explain why vector quantization in a Hadamard-rotated basis beats scalar quantization:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    long_prompt_ids = (prompt_ids * 40)[:512]

    hf_cpu = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, local_files_only=True)

    variants = []
    if include_fp16:
        variants.append(("HIP-Graph FP16 (16.0b)", "fp16", "fp16"))
    variants += [
        ("HIP-Graph Q4_0 (4.50b, w8 lmh)",          "q4_0",        "w8a16"),
        ("HIP-Graph H-W4A16-SYM (4.125b, w8 lmh)",  "w4sym_g128",  "w8a16"),
        ("HIP-Graph H-W4A16-ASYM (4.250b, w8 lmh)", "w4asym_g128", "w8a16"),
        ("HIP-Graph SF-2D-64 g=128 (4.125b, fp16)", "sf2d_g128",   "fp16"),
        ("HIP-Graph SF-2D-64 g=128 (4.125b, w8)",   "sf2d_g128",   "w8a16"),
        ("HIP-Graph SF-2D-64 g=32  (4.500b, w8)",   "sf2d_g32",    "w8a16"),
    ]

    results = {}
    for name, kind, lm_mode in variants:
        gc.collect()
        torch.cuda.empty_cache()

        t_pack = time.time()
        runner = HipGraphQwen2Runner(hf_cpu, kind=kind, max_seq=1024, lm_head_mode=lm_mode, device="cuda")
        runner.capture_graph()
        pack_sec = round(time.time() - t_pack, 1)

        # Measure true inference peak VRAM (after packing scratch is released!)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        wt_total_gb = runner.weight_bytes() / 1e9
        dec_bytes_gb = runner.decode_bytes_per_token() / 1e9

        # Warmup
        runner.generate_greedy(prompt_ids, n_new=16)

        # 5 reps at short prompt (tg128)
        tps_short = []
        sample_ids = None
        for _ in range(5):
            sample_ids, _, tps = runner.generate_greedy(prompt_ids, n_new=128)
            tps_short.append(tps)

        # 3 reps at ctx=512 (tg128)
        tps_ctx512 = []
        for _ in range(3):
            _, _, tps = runner.generate_greedy(long_prompt_ids, n_new=128)
            tps_ctx512.append(tps)

        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        med_s = statistics.median(tps_short)
        med_512 = statistics.median(tps_ctx512)
        eff_gbs = dec_bytes_gb * med_s

        results[name] = {
            "kind": kind,
            "lm_head_mode": lm_mode,
            "tg128_tok_s": round(med_s, 2),
            "tg128_ms_per_tok": round(1000.0 / med_s, 3),
            "tg128_all_reps": [round(x, 2) for x in tps_short],
            "ctx512_tg128_tok_s": round(med_512, 2),
            "decode_bytes_gb": round(dec_bytes_gb, 3),
            "total_weight_gb": round(wt_total_gb, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "eff_hbm_gbs": round(eff_gbs, 1),
            "pack_sec": pack_sec,
            "sample_text": tok.decode(sample_ids[:20]),
        }
        print(
            f"  {name:42s} | tg128={med_s:6.2f} tok/s ({1000/med_s:5.2f}ms) | "
            f"ctx512={med_512:6.2f} tok/s | DecB={dec_bytes_gb:.2f}GB | "
            f"InfVRAM={peak_gb:.2f}GB | EffBW={eff_gbs:5.1f} GB/s",
            flush=True,
        )
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    del hf_cpu
    gc.collect()
    return results


def main():
    p15 = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323")
    p7b = "/home/james/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "Qwen2.5-1.5B": bench_model(p15, "Qwen/Qwen2.5-1.5B", include_fp16=True),
        "Qwen2.5-7B-Instruct": bench_model(p7b, "Qwen/Qwen2.5-7B-Instruct", include_fp16=False),
    }
    p = "experiments/sc_snn/results/hip_graph_e2e_15b_7b.json"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved", p)


if __name__ == "__main__":
    main()
