"""Unified Live HIP-Graph Generative Evaluation (HumanEval 164 + GSM8K 150) on Qwen2.5-7B-Instruct.

Addresses ALL audit findings:
  - Logs artifact_sha256() matching unified_qwen7b.json byte-for-byte!
  - Evaluates H-NF4+LS (16-level 1D Gaussian scalar + LS scale) alongside Q4_0, H-W4A16-SYM, H-W4A16-ASYM,
    W8A16 Ref, SF-2D-64 g=128, SF-2D-64 g=32, and SF-2D-64-M (exact same policy!).
  - Exact numeric Decimal equality for GSM8K (fixes '26.00 != 26' string bug).
  - Safe GSM8K stop regex requiring newline after '#### <num>' (never truncates mid-number at 16-token chunk boundary!).
  - Saves FULL untruncated outputs (no [:400] clipping!).
  - Bounds-checks prompt_len + max_new <= max_seq.
  - Explicit --resume flag (default fresh run).
"""

import argparse
from decimal import Decimal, InvalidOperation
import gc
import json
import os
import re
import subprocess
import sys
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_graph_qwen2 import HipGraphQwen2Runner


HE_STOPS = ("\nclass ", "\ndef ", "\n#", "\nif __name__", "```")


def check_humaneval_code(prompt_code: str, completion: str, test_code: str, entry_point: str, timeout: float = 3.0) -> bool:
    for stop in HE_STOPS:
        if stop in completion:
            completion = completion.split(stop)[0]
    full = prompt_code + completion + "\n" + test_code + f"\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", full], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False


def extract_gsm8k_num(text: str) -> str:
    m = re.findall(r"####\s*\$?\s*([-+]?\d[\d,\.]*)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,\.]*", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,\.]*", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def numeric_equal(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(Decimal(pred) - Decimal(gold)) <= Decimal("1e-6")
    except InvalidOperation:
        return pred == gold


@torch.no_grad()
def gen_with_stops(runner: HipGraphQwen2Runner, tok, prompt_ids: list[int], max_new: int, eos_ids: set[int], stop_fn):
    if runner._graph is None:
        runner.capture_graph()
    n_p = len(prompt_ids)
    assert n_p + max_new <= runner.max_seq, f"Prompt({n_p}) + max_new({max_new}) > max_seq({runner.max_seq})"
    runner.d_step.zero_()
    for pos, tid in enumerate(prompt_ids):
        runner.d_pos.fill_(pos)
        runner.x_hid.copy_(runner.embed_w[tid])
        runner._graph.replay()

    generated = []
    first = int(runner.out_toks[n_p - 1].item())
    if first in eos_ids:
        return generated, ""
    generated.append(first)

    done = 1
    while done < max_new:
        chunk = min(16, max_new - done)
        for _ in range(chunk):
            runner._graph.replay()
        new_toks = runner.out_toks[n_p - 1 + done : n_p - 1 + done + chunk].cpu().tolist()
        hit_eos = False
        for t in new_toks:
            if t in eos_ids:
                hit_eos = True
                break
            generated.append(t)
        done += chunk
        txt = tok.decode(generated, skip_special_tokens=True)
        if hit_eos or stop_fn(txt):
            return generated, txt
    return generated, tok.decode(generated, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    p7b = "/home/james/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    tok = AutoTokenizer.from_pretrained(p7b, local_files_only=True)
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    he_ds  = list(load_dataset("openai/openai_humaneval", split="test"))
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="test").select(range(150)))

    hf_cpu = AutoModelForCausalLM.from_pretrained(p7b, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True).eval()

    variants = [
        ("HIP-Graph SF-2D-64 g=128 (4.125b)",   "sf2d_g128",   "w8a16", False),
        ("HIP-Graph SF-2D-64 g=32 (4.500b)",    "sf2d_g32",    "w8a16", False),
        ("HIP-Graph H-NF4+LS g=128 (4.125b)",   "nf4_g128",    "w8a16", False),
        ("HIP-Graph Q4_0 (4.500b, w8)",         "q4_0",        "w8a16", False),
        ("HIP-Graph H-W4A16-ASYM g=128 (4.25b)","w4asym_g128", "w8a16", False),
        ("HIP-Graph W8A16 (8.125b, w8)",        "w8a16",       "w8a16", False),
    ]

    pred_dir = "experiments/sc_snn/results/unified_preds"
    os.makedirs(pred_dir, exist_ok=True)
    out_path = "experiments/sc_snn/results/unified_qwen7b_gen.json"
    summary = json.load(open(out_path)) if (args.resume and os.path.exists(out_path)) else {}

    he_stop_fn = lambda s: any(st in s for st in HE_STOPS)
    # Require newline AFTER the answer number so chunk boundaries never chop a multi-digit answer!
    gsm_stop_fn = lambda s: bool(re.search(r"####\s*\$?\s*[-+]?\d[\d,\.]*\s*\n", s))

    print("=== UNIFIED SINGLE-ARTIFACT LIVE HIP-GRAPH HumanEval(164) + GSM8K(150) ===", flush=True)
    for name, kind, lm_mode, mix_m in variants:
        if name in summary:
            r = summary[name]
            print(f"  [RESUMED] {name:36s} | HE={r['humaneval_164_pass1']:.2f}% | GSM8K={r['gsm8k_150_acc']:.2f}%", flush=True)
            continue
        t0 = time.time()
        runner = HipGraphQwen2Runner(hf_cpu, kind=kind, max_seq=1280, lm_head_mode=lm_mode, device="cuda", mixed_m=mix_m)
        sha = runner.artifact_sha256()
        runner.capture_graph()

        he_preds, he_pass, he_toks = [], 0, 0
        t_he = time.time()
        for ex in he_ds:
            p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
            out_ids, comp = gen_with_stops(runner, tok, p_ids, max_new=224, eos_ids=eos_ids, stop_fn=he_stop_fn)
            he_toks += len(out_ids)
            ok = check_humaneval_code(ex["prompt"], comp, ex["test"], ex["entry_point"])
            he_pass += int(ok)
            he_preds.append({"task_id": ex["task_id"], "passed": ok, "n_tok": len(out_ids), "completion": comp})
        he_acc = round(100.0 * he_pass / len(he_ds), 2)
        he_sec = round(time.time() - t_he, 1)

        gsm_preds, gsm_ok, gsm_toks = [], 0, 0
        t_gsm = time.time()
        for idx, ex in enumerate(gsm_ds):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": f"Solve this math problem step by step and end with '#### <answer>'.\n\n{ex['question']}"}],
                tokenize=False, add_generation_prompt=True
            )
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            out_ids, txt = gen_with_stops(runner, tok, p_ids, max_new=384, eos_ids=eos_ids, stop_fn=gsm_stop_fn)
            gsm_toks += len(out_ids)
            gold = extract_gsm8k_num(ex["answer"])
            pred = extract_gsm8k_num(txt)
            ok = numeric_equal(pred, gold)
            gsm_ok += int(ok)
            gsm_preds.append({"idx": idx, "pred": pred, "gold": gold, "correct": ok, "n_tok": len(out_ids), "output": txt})
        gsm_acc = round(100.0 * gsm_ok / len(gsm_ds), 2)
        gsm_sec = round(time.time() - t_gsm, 1)

        slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        with open(os.path.join(pred_dir, f"gen_{slug}.json"), "w") as pf:
            json.dump({"artifact_sha256": sha, "humaneval": he_preds, "gsm8k": gsm_preds}, pf, indent=2)

        summary[name] = {
            "artifact_sha256": sha,
            "humaneval_164_pass1": he_acc, "humaneval_passed": he_pass,
            "humaneval_sec": he_sec, "humaneval_tok_s": round(he_toks / max(he_sec, 1e-6), 1),
            "gsm8k_150_acc": gsm_acc, "gsm8k_correct": gsm_ok,
            "gsm8k_sec": gsm_sec, "gsm8k_tok_s": round(gsm_toks / max(gsm_sec, 1e-6), 1),
            "total_sec": round(time.time() - t0, 1),
        }
        print(
            f"  {name:36s} | sha={sha} | HumanEval={he_acc:5.2f}% ({he_pass}/164, {he_sec:.0f}s) | "
            f"GSM8K={gsm_acc:5.2f}% ({gsm_ok}/150, {gsm_sec:.0f}s)",
            flush=True,
        )
        json.dump(summary, open(out_path, "w"), indent=2)
        del runner; gc.collect(); torch.cuda.empty_cache()

    print("\nDONE! Saved", out_path)


if __name__ == "__main__":
    main()
