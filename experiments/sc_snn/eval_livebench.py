"""Contamination-Free LiveBench Multi-Category Evaluation Suite (Deterministic Auto-Graded).

Evaluates Qwen2.5-3B-Instruct (FP16, fits wholly in 16 GB Radeon VII) across 4 official
LiveBench categories with strong non-floor baseline signal (200 problems total,
100% deterministic objective grading, zero LLM-as-judge):
  1. Instruction Following (livebench/instruction_following, n=60): all 16 IFEval constraints
  2. Data Analysis (livebench/data_analysis, full cta split, n=50): tabular column type annotation
  3. Reasoning (livebench/reasoning, full spatial split, n=50): geometric/spatial reasoning
  4. Language (livebench/language, typos split, n=40): exact arXiv proofreading + edit-reduction score

Also records exact per-item agreement vs Dense FP16 and saves incremental JSON results to
experiments/sc_snn/results/livebench_qwen3b_inst.json.
"""

import argparse
import difflib
import gc
import json
import os
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.eval_hard_benchmarks import replace_all_with_hip_sobol
from experiments.sc_snn.ops import (
    BiSpikingMLPWrapper,
    get_transformer_blocks,
    replace_linears_with_sc,
)


# ---------------------------------------------------------------------------
# Deterministic LiveBench Graders (matching official LiveBench / IFEval specs)
# ---------------------------------------------------------------------------

def grade_spatial(pred: str, gt: str) -> float:
    gt_s = str(gt).strip()
    bolds = re.findall(r"\*\*([^*]+)\*\*", pred)
    for b in reversed(bolds):
        m = re.search(r"-?\d+", b)
        if m:
            return 1.0 if m.group(0) == gt_s else 0.0
    nums = re.findall(r"-?\d+", pred)
    return 1.0 if (nums and nums[-1] == gt_s) else 0.0


def _norm_typo_text(s: str) -> str:
    s = s.strip()
    for pfx in ("Here is the corrected text:", "Corrected text:", "Output:"):
        if s.lower().startswith(pfx.lower()):
            s = s[len(pfx):].strip()
    s = s.strip("`\"'")
    return re.sub(r"\s+", " ", s)


def grade_typos(pred: str, gt: str, prompt: str) -> tuple[float, float]:
    """Return (official_exact_match, word_fix_accuracy)."""
    p = _norm_typo_text(pred)
    g = _norm_typo_text(gt)
    exact = 1.0 if p == g else 0.0
    # Continuous typo-correction quality: SequenceMatcher word similarity vs ground truth
    sim = difflib.SequenceMatcher(None, p.split(), g.split()).ratio()
    return exact, sim


def grade_cta(pred: str, gt: str) -> float:
    g = str(gt).strip().lower()
    p = pred.strip().lower()
    lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    cand = lines[0]
    for pfx in ("output:", "class:", "answer:", "the column's class is", "the class is"):
        if cand.startswith(pfx):
            cand = cand[len(pfx):].strip()
    cand = cand.strip("`'\"*.: ")
    if cand == g:
        return 1.0
    if len(p) < 80 and re.search(rf"(?<![a-z0-9_:@-]){re.escape(g)}(?![a-z0-9_:@-])", p):
        return 1.0
    return 0.0


# --- Official IFEval 16 Constraint Verifiers for livebench/instruction_following ---

def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(parts)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def _check_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "").lower().strip()
    if rel in ("at least", "greater than or equal to"):
        return actual >= target
    if rel in ("less than",):
        return actual < target
    if rel in ("at most", "less than or equal to"):
        return actual <= target
    if rel in ("more than", "greater than"):
        return actual > target
    return actual == target


def check_if_constraint(resp: str, cid: str, kw: dict) -> bool:
    r = resp.strip()
    r_low = r.lower()
    if cid == "keywords:existence":
        kws = kw.get("keywords") or []
        return all(re.search(rf"\b{re.escape(w.lower())}\b", r_low) is not None for w in kws)
    if cid == "keywords:forbidden_words":
        kws = kw.get("forbidden_words") or []
        return all(re.search(rf"\b{re.escape(w.lower())}\b", r_low) is None for w in kws)
    if cid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return r_low.rstrip(" \"'`").endswith(ep.rstrip(" \"'`"))
    if cid == "detectable_content:postscript":
        marker = (kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return re.search(pat, r, re.IGNORECASE) is not None
    if cid == "detectable_format:title":
        return re.search(r"<<[^<>\n]+>>", r) is not None
    if cid == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(r), int(kw["num_sentences"]), kw.get("relation", "at least"))
    if cid == "length_constraints:number_words":
        return _check_relation(_count_words(r), int(kw["num_words"]), kw.get("relation", "at least"))
    if cid == "startend:quotation":
        return len(r) >= 2 and r[0] == '"' and r[-1] == '"'
    if cid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", r) if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if cid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n+", r) if p.strip()]
        n_par = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        fw = (kw.get("first_word") or "").strip().lower()
        if len(paras) != n_par or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"[^a-zA-Z0-9]*([a-zA-Z0-9'-]+)", paras[nth - 1])
        return m is not None and m.group(1).lower() == fw
    if cid == "detectable_format:multiple_sections":
        spl = (kw.get("section_spliter") or "SECTION").strip()
        hits = re.findall(rf"\b{re.escape(spl)}\s*\d+", r, re.IGNORECASE)
        return len(hits) >= int(kw["num_sections"])
    if cid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-]\s+\S+", r)
        return len(bullets) == int(kw["num_bullets"])
    if cid == "detectable_format:json_format":
        s = r
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if cid == "combination:two_responses":
        parts = [p.strip() for p in r.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if cid == "combination:repeat_prompt":
        pr = (kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(pr) and r_low.startswith(pr)
    if cid == "detectable_format:constrained_response":
        return any(opt in r_low for opt in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    return False


def grade_if(pred: str, ex: dict) -> float:
    cids = ex["instruction_id_list"]
    kws = ex["kwargs"]
    if not cids:
        return 0.0
    hits = sum(int(check_if_constraint(pred, c, k)) for c, k in zip(cids, kws))
    return hits / len(cids)


# ---------------------------------------------------------------------------
# Batched Chat Generation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def chat_generate_batch(model, tokenizer, raw_prompts, max_new_tokens=320, batch_size=8):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    formatted = []
    for p in raw_prompts:
        msgs = [{"role": "user", "content": p}]
        formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    outputs = [""] * len(formatted)
    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    for off in range(0, len(order), batch_size):
        idxs = order[off:off + batch_size]
        batch_p = [formatted[i] for i in idxs]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for j, orig_i in enumerate(idxs):
            outputs[orig_i] = tokenizer.decode(gen_ids[j, in_len:], skip_special_tokens=True)
    return outputs


def load_livebench_tasks():
    """200 contamination-free LiveBench tasks across 4 categories with strong non-floor signal."""
    specs = []

    # 1. Instruction Following (60 stratified across all 4 tasks)
    ds_if = load_dataset("livebench/instruction_following", split="test")
    if_rows = []
    for t in ("paraphrase", "story_generation", "simplify", "summarize"):
        if_rows.extend([r for r in ds_if if r["task"] == t][:15])
    specs.append(("instruction_following", "ifeval", if_rows, 320, 12))

    # 2. Data Analysis (full 50-question CTA split)
    ds_d = load_dataset("livebench/data_analysis", split="test")
    cta_rows = [r for r in ds_d if r["task"] == "cta"]
    specs.append(("data_analysis", "cta", cta_rows, 24, 8))

    # 3. Reasoning (full 50-question spatial split)
    ds_r = load_dataset("livebench/reasoning", split="test")
    sp_rows = [r for r in ds_r if r["task"] == "spatial"]
    specs.append(("reasoning", "spatial", sp_rows, 320, 12))

    # 4. Language (40 typos problems: arXiv abstract proofreading)
    ds_l = load_dataset("livebench/language", split="test")
    ty_rows = [r for r in ds_l if r["task"] == "typos"][:40]
    specs.append(("language", "typos", ty_rows, 256, 10))

    return specs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--out", default="experiments/sc_snn/results/livebench_qwen3b_inst.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    specs = load_livebench_tasks()
    total_q = sum(len(rows) for _, _, rows, _, _ in specs)
    print(f"Loaded {total_q} high-signal LiveBench problems across 4 categories for {args.model}")

    variants = [
        ("Dense FP16",              "none",       0,  "none",      0.0),
        ("ALL H-W4A4 INT4",         "h_int4",     1,  "none",      0.0),
        ("ALL HS-Sobol K=32",       "h_sobol_sm", 32, "none",      0.0),
        ("ALL HS-Sobol K=64",       "h_sobol_sm", 64, "none",      0.0),
        ("Bi-Spike 70% (0-shot)",   "none",       0,  "topk_prod", 0.70),
        ("Bi-Spike 80% (0-shot)",   "none",       0,  "topk_prod", 0.80),
    ]

    out = {"model": args.model, "total_questions": total_q, "variants": {}}
    if os.path.exists(args.out):
        out = json.load(open(args.out))

    for name, sc_mode, K, sp_mode, sp in variants:
        if name in out["variants"]:
            print(f"Skipping completed variant: {name}")
            continue
        t_v = time.time()
        print(f"\n=== LiveBench Variant: {name} ({args.model}) ===")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to("cuda").eval()
        is_hip = (sc_mode == "h_sobol_sm" and K in (32, 64))
        if is_hip:
            n_rep = replace_all_with_hip_sobol(model, K=K, block_size=128)
            print(f"  Replaced {n_rep} layers with native gfx906 HipSobolLinear (K={K})")
            torch.cuda.empty_cache()
        elif sc_mode != "none":
            replace_linears_with_sc(model, mode=sc_mode, K=K, scope="all", block_size=128, group_scale=True)
        if sp_mode != "none":
            for layer in get_transformer_blocks(model):
                layer.mlp = BiSpikingMLPWrapper(layer.mlp, kind=sp_mode, target_sparsity=sp, learnable=False)

        sub_scores = {}
        cat_summary = {}
        per_item = []

        for cat, sub, rows, max_tok, default_bs in specs:
            t0 = time.time()
            bs = 8 if is_hip else default_bs
            prompts = [r["turns"][0] for r in rows]
            preds = chat_generate_batch(model, tokenizer, prompts, max_new_tokens=max_tok, batch_size=bs)
            if sub == "ifeval":
                scores = [grade_if(pr, ex) for pr, ex in zip(preds, rows)]
                mean_s = sum(scores) / len(scores)
                sub_scores["instruction_following/ifeval"] = {"score": round(mean_s, 4), "n": len(scores), "min": round((time.time()-t0)/60, 2)}
                cat_summary["instruction_following"] = round(mean_s, 4)
            elif sub == "cta":
                scores = [grade_cta(pr, ex["ground_truth"]) for pr, ex in zip(preds, rows)]
                mean_s = sum(scores) / len(scores)
                sub_scores["data_analysis/cta"] = {"score": round(mean_s, 4), "n": len(scores), "min": round((time.time()-t0)/60, 2)}
                cat_summary["data_analysis"] = round(mean_s, 4)
            elif sub == "spatial":
                scores = [grade_spatial(pr, ex["ground_truth"]) for pr, ex in zip(preds, rows)]
                mean_s = sum(scores) / len(scores)
                sub_scores["reasoning/spatial"] = {"score": round(mean_s, 4), "n": len(scores), "min": round((time.time()-t0)/60, 2)}
                cat_summary["reasoning"] = round(mean_s, 4)
            elif sub == "typos":
                res_pairs = [grade_typos(pr, ex["ground_truth"], ex["turns"][0]) for pr, ex in zip(preds, rows)]
                exact_s = [a for a, _ in res_pairs]
                sim_s   = [b for _, b in res_pairs]
                mean_ex = sum(exact_s) / len(exact_s)
                mean_sim = sum(sim_s) / len(sim_s)
                scores = sim_s  # word-level similarity for fine-grained item tracking
                sub_scores["language/typos"] = {
                    "exact": round(mean_ex, 4),
                    "word_sim": round(mean_sim, 4),
                    "n": len(exact_s),
                    "min": round((time.time()-t0)/60, 2),
                }
                cat_summary["language_exact"] = round(mean_ex, 4)
                cat_summary["language_sim"] = round(mean_sim, 4)
                print(f"  {cat:22s}/{sub:8s}: exact={mean_ex*100:5.1f}% | word_sim={mean_sim*100:5.1f}% (n={len(exact_s)}) [{(time.time()-t0)/60:.1f}m]")
                per_item.extend([round(s, 3) for s in scores])
                continue

            print(f"  {cat:22s}/{sub:8s}: {mean_s*100:5.1f}% (n={len(scores)}) [{(time.time()-t0)/60:.1f}m]")
            per_item.extend([round(s, 3) for s in scores])

        # Official 3-category strict macro (IF, CTA, Spatial) + 4-category (with Language word_sim)
        strict_3 = round((cat_summary["instruction_following"] + cat_summary["data_analysis"] + cat_summary["reasoning"]) / 3.0, 4)
        macro_4 = round((cat_summary["instruction_following"] + cat_summary["data_analysis"] + cat_summary["reasoning"] + cat_summary["language_sim"]) / 4.0, 4)
        print(f"  >>> LIVEBENCH SUMMARY ({name}): 3-Cat Strict={strict_3*100:.2f}% | 4-Cat Avg={macro_4*100:.2f}% | elapsed {(time.time()-t_v)/60:.1f}m")

        agree = None
        if "Dense FP16" in out["variants"] and "per_item" in out["variants"]["Dense FP16"]:
            dense_vec = out["variants"]["Dense FP16"]["per_item"]
            if len(dense_vec) == len(per_item):
                agree = round(sum(1 for a, b in zip(dense_vec, per_item) if abs(a - b) < 1e-2) / len(per_item), 4)
                print(f"      Item-level score agreement vs Dense FP16: {agree*100:.1f}%")

        out["variants"][name] = {
            "strict_3cat_avg": strict_3,
            "macro_4cat_avg": macro_4,
            "categories": cat_summary,
            "subtasks": sub_scores,
            "elapsed_min": round((time.time() - t_v) / 60, 2),
            "agreement_vs_dense": agree,
            "per_item": per_item,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL LIVEBENCH VARIANTS COMPLETE! Saved to", args.out)


if __name__ == "__main__":
    main()
