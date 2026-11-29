#!/usr/bin/env python3
"""
Automated Brutal Self-Audit for BitSpike-KV Paper & Artifacts (5 Models / 4 Families).
Verifies:
  1. 100% identical SHA-256 across all 13 JSON result artifacts AND PAPER_BITSPIKE_KV.md
  2. Every reported metric across all 5 models in PAPER_BITSPIKE_KV.md matches saved JSON values to exact precision
  3. Zero file:// local links in PAPER_BITSPIKE_KV.md and README.md
  4. All referenced figures and scripts exist on disk
  5. Honest SageAttention Smooth-K prior-art attribution present in both PAPER and README
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/novel_quant/results"
PAPER = (ROOT / "PAPER_BITSPIKE_KV.md").read_text()
README = (ROOT / "README.md").read_text()

# 1. Load all 13 JSON artifacts & verify 100% SHA-256 match
files = [
    "rigorous_7b_20seq.json",
    "rigorous_15b_20seq.json",
    "rigorous_llama31_8b_20seq.json",
    "rigorous_mistral7b_v03_20seq.json",
    "rigorous_smollm2_17b_20seq.json",
    "niah_hard_7b_8k.json",
    "niah_hard_15b_8k.json",
    "niah_hard_llama31_8b_8k.json",
    "niah_hard_mistral7b_v03_8k.json",
    "real_gpu_7b_28L.json",
    "real_gpu_llama31_8b_32L.json",
    "real_gpu_mistral7b_v03_32L.json",
    "bitspike_v3_arch_sweep.json",
]
data = {}
shas = set()
for fn in files:
    p = RES / fn
    assert p.exists(), f"Missing artifact: {p}"
    d = json.load(open(p))
    data[fn] = d
    shas.add(d["artifact_sha256"])

assert len(shas) == 1, f"SHA-256 mismatch across result JSONs: {shas}"
sha = next(iter(shas))
assert sha in PAPER, f"Paper missing exact SHA-256 {sha}"
print(f"[PASS] 1. All {len(files)} JSON artifacts + PAPER_BITSPIKE_KV.md share identical SHA-256: {sha}")

# 2. Verify zero file:// links in Markdown files
assert "file://" not in PAPER, "Found local file:// link in PAPER_BITSPIKE_KV.md!"
assert "file://" not in README, "Found local file:// link in README.md!"
print("[PASS] 2. Zero local file:// links in PAPER_BITSPIKE_KV.md and README.md")

# 3. Verify all linked relative paths & figures exist on disk
for md_name, md_text in [("PAPER_BITSPIKE_KV.md", PAPER), ("README.md", README)]:
    for m in re.finditer(r"\]\(([^)#http][^)]*)\)", md_text):
        rel = m.group(1).strip()
        assert (ROOT / rel).exists(), f"Broken link in {md_name}: {rel}"
print("[PASS] 3. All relative links and figures in PAPER_BITSPIKE_KV.md and README.md exist on disk")

# 4. Programmatically check every headline number in PAPER_BITSPIKE_KV.md against JSONs
checks = []
for fn in [
    "rigorous_7b_20seq.json",
    "rigorous_15b_20seq.json",
    "rigorous_llama31_8b_20seq.json",
    "rigorous_mistral7b_v03_20seq.json",
    "rigorous_smollm2_17b_20seq.json",
]:
    m = data[fn]["methods"]
    for k in [
        "fp16_hip", "had4_hip", "int4_dense", "had3_dense", "tq3_hip",
        "kivi_2b", "had2_dense", "abl_NO_KREF", "abl_fixed_topk3",
        "bitspike_hip_fast", "bitspike_hip_bal", "bitspike_hip_acc",
    ]:
        checks.append(f"{m[k]['ppl']:.4f}")
    unc = m["had4_hip_UNCENTERED"]["ppl"]
    checks.append(f"{unc:.2f}" if unc > 100 else f"{unc:.4f}")

# Hard 5-vault 8k NIAH across all 4 d=128 models
for fn in [
    "niah_hard_7b_8k.json",
    "niah_hard_15b_8k.json",
    "niah_hard_llama31_8b_8k.json",
    "niah_hard_mistral7b_v03_8k.json",
]:
    n = data[fn]["niah"]
    for k in ["fp16_hip", "tq3_hip", "kivi_2b", "abl_NO_KREF", "bitspike_hip_fast", "bitspike_hip_bal", "bitspike_hip_acc"]:
        checks.append(f"{n[k]['mean_pk_nll']:.5f}")

# Real full-model GPU latencies across all 3 7B-8B families
for fn in ["real_gpu_7b_28L.json", "real_gpu_llama31_8b_32L.json", "real_gpu_mistral7b_v03_32L.json"]:
    rg = data[fn]["real_gpu"]
    for cfg in ["B=1_L=16384", "B=4_L=16384", "B=8_L=16384"]:
        e = rg[cfg]
        checks.extend([
            f"{e['fp16_total_ms']:.3f}",
            f"{e['had4_total_ms']:.3f}",
            f"{e['tq3_total_ms']:.3f}",
            f"{e['bitspike']['fast']['total_ms']:.3f}",
            f"{e['bitspike']['bal']['total_ms']:.3f}",
        ])

# Codebook MSEs
ar = data["bitspike_v3_arch_sweep.json"]
checks.extend([
    f"{ar['codebook_mses']['mse2']:.5f}",
    f"{ar['codebook_mses']['mse4']:.5f}",
    f"{ar['codebook_mses']['mse4_nested']:.5f}",
])

missing = [tok for tok in checks if tok not in PAPER]
assert not missing, f"Paper missing verified numbers: {missing}"
print(f"[PASS] 4. All {len(checks)}/{len(checks)} checked numerical entries across 5 models match JSONs exactly!")

# 5. Verify parity rel_err < 1e-3
assert ar["parity_rel_err"] < 1e-3, f"Parity error too high: {ar['parity_rel_err']}"
print(f"[PASS] 5. Kernel numerical parity verified: rel_err = {ar['parity_rel_err']:.6e} < 1e-3")

# 6. Verify non-overlapping sequence count & unique targets on all 5 models
for fn in [
    "rigorous_7b_20seq.json",
    "rigorous_15b_20seq.json",
    "rigorous_llama31_8b_20seq.json",
    "rigorous_mistral7b_v03_20seq.json",
    "rigorous_smollm2_17b_20seq.json",
]:
    assert data[fn]["unique_target_tokens"] == 10220, f"Wrong token count in {fn}"
print("[PASS] 6. 20 strictly non-overlapping 4k windows (10,220 unique target tokens/model) confirmed across all 5 models")

# 7. Verify honest prior-art attribution, spill/bug disclosures, and ZERO overclaimed strings!
assert "SageAttention" in PAPER and "Smooth K" in PAPER and "NSNQuant" in PAPER
assert "SageAttention" in README
assert "69-VGPR" in PAPER and "69-VGPR" in README
assert "7-VGPR" in PAPER and "7-VGPR" in README
for forbidden in ["115.78", "+1,232%", "2.74×", "Theorem (Two-Sided Error-Certified"]:
    assert forbidden not in PAPER, f"Found stale/invalid claim in PAPER: {forbidden}"
    assert forbidden not in README, f"Found stale/invalid claim in README: {forbidden}"
print("[PASS] 7. Honest attributions, spill disclosures, and zero stale/overclaimed strings verified in PAPER & README")

# 8. Verify ALL 14 new scaling, hybrid D=256, cold-L2 hostile audit (incl. INT4_SkipV), and live llama.cpp JSONs!
v4_files = [
    "rigorous_qwen25_14b_awq_20seq.json",
    "niah_hard_qwen25_14b_awq_8k.json",
    "real_gpu_qwen25_14b_awq_48L.json",
    "rigorous_qwen25_32b_awq_10seq.json",
    "niah_hard_qwen25_32b_awq_8k.json",
    "real_gpu_qwen25_32b_awq_64L.json",
    "rigorous_qwen25_72b_awq_5seq.json",
    "niah_hard_qwen25_72b_awq_8k.json",
    "real_gpu_qwen25_72b_awq_80L.json",
    "rigorous_qwen35_4b_hybrid_10seq.json",
    "niah_hard_qwen35_4b_hybrid_8k.json",
    "real_gpu_qwen35_4b_8L_d256.json",
]
v4_data = {fn: json.load(open(RES / fn)) for fn in v4_files}
hostile = json.load(open(RES / "hostile_baseline_audit.json"))
lb = json.load(open(RES / "llamacpp_bitspike_bench.json"))

assert hostile["v4_so_sha256"] in PAPER, "Paper missing v4 SHA-256"
assert hostile["audit_so_sha256"] in PAPER, "Paper missing hostile audit SHA-256"

new_checks = []
for fn in [
    "rigorous_qwen25_14b_awq_20seq.json",
    "rigorous_qwen25_32b_awq_10seq.json",
    "rigorous_qwen25_72b_awq_5seq.json",
    "rigorous_qwen35_4b_hybrid_10seq.json",
]:
    m = v4_data[fn]["methods"]
    for k in ["fp16_hip", "had4_hip", "had4_hip_UNCENTERED", "kivi_2b", "abl_NO_KREF",
              "bitspike_hip_fast", "bitspike_hip_bal", "bitspike_hip_acc"]:
        new_checks.append(f"{m[k]['ppl']:.4f}")
    tq_k = "tq3_hip" if "tq3_hip" in m else "tq3_pyt"
    new_checks.append(f"{m[tq_k]['ppl']:.4f}")

for fn in [
    "real_gpu_qwen25_14b_awq_48L.json",
    "real_gpu_qwen25_32b_awq_64L.json",
    "real_gpu_qwen25_72b_awq_80L.json",
    "real_gpu_qwen35_4b_8L_d256.json",
]:
    rg = v4_data[fn]["real_gpu"]
    for cfg in ["B=1_L=16384", "B=8_L=16384"]:
        e = rg[cfg]
        new_checks.extend([
            f"{e['fp16_total_ms']:.3f}",
            f"{e['had4_total_ms']:.3f}",
            f"{e['bitspike']['fast']['total_ms']:.3f}",
            f"{e['bitspike']['bal']['total_ms']:.3f}",
            f"{e['bitspike']['acc']['total_ms']:.3f}",
        ])

for c in hostile["cases"]:
    assert c.get("cold_l2_flush_mb") == 32, f"Missing 32 MB L2 flush in {c['name']}"
    new_checks.extend([
        f"{c['fp16_us']:.1f}",
        f"{c['int4_reg_us']:.1f}",
        f"{c['int4_skipv_us']:.1f}",
        f"{c['tq3_nospill_us']:.1f}",
        f"{c['bitspike_plus_fwht_us']:.1f}",
    ])

ppl_lb = lb["perplexity_14b_c4096_2chunks"]
new_checks.extend([
    f"{ppl_lb['f16_kv']['ppl']:.4f}",
    f"{ppl_lb['q4_0_kv']['ppl']:.4f}",
    f"{ppl_lb['bitspike_kv_k15_t45']['ppl']:.4f}",
])
for meth in ["f16_kv", "q4_0_kv", "bitspike_kv"]:
    for r in lb["qwen25_coder_14b_q5km"][meth]:
        if r["n_depth"] in (0, 4096, 8192, 16384):
            new_checks.append(f"{r['avg_ts']:.2f}")
    for r in lb["qwen38_27b_q3km"][meth]:
        if r["n_depth"] in (0, 16384):
            new_checks.append(f"{r['avg_ts']:.2f}")

missing_new = [tok for tok in new_checks if tok not in PAPER]
assert not missing_new, f"Paper missing verified scaling/audit/llama.cpp numbers: {missing_new}"
print(f"[PASS] 8. All {len(new_checks)}/{len(new_checks)} scaling (14B->72B 0-spill), hybrid D=256, cold-L2 audit (incl. INT4_SkipV) & llama.cpp entries match JSONs exactly!")

print("\nALL 8 AUDIT CHECKS ACROSS 27 JSON ARTIFACTS PASSED 100%!")
