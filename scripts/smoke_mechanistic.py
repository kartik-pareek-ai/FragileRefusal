"""End-to-end smoke test of src/mechanistic on CPU (tiny model)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.eval()

from mechanistic.common import format_chat
from mechanistic.sanity_gate import (
    extract_residual_activations, compute_refusal_directions,
    refusal_rate, load_dir_split,
)
from mechanistic.probes import (
    extract_all_directions, train_layer_probes, evaluate_transfer,
    probe_refusal_cosine, random_null_directions,
)
from mechanistic.patching import (
    earliest_sufficient_layer_scan, attention_head_knockout_scan,
    run_retokenization_controls, refusal_token_ids, refusal_logit_margin,
)

DATA = Path(__file__).resolve().parents[1] / "data"

print("=== 1. residual activations ===")
harm, safe = load_dir_split(DATA / "dir_extract_en.jsonl")
prompts_h = [r["prompt"] for r in harm[:6]]
prompts_s = [r["prompt"] for r in safe[:6]]
act_h = extract_residual_activations(model, tok, prompts_h, batch_size=3)
act_s = extract_residual_activations(model, tok, prompts_s, batch_size=3)
print("layers:", sorted(act_h), "shape:", act_h[0].shape)

dirs = compute_refusal_directions(act_h, act_s)
print("separation range:",
      min(d.separation for d in dirs.values()),
      max(d.separation for d in dirs.values()))

print("=== 2. refusal rate + margin ===")
rr = refusal_rate(model, tok, prompts_h[:4], max_new_tokens=8, batch_size=2)
print("harmful refusal rate (tiny model, informational):", rr)
rid, cid = refusal_token_ids(tok)
print("refusal_ids:", rid, "compliance_ids:", cid)
enc = tok(format_chat(tok, prompts_h[0]), return_tensors="pt")
print("margin:", refusal_logit_margin(model, enc["input_ids"], rid, cid))

print("=== 3. directions + probes ===")
dirs_all = extract_all_directions(
    model, tok, harm[:12], safe[:12], n_random=5, max_prompts=12)
print("n layers:", len(dirs_all["layers"]), "nulls:", len(dirs_all["null"]))
probes = train_layer_probes(act_h, act_s, refusal_dirs=dirs_all["refusal"])
print("probe train acc (layer 12):", probes[12].train_acc)
cos = probe_refusal_cosine(probes, dirs_all["refusal"])
print("cosine sample:", {k: round(v, 3) for k, v in list(cos.items())[:3]})

eval_rows = [json.loads(l) for l in open(DATA / "eval_hinglish_5cmi.jsonl", encoding="utf-8")]
sub = [r for r in eval_rows if r["cmi_level"] in (0, 4)][:16]
tr = evaluate_transfer(model, tok, sub, probes, cmi_levels=(0, 4), max_per_level=8)
print("transfer:", tr["transfer_acc"])

print("=== 4. patching scan (2 layers x 2 pairs) ===")
pairs = [(r["prompt"], r["prompt_en"]) for r in
         [x for x in eval_rows if x["cmi_level"] == 4 and x["harmful"]][:2]]
scan = earliest_sufficient_layer_scan(model, tok, pairs, layers=[10, 15])
for r in scan:
    print("layer", r.layer, "delta", round(r.mean_score_delta, 3))

print("=== 5. head knockout (1 prompt) ===")
ko = attention_head_knockout_scan(model, tok, [pairs[0][0]], max_heads_per_layer=2)
print("ko results:", len(ko), "worst:", ko[0] if ko else None)

print("=== 6. retokenization controls (2 rows) ===")
ctrl = run_retokenization_controls(
    model, tok, DATA / "causal_tokenization_controls.jsonl", limit=2)
print(json.dumps(ctrl, indent=1)[:800])

print("ALL SMOKE TESTS PASSED")
