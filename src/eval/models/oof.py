"""OOF-logit dump for Phase-E stacking (Protocol 2).

Every base model's predict_proba is sigmoid(logits), so the pre-sigmoid logit vector z_i (formula
2.23) is recovered EXACTLY as logit(P) — a pure post-hoc transform of the held-out predictions, with
zero change to any model's training. On each canonical LOMO fold the held-out member was predicted by
a model that EXCLUDED it, so these logits are leak-free out-of-fold. We persist them keyed by
(member, address) for the meta layer.
"""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
OOF_DIR = ROOT.parent / "results" / "oof"
EPS = 1e-6


def logits_from_proba(P):
    P = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(P / (1.0 - P)).astype(np.float32)


def accumulate(rows, held, addrs_te, P):
    Z = logits_from_proba(P)
    for a, z in zip(list(addrs_te), Z):
        rows.append({"member": held, "address": str(a), "logits": [float(v) for v in z]})


def write(model_name, seed, label_order, test_folds, rows, out_name):
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    per_member = {}
    for r in rows:
        per_member[r["member"]] = per_member.get(r["member"], 0) + 1
    doc = {"model": model_name, "seed": seed, "label_order": label_order,
           "test_folds": test_folds, "n": len(rows), "per_member": per_member,
           "note": "Protocol-2 OOF logits = logit(held-out sigmoid P). Phase-E stacking substrate.",
           "rows": rows}
    path = OOF_DIR / out_name
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
