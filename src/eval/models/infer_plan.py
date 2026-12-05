"""Live inference on an ARBITRARY .NET assembly → Алг.2.3 plan Ω_x. Loads frozen production trio+GB
(train_production.load_base/load_gb), fragmentizes via the C# Obfuscator, builds z(x) with the frozen
vocab/standardization/template one-hot (OOV-safe), thresholds GB proba at ζ. Never touches oracle labels."""
import argparse, json, pathlib, sys, tempfile
from dataclasses import dataclass
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # for oracle
import oracle
import cv, prod_artifacts as pa, train_production as tp
from emit_plan import omega_from_proba
from dataset import LABEL_ORDER, FEATURE_ORDER

_CACHE = {}


@dataclass
class _FA:
    stoi: dict; vocab_size: int; feat_mean: list; feat_std: list; template_vocab: list; corpus_hash: str


def _fa(manifest):
    return _FA(manifest["stoi"], manifest["vocab_size"], manifest["feat_mean"],
               manifest["feat_std"], manifest["template_vocab"], manifest["corpus_hash"])


def _loaded():
    if "m" not in _CACHE:
        models, manifest = tp.load_base()
        _CACHE["m"] = (models, manifest, tp.load_gb())
    return _CACHE["m"][0], _CACHE["m"][1]


def _gb():
    _loaded(); return _CACHE["m"][2]


def fragmentize(dll_path):
    out = pathlib.Path(tempfile.gettempdir()) / f"frags_infer_{pathlib.Path(dll_path).stem}.json"
    oracle.obf("fragmentize", "--in", str(dll_path), "--out", str(out))
    d = json.loads(out.read_text(encoding="utf-8"))
    return [f for mth in d["methods"] for f in mth["fragments"]]


def z_of(frags, models, manifest, fa):
    vb = cv.VocabBuilder.load(fa.stoi)
    toks = [f["tokens"] for f in frags]
    lengths = np.asarray([int(f["tokenLength"]) for f in frags], dtype=np.int64)
    ids = pa.ids_from_tokens(vb, toks)
    X = np.asarray([[float(f["features"][k]) for k in FEATURE_ORDER] for f in frags], dtype=np.float32)
    Xs = pa.standardize_apply(X, fa.feat_mean, fa.feat_std)
    zlog = tp.base_logits(models, fa, ids, lengths, Xs)
    oh = pa.template_onehot(fa.template_vocab, [f["template"] for f in frags])
    return np.concatenate([zlog, oh], axis=1).astype(np.float32)


def oov_stats(frags, manifest):
    tv = set(manifest["template_vocab"]); stoi = manifest["stoi"]
    t_oov = sum(1 for f in frags if f["template"] not in tv)
    tot_tok = unk = 0
    for f in frags:
        for t in f["tokens"]:
            tot_tok += 1
            if t not in stoi:
                unk += 1
    n = max(len(frags), 1)
    return {"template_oov_frac": round(t_oov / n, 4),
            "unk_token_frac": round(unk / max(tot_tok, 1), 4)}


def infer(dll_path, zeta=None, out_path=None):
    models, manifest = _loaded(); fa = _fa(manifest)
    zeta = manifest["zeta_default"] if zeta is None else zeta
    frags = fragmentize(dll_path)
    z = z_of(frags, models, manifest, fa)
    proba = _gb().predict_proba(z)
    fragment_omega = {frags[i]["address"]: omega_from_proba(proba[i], LABEL_ORDER, zeta)
                      for i in range(len(frags))}
    plan = {"member": pathlib.Path(dll_path).stem, "zeta": zeta, "learner": "gb",
            "stack": "trio-prod", "label_order": LABEL_ORDER, "fragments": fragment_omega,
            "oov": oov_stats(frags, manifest), "corpus_hash": manifest["corpus_hash"]}
    if out_path is not None:
        pathlib.Path(out_path).write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="dll", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--zeta", type=float, default=None)
    a = ap.parse_args()
    p = infer(a.dll, zeta=a.zeta, out_path=a.out)
    n_active = sum(1 for v in p["fragments"].values() if v)
    print(f"[infer] {p['member']}: {len(p['fragments'])} frags, {n_active} active, oov={p['oov']}")


if __name__ == "__main__":
    main()
