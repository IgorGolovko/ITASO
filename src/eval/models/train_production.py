"""Train + persist production trio (LSTM+AE+Transformer) on the FULL 8-member corpus with frozen
artifacts, then (Task 3) 8-fold OOF + GB meta. Deployed by infer_plan.py. Long-running: controller."""
import argparse, json, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dataset as ds
import cv, lstm, ae, transformer, oof
import prod_artifacts as pa

PROD = pathlib.Path(__file__).resolve().parent / "prod"
HPARAMS = {"lstm": {"emb": 64, "hidden": 64, "bidir": True},
           "transformer": {"d": 64, "nhead": 4, "layers": 2, "ff": 128},
           "ae": {"bottleneck": 8}}


def _prep(fa, members):
    tb = ds.load_tokens(members=members); b = ds.load(members=members)
    assert list(tb.addrs) == list(b.addrs), "token/feature row misalignment"
    vb = cv.VocabBuilder.load(fa.stoi)
    ids = pa.ids_from_tokens(vb, tb.toks)
    Xs = pa.standardize_apply(b.X, fa.feat_mean, fa.feat_std)
    return ids, tb.lengths, Xs, b.Y, tb.groups


def train_base(fa, seed=0, members=None):
    members = members if members is not None else ds.TRAIN_MEMBERS
    ids, lengths, Xs, Y, _ = _prep(fa, members)
    return {"lstm": lstm.fit(ids, lengths, Y, vocab_size=fa.vocab_size, seed=seed),
            "ae": ae.fit(Xs, Y, seed=seed),
            "transformer": transformer.fit(ids, lengths, Y, vocab_size=fa.vocab_size, seed=seed)}


def base_logits(models, fa, ids, lengths, Xs):
    p_lstm = lstm.predict_proba(models["lstm"], ids, lengths)
    p_ae = ae.predict_proba(models["ae"], Xs)
    p_tr = transformer.predict_proba(models["transformer"], ids, lengths)
    return np.concatenate([oof.logits_from_proba(p_lstm), oof.logits_from_proba(p_ae),
                           oof.logits_from_proba(p_tr)], axis=1)


def save_base(models, fa, seed=0):
    PROD.mkdir(parents=True, exist_ok=True)
    torch.save(models["lstm"].state_dict(), PROD / "lstm.pt")
    torch.save(models["ae"].state_dict(), PROD / "ae.pt")
    torch.save(models["transformer"].state_dict(), PROD / "transformer.pt")
    manifest = {"seed": seed, "label_order": ds.LABEL_ORDER, "zeta_default": 0.15,
                "corpus_hash": fa.corpus_hash, "vocab_size": fa.vocab_size, "stoi": fa.stoi,
                "feat_mean": fa.feat_mean, "feat_std": fa.feat_std,
                "template_vocab": fa.template_vocab, "hparams": HPARAMS,
                "members": ds.TRAIN_MEMBERS}
    (PROD / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                        encoding="utf-8")


def load_base():
    manifest = json.loads((PROD / "manifest.json").read_text(encoding="utf-8"))
    vs = manifest["vocab_size"]; hp = manifest["hparams"]
    m_lstm = lstm.LSTMClassifier(vs, emb=hp["lstm"]["emb"], hidden=hp["lstm"]["hidden"],
                                 bidir=hp["lstm"]["bidir"])
    m_ae = ae.AEHead(bottleneck=hp["ae"]["bottleneck"])
    m_tr = transformer.TransformerClassifier(vs, d=hp["transformer"]["d"], nhead=hp["transformer"]["nhead"],
                                             layers=hp["transformer"]["layers"], ff=hp["transformer"]["ff"])
    m_lstm.load_state_dict(torch.load(PROD / "lstm.pt")); m_lstm.eval()
    m_ae.load_state_dict(torch.load(PROD / "ae.pt")); m_ae.eval()
    m_tr.load_state_dict(torch.load(PROD / "transformer.pt")); m_tr.eval()
    return {"lstm": m_lstm, "ae": m_ae, "transformer": m_tr}, manifest


import joblib
import meta_learners as ml


def _templates_of(member):
    doc = json.loads(ds.labels_path(ds.DEFAULT_RESULTS, member).read_text(encoding="utf-8"))
    return [r["template"] for r in doc["records"]]


def oof_meta_matrix(fa, seed=0):
    """Leave-one-member-out over all 8 members with FROZEN artifacts → leak-free (Z, Y) for GB.
    For each held member, the trio trains on the other 7; z(x)=[trio logits ‖ template one-hot].
    Template one-hot is joined POSITIONALLY (same record order _prep uses for the held member)."""
    members = ds.TRAIN_MEMBERS
    Zs, Ys = [], []
    for held in members:
        tr = [m for m in members if m != held]
        models = train_base(fa, seed=seed, members=tr)
        ids, lengths, Xs, Yte, _ = _prep(fa, [held])
        z = base_logits(models, fa, ids, lengths, Xs)
        oh = pa.template_onehot(fa.template_vocab, _templates_of(held))
        assert oh.shape[0] == z.shape[0], f"{held}: template/logit row mismatch"
        Zs.append(np.concatenate([z, oh], axis=1)); Ys.append(Yte)
    return np.concatenate(Zs, axis=0).astype(np.float32), np.concatenate(Ys, axis=0).astype(np.float32)


def fit_gb(Z, Y, seed=0):
    return ml.LEARNERS["gb"](seed).fit(Z, Y)


def save_gb(gb):
    PROD.mkdir(parents=True, exist_ok=True)
    joblib.dump(gb, PROD / "gb.joblib")


def load_gb():
    return joblib.load(PROD / "gb.joblib")


def build_all(seed=0):
    fa = pa.build_frozen()
    print(f"[prod] freeze: vocab={fa.vocab_size} |Lambda|={len(fa.template_vocab)} hash={fa.corpus_hash[:12]}")
    Z, Y = oof_meta_matrix(fa, seed=seed)                  # OOF first (per-fold base)
    gb = fit_gb(Z, Y, seed=seed)
    models = train_base(fa, seed=seed)                     # then all-8 deployed base
    save_base(models, fa, seed=seed); save_gb(gb)
    print(f"[prod] wrote {PROD} (lstm/ae/transformer.pt, gb.joblib, manifest.json)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    build_all(ap.parse_args().seed)


if __name__ == "__main__":
    main()
