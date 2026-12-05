#!/usr/bin/env python
"""Phase-C data loaders (leakage-aware).

`load()` reads the 12 numeric IL-features + labels (features-MLP, N2 AE); `load_tokens()` reads
the IL token sequences from tokens.<member>.json joined positionally to the same labels (N1 LSTM,
N3 Transformer). Both read oracle_labels.<member>.json. Identity is (member, address): addresses
collide within and across members (compiler-generated types), so rows are NEVER keyed by address —
only carried as parallel metadata.

Usage: PYTHONUTF8=1 py src/eval/models/dataset.py   (prints corpus shape)
"""
import json
import pathlib
from dataclasses import dataclass

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent.parent.parent   # models/../../.. = repo root
DEFAULT_RESULTS = REPO / "src" / "eval" / "results"

FEATURE_ORDER = [
    "f1_instructions", "f2_conditionalBranches", "f3_cyclomatic", "f4_calls",
    "f5_strings", "f6_fieldAccess", "f7_arithmetic", "f8_loopDepth",
    "f9_exception", "f10_metadataRefs", "f11_uniqueOpcodeRatio", "f12_opcodeEntropy",
]
LABEL_ORDER   = ["no-op", "opaque", "strenc", "meta"]
TRAIN_MEMBERS = ["markdig", "yamldotnet", "scriban", "fractions", "simplebase",
                 "hashids", "slugify", "nanoid"]
TEST_MEMBERS  = ["markdig", "yamldotnet", "scriban", "fractions", "simplebase"]


@dataclass
class Bundle:
    X: np.ndarray       # [N, 12] float32
    Y: np.ndarray       # [N, 4]  float32
    groups: np.ndarray  # [N] object(str) — corpus member
    addrs: np.ndarray   # [N] object(str) — fragment address (metadata only)


@dataclass
class TokenBundle:
    toks: np.ndarray     # [N] object — each a list[str], padded to <=128
    lengths: np.ndarray  # [N] int32 — true length (BOS..EOS), excludes PAD
    Y: np.ndarray        # [N, 4] float32
    groups: np.ndarray   # [N] object
    addrs: np.ndarray    # [N] object


def labels_path(results_dir, member):
    results_dir = pathlib.Path(results_dir)
    name = "oracle_labels.json" if member == "samplelib" else f"oracle_labels.{member}.json"
    return results_dir / name


def tokens_path(results_dir, member):
    return pathlib.Path(results_dir) / f"tokens.{member}.json"


def _read_labels(results_dir, member):
    """Parse oracle_labels.<member>.json → (member_tag, records). Shared by load()/load_tokens()."""
    doc = json.loads(labels_path(results_dir, member).read_text(encoding="utf-8"))
    return doc["meta"]["corpus_member"], doc["records"]


def load(results_dir=None, members=None):
    results_dir = pathlib.Path(results_dir) if results_dir is not None else DEFAULT_RESULTS
    members = members if members is not None else TRAIN_MEMBERS
    X, Y, groups, addrs = [], [], [], []
    for m in members:
        member_tag, records = _read_labels(results_dir, m)
        for r in records:
            feats = r["features"]
            missing = [k for k in FEATURE_ORDER if k not in feats]
            assert not missing, f"{m}: record {r.get('address')} missing features {missing}"
            lab = r["label"]
            assert len(lab) == 4, f"{m}: label length {len(lab)} != 4 at {r.get('address')}"
            X.append([float(feats[k]) for k in FEATURE_ORDER])
            Y.append([float(v) for v in lab])
            groups.append(member_tag)
            addrs.append(r["address"])
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    assert X.shape[1] == 12 and Y.shape[1] == 4, f"bad shapes X{X.shape} Y{Y.shape}"
    assert Y.sum(axis=1).min() >= 1, (
        "found empty-label (Omega*=empty) fragment — corpus has none at delta_o=0.05; "
        "if delta_o changed, implement null-class handling in metrics before proceeding")
    return Bundle(X=X, Y=Y,
                  groups=np.asarray(groups, dtype=object),
                  addrs=np.asarray(addrs, dtype=object))


def load_tokens(results_dir=None, members=None):
    results_dir = pathlib.Path(results_dir) if results_dir is not None else DEFAULT_RESULTS
    members = members if members is not None else TRAIN_MEMBERS
    toks, lengths, Y, groups, addrs = [], [], [], [], []
    for m in members:
        member_tag, lrecs = _read_labels(results_dir, m)
        tok = json.loads(tokens_path(results_dir, m).read_text(encoding="utf-8"))
        trecs = tok["records"]
        assert len(lrecs) == len(trecs), f"{m}: token/label length mismatch"
        for lr, tr in zip(lrecs, trecs):
            assert lr["address"] == tr["address"], f"{m}: token/label address drift at {lr['address']}"
            lab_v = lr["label"]
            assert len(lab_v) == 4, f"{m}: label length {len(lab_v)}"
            seq, true_len = tr["tokens"], int(tr["tokenLength"])
            assert len(seq) <= 128, f"{m}: token seq len {len(seq)} > 128 at {lr['address']}"
            assert 2 <= true_len <= len(seq), f"{m}: bad tokenLength {true_len} at {lr['address']}"
            toks.append(list(seq))
            lengths.append(true_len)
            Y.append([float(v) for v in lab_v])
            groups.append(member_tag)
            addrs.append(lr["address"])
    # Create 1D object arrays by explicit construction
    toks_arr = np.empty(len(toks), dtype=object)
    for i, t in enumerate(toks):
        toks_arr[i] = t
    tb = TokenBundle(
        toks=toks_arr,
        lengths=np.asarray(lengths, dtype=np.int32),
        Y=np.asarray(Y, dtype=np.float32),
        groups=np.asarray(groups, dtype=object),
        addrs=np.asarray(addrs, dtype=object),
    )
    assert tb.Y.shape[1] == 4
    return tb


if __name__ == "__main__":
    b = load()
    print(f"loaded {b.X.shape[0]} fragments, {b.X.shape[1]} features, "
          f"{len(set(b.groups))} members: {sorted(set(b.groups))}")
    print(f"label prevalence {LABEL_ORDER} = {b.Y.mean(axis=0).round(3).tolist()}")
