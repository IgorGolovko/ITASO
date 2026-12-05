"""Frozen production artifacts: full-corpus token vocab, feature standardization stats,
template one-hot vocab, and a corpus content hash. These freeze at train time and are reused
verbatim at inference on arbitrary assemblies (OOV: unseen token→<UNK>, unseen template→zero row)."""
import hashlib, json, pathlib, sys
from dataclasses import dataclass
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dataset as ds
import cv


@dataclass
class FrozenArtifacts:
    stoi: dict
    vocab_size: int
    feat_mean: list
    feat_std: list
    template_vocab: list
    corpus_hash: str


def corpus_hash(members=None):
    members = members if members is not None else ds.TRAIN_MEMBERS
    h = hashlib.sha256()
    for m in members:
        h.update(ds.labels_path(ds.DEFAULT_RESULTS, m).read_bytes())
    return h.hexdigest()


def _template_vocab(members):
    seen = set()
    for m in members:
        doc = json.loads(ds.labels_path(ds.DEFAULT_RESULTS, m).read_text(encoding="utf-8"))
        for r in doc["records"]:
            seen.add(r["template"])
    return sorted(seen)


def build_frozen(members=None):
    members = members if members is not None else ds.TRAIN_MEMBERS
    tb = ds.load_tokens(members=members)
    vb = cv.VocabBuilder().fit(tb.toks)                    # full-corpus vocab (not per-fold)
    b = ds.load(members=members)
    mean = b.X.mean(axis=0); std = b.X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)                   # mirror cv.standardize
    return FrozenArtifacts(
        stoi=dict(vb.stoi), vocab_size=int(vb.size),
        feat_mean=[float(v) for v in mean], feat_std=[float(v) for v in std],
        template_vocab=_template_vocab(members), corpus_hash=corpus_hash(members))


def ids_from_tokens(vb, toks, lmax=128):
    return vb.transform(toks, lmax=lmax)


def standardize_apply(X, mean, std):
    X = np.asarray(X, dtype=np.float32)
    return ((X - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)).astype(np.float32)


def template_onehot(template_vocab, templates):
    idx = {t: i for i, t in enumerate(template_vocab)}
    oh = np.zeros((len(templates), len(template_vocab)), dtype=np.float32)
    for r, t in enumerate(templates):
        j = idx.get(t)
        if j is not None:
            oh[r, j] = 1.0
    return oh
