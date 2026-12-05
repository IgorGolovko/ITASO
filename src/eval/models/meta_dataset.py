"""Assemble the Phase-E stacking matrix from base OOF logit dumps (Protocol 2).

z(x) = [ z_1(x) ‖ z_2(x) ‖ z_3(x) ‖ 1_τ(x) ]  (formula 2.23): the 3 stack members' per-fragment
logits concatenated with the template one-hot. Rows span the 5 TEST_MEMBERS only. Alignment across
the 3 OOF files is enforced by identical (member, address) sequences; template + R1 label are joined
POSITIONALLY per member against oracle_labels records (addresses collide → never key by address).
"""
import json, pathlib, sys
from dataclasses import dataclass
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dataset import TEST_MEMBERS, labels_path, DEFAULT_RESULTS

OOF_DIR = DEFAULT_RESULTS / "oof"
STACKS = {"trio": ["lstm", "ae", "transformer"], "rec": ["cnn", "gnn", "graphcodebert"]}


@dataclass
class MetaBundle:
    Z: np.ndarray
    Y: np.ndarray
    groups: np.ndarray
    addrs: np.ndarray
    template_vocab: list


def _load_oof(stem):
    return json.loads((OOF_DIR / f"{stem}.oof.json").read_text(encoding="utf-8"))["rows"]


def _template_vocab():
    seen = set()
    for m in TEST_MEMBERS:
        doc = json.loads(labels_path(DEFAULT_RESULTS, m).read_text(encoding="utf-8"))
        for r in doc["records"]:
            seen.add(r["template"])
    return sorted(seen)


def assemble(stack):
    stems = STACKS[stack]
    oofs = [_load_oof(s) for s in stems]
    n = len(oofs[0])
    for s, rows in zip(stems, oofs):
        assert len(rows) == n, f"{s}: OOF length {len(rows)} != {n}"
    # canonical order = first stem's rows; assert the other two match (member,address) exactly
    seq = [(r["member"], r["address"]) for r in oofs[0]]
    for s, rows in zip(stems[1:], oofs[1:]):
        other = [(r["member"], r["address"]) for r in rows]
        assert other == seq, f"{s}: OOF (member,address) sequence misaligned vs {stems[0]}"
    logits = np.concatenate([np.asarray([r["logits"] for r in rows], dtype=np.float32)
                             for rows in oofs], axis=1)   # [n, 12]

    # positional join of template + R1 label per member (OOF member-blocks are in record order)
    vocab = _template_vocab()
    tindex = {t: i for i, t in enumerate(vocab)}
    onehot = np.zeros((n, len(vocab)), dtype=np.float32)
    Y = np.zeros((n, 4), dtype=np.float32)
    groups = np.empty(n, dtype=object)
    addrs = np.empty(n, dtype=object)
    pos = 0
    for m in TEST_MEMBERS:
        recs = json.loads(labels_path(DEFAULT_RESULTS, m).read_text(encoding="utf-8"))["records"]
        block = [r for r in oofs[0] if r["member"] == m]
        assert len(block) == len(recs), f"{m}: OOF rows {len(block)} != labels {len(recs)}"
        for rec, orow in zip(recs, block):
            assert rec["address"] == orow["address"], (
                f"{m}: positional join drift {rec['address']} != {orow['address']}")
            onehot[pos, tindex[rec["template"]]] = 1.0
            Y[pos] = [float(v) for v in rec["label"]]
            groups[pos] = m
            addrs[pos] = rec["address"]
            pos += 1
    assert pos == n, f"assembled {pos} rows != {n}"
    assert seq == list(zip(groups.tolist(), addrs.tolist())), (
        "raw OOF row order != per-member reconstruction — logits/label misalignment risk")
    Z = np.concatenate([logits, onehot], axis=1).astype(np.float32)
    assert Y.sum(axis=1).min() >= 1, "empty-label fragment — labels not R1/δ_o=0.05"
    return MetaBundle(Z=Z, Y=Y, groups=groups, addrs=addrs, template_vocab=vocab)


if __name__ == "__main__":
    for st in STACKS:
        mb = assemble(st)
        print(f"[{st}] Z{mb.Z.shape} Y{mb.Y.shape} |Λ|={len(mb.template_vocab)} "
              f"members={sorted(set(mb.groups.tolist()))}")
