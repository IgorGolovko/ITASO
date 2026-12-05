#!/usr/bin/env python
"""Leave-one-member-out CV folds + train-only standardization for the Phase-C baseline.

Leakage is guarded at the MEMBER-GROUP level: LOMO holds out one whole member, so train and
test are member-disjoint by construction. (Address-level guards give false confidence — the
same compiler-generated address appears in several members.)
"""
import pathlib, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dataset import TEST_MEMBERS


def lomo_folds(groups):
    groups = np.asarray(groups, dtype=object)
    all_idx = np.arange(len(groups))
    present = set(groups.tolist())
    for m in TEST_MEMBERS:
        if m not in present:
            continue
        test_idx = all_idx[groups == m]
        train_idx = all_idx[groups != m]
        yield m, train_idx, test_idx


def assert_no_group_leak(groups, train_idx, test_idx):
    groups = np.asarray(groups, dtype=object)
    overlap = set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())
    assert not overlap, f"member group leak across train/test: {sorted(overlap)}"


def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)               # zero-variance columns → std 1
    Xtr = ((X_train - mean) / std).astype(np.float32)
    Xte = ((X_test - mean) / std).astype(np.float32)
    return Xtr, Xte, mean.astype(np.float32), std.astype(np.float32)


PAD_ID, UNK_ID = 0, 1


class VocabBuilder:
    """Per-fold token vocabulary. Fit on TRAIN sequences only; unseen strings → <UNK> at transform."""

    def __init__(self):
        self.stoi = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
        self.size = 2

    @classmethod
    def load(cls, stoi):
        """Reconstruct a frozen vocabulary from a persisted stoi map (production inference)."""
        vb = cls()
        vb.stoi = dict(stoi)
        vb.size = len(vb.stoi)
        return vb

    def fit(self, seqs):
        toks = set()
        for s in seqs:
            toks.update(s)
        toks.discard("<PAD>"); toks.discard("<UNK>")
        for t in sorted(toks):
            self.stoi[t] = len(self.stoi)
        self.size = len(self.stoi)
        return self

    def transform(self, seqs, lmax=128):
        seqs = list(seqs)
        out = np.zeros((len(seqs), lmax), dtype=np.int64)   # PAD_ID = 0
        for i, s in enumerate(seqs):
            for j, t in enumerate(s[:lmax]):
                out[i, j] = self.stoi.get(t, UNK_ID)
        return out
