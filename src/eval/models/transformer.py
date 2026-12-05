#!/usr/bin/env python
"""N₃ — Transformer encoder over IL token sequences (§2.2.5). key_padding_mask + masked
mean-pool so <PAD> never contributes. Capped pos_weight + val-BCE early stop."""
import math, pathlib, random, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mlp import compute_pos_weight, _stratified_val_idx
from cv import PAD_ID


def _length_batches(lengths, batch):
    """Length-sorted contiguous batches; the caller slices each batch to its own max length so
    attention cost scales with real token length, not lmax. Deterministic (stable argsort)."""
    order = np.argsort(np.asarray(lengths), kind="stable")
    return [order[i:i + batch] for i in range(0, len(order), batch)]


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d=64, nhead=4, layers=2, ff=128, n_out=4, p_drop=0.2, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=PAD_ID)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        enc = nn.TransformerEncoderLayer(d, nhead, ff, p_drop, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(d, n_out)

    def forward(self, ids, lengths):
        pad_mask = ids == PAD_ID                          # [B,L] True where PAD
        x = self.emb(ids) + self.pe[:, :ids.shape[1], :]
        h = self.enc(x, src_key_padding_mask=pad_mask)    # [B,L,d]
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)   # masked mean
        return self.head(self.drop(pooled))


def fit(ids, lengths, Y, vocab_size, seed=0, max_epochs=200, patience=15, batch=256,
        lr=1e-3, weight_decay=1e-4, val_frac=0.1, d=64, nhead=4, layers=2, ff=128):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    ids = np.asarray(ids, dtype=np.int64); lengths = np.asarray(lengths, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.float32)
    vmask = _stratified_val_idx(Y, val_frac, rng); tr, va = ~vmask, vmask
    pos_w = torch.tensor(compute_pos_weight(Y[tr]))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model = TransformerClassifier(vocab_size, d=d, nhead=nhead, layers=layers, ff=ff)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Itr, Ltr, Ytr = ids[tr], lengths[tr], Y[tr]
    Iva, Lva, Yva = ids[va], lengths[va], Y[va]

    def eval_loss(I, L, Yt, batches):
        if len(I) == 0:
            return None
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for bi in batches:
                Lb = int(L[bi].max())
                logits = model(torch.from_numpy(I[bi][:, :Lb]), torch.from_numpy(L[bi]))
                tot += loss_fn(logits, torch.from_numpy(Yt[bi])).item() * len(bi); cnt += len(bi)
        return tot / cnt

    train_batches = _length_batches(Ltr, batch)   # base order; epoch loop shuffles a copy
    val_batches = _length_batches(Lva, batch)     # fixed val split → compute buckets once
    best, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        batches = train_batches[:]; py_rng.shuffle(batches)   # shuffle batch ORDER, keep length buckets
        for bi in batches:
            Lb = int(Ltr[bi].max())
            opt.zero_grad()
            logits = model(torch.from_numpy(Itr[bi][:, :Lb]), torch.from_numpy(Ltr[bi]))
            loss = loss_fn(logits, torch.from_numpy(Ytr[bi]))
            loss.backward(); opt.step()
        model.eval()
        vloss = eval_loss(Iva, Lva, Yva, val_batches)
        if vloss is None:
            vloss = eval_loss(Itr, Ltr, Ytr, train_batches)
        if vloss < best - 1e-5:
            best, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval(); return model


def predict_proba(model, ids, lengths, batch=512):
    model.eval()
    ids = np.asarray(ids, dtype=np.int64); lengths = np.asarray(lengths, dtype=np.int64)
    out = np.zeros((len(ids), 4), dtype=np.float32)
    with torch.no_grad():
        for bi in _length_batches(lengths, batch):
            Lb = int(lengths[bi].max())
            logits = model(torch.from_numpy(ids[bi][:, :Lb]), torch.from_numpy(lengths[bi]))
            out[bi] = torch.sigmoid(logits).numpy()
    return out
