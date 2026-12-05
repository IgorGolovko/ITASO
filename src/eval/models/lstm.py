#!/usr/bin/env python
"""N₁ — LSTM over IL token sequences (§2.2.5). pack_padded_sequence masks <PAD> so trailing
padding never contributes. Capped pos_weight + val-BCE early stop, mirroring features-MLP."""
import pathlib, sys
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mlp import compute_pos_weight, _stratified_val_idx
from cv import PAD_ID


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=64, n_out=4, bidir=True, p_drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=bidir)
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Linear(hidden * (2 if bidir else 1), n_out)

    def forward(self, ids, lengths):
        e = self.emb(ids)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        h = torch.cat([h[-2], h[-1]], dim=1) if self.lstm.bidirectional else h[-1]
        return self.head(self.drop(h))


def fit(ids, lengths, Y, vocab_size, seed=0, max_epochs=200, patience=15, batch=256,
        lr=1e-3, weight_decay=1e-4, val_frac=0.1, emb=64, hidden=64, bidir=True):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids, dtype=np.int64); lengths = np.asarray(lengths, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.float32)
    vmask = _stratified_val_idx(Y, val_frac, rng)
    tr, va = ~vmask, vmask

    pos_w = torch.tensor(compute_pos_weight(Y[tr]))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model = LSTMClassifier(vocab_size, emb=emb, hidden=hidden, bidir=bidir)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def to_t(mask):
        return (torch.from_numpy(ids[mask]), torch.from_numpy(lengths[mask]),
                torch.from_numpy(Y[mask]))
    Itr, Ltr, Ytr = to_t(tr)
    Iva, Lva, Yva = to_t(va)
    n = Itr.shape[0]
    best, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, batch):
            bi = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Itr[bi], Ltr[bi]), Ytr[bi])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vloss = (loss_fn(model(Iva, Lva), Yva).item() if len(Iva)
                     else loss_fn(model(Itr, Ltr), Ytr).item())
        if vloss < best - 1e-5:
            best, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval(); return model


def predict_proba(model, ids, lengths):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(ids, dtype=np.int64)),
                       torch.from_numpy(np.asarray(lengths, dtype=np.int64)))
        return torch.sigmoid(logits).numpy()
