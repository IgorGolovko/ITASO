#!/usr/bin/env python
"""features-MLP: small multi-label classifier over the 12 IL-features (f1–f12).

Deliberately small (12 inputs, ~10⁴ rows). BCEWithLogitsLoss with a CAPPED pos_weight
(uncapped weights on rare strenc/meta destabilize training). Early stopping monitors the
weighted validation BCE on a prevalence-stratified slice — a strenc/meta macro-F1 monitor
can see zero positives in a small val slice and degenerate.
"""
import numpy as np
import torch
import torch.nn as nn

POS_WEIGHT_CAP = 20.0


def compute_pos_weight(Y_train, cap=POS_WEIGHT_CAP):
    Y = np.asarray(Y_train, dtype=np.float32)
    n = Y.shape[0]
    pos = Y.sum(axis=0)
    neg = n - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(pos > 0, neg / np.maximum(pos, 1e-9), cap)
    return np.minimum(w, cap).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, n_in=12, n_out=4, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, n_out),
        )

    def forward(self, x):
        return self.net(x)


def _strat_buckets(Y):
    # prevalence bucket = (has_strenc, has_meta) so the val split keeps rare classes represented
    s = (Y[:, 2] >= 0.5).astype(int)
    m = (Y[:, 3] >= 0.5).astype(int)
    return s * 2 + m


def _stratified_val_idx(Y, val_frac, rng):
    idx_val = []
    buckets = _strat_buckets(Y)
    for b in np.unique(buckets):
        rows = np.where(buckets == b)[0]
        rng.shuffle(rows)
        k = max(1, int(round(len(rows) * val_frac))) if len(rows) > 1 else 0
        idx_val.extend(rows[:k].tolist())
    val_mask = np.zeros(len(Y), dtype=bool)
    val_mask[idx_val] = True
    return val_mask


def fit(X, Y, seed=0, max_epochs=200, patience=15, batch=256,
        lr=1e-3, weight_decay=1e-4, val_frac=0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    val_mask = _stratified_val_idx(Y, val_frac, rng)
    Xtr, Ytr = X[~val_mask], Y[~val_mask]
    Xva, Yva = X[val_mask], Y[val_mask]

    pos_w = torch.tensor(compute_pos_weight(Ytr))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xva_t, Yva_t = torch.from_numpy(Xva), torch.from_numpy(Yva)
    n = Xtr_t.shape[0]

    best_val, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            bi = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[bi]), Ytr_t[bi])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva_t), Yva_t).item() if len(Xva_t) else loss_fn(model(Xtr_t), Ytr_t).item()
        if vloss < best_val - 1e-5:
            best_val, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        return torch.sigmoid(logits).numpy()
