#!/usr/bin/env python
"""N₂ — Autoencoder + classification head over the 12 IL-features (§2.2.3). Joint loss
L = BCE(head) + λ·MSE(reconstruction); the bottleneck acts as a representation regularizer.
Tests whether the AE bottleneck buys anything over the plain features-MLP."""
import pathlib, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mlp import compute_pos_weight, _stratified_val_idx


class AEHead(nn.Module):
    def __init__(self, n_in=12, bottleneck=8, n_out=4, p_drop=0.2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, bottleneck), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(bottleneck, 16), nn.ReLU(), nn.Linear(16, n_in))
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(bottleneck, n_out))

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), self.decoder(z)


def fit(X, Y, seed=0, lam=1.0, max_epochs=200, patience=15, batch=256,
        lr=1e-3, weight_decay=1e-4, val_frac=0.1):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float32); Y = np.asarray(Y, dtype=np.float32)
    vmask = _stratified_val_idx(Y, val_frac, rng); tr, va = ~vmask, vmask
    pos_w = torch.tensor(compute_pos_weight(Y[tr]))
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w); mse = nn.MSELoss()
    model = AEHead()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xtr, Ytr = torch.from_numpy(X[tr]), torch.from_numpy(Y[tr])
    Xva, Yva = torch.from_numpy(X[va]), torch.from_numpy(Y[va])
    n = Xtr.shape[0]
    best, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, batch):
            bi = perm[i:i + batch]
            opt.zero_grad()
            logits, recon = model(Xtr[bi])
            loss = bce(logits, Ytr[bi]) + lam * mse(recon, Xtr[bi])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            if len(Xva):
                lv, _ = model(Xva); vloss = bce(lv, Yva).item()   # early stop on classification BCE
            else:
                lt, _ = model(Xtr); vloss = bce(lt, Ytr).item()
        if vloss < best - 1e-5:
            best, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval(); return model


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        return torch.sigmoid(logits).numpy()
