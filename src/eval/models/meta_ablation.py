"""Ablation arms for the stacking claim of DeSSerT-2025, measured on the canonical corpus.

The published ablation compares the LEARNED aggregation against (a) simple averaging of the base
logits and (b) removal of individual base models. Phase E measured neither: its floor was the best
single base model, which is a different comparand — a learned rule can beat a naive average while
still not exceeding the strongest member. This module supplies the two missing arms.

Two conventions matter and are pinned by tests:
  * `MeanOfLogits` averages across MODELS per strategy column (not across classes), consumes RAW
    logits (standardising them would destroy the scale the average is defined on), and ignores the
    template one-hot — that block only means something to a learned rule.
  * `drop_model_columns` removes one model's |Ω| logit columns and keeps the template one-hot, so
    the ablated arm differs from the full arm in exactly one thing.
"""
import numpy as np

TAU_GRID = [round(0.05 * i, 2) for i in range(1, 20)]      # 0.05 … 0.95


class MeanOfLogits:
    """Untrained baseline: score(ω) = σ(mean_i z_i[ω]). fit() is a no-op by design."""

    def __init__(self, n_models=3, n_classes=4):
        self.n_models = n_models
        self.n_classes = n_classes

    def fit(self, Z=None, Y=None):
        return self

    def predict_proba(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        k = self.n_models * self.n_classes
        blocks = Z[:, :k].reshape(len(Z), self.n_models, self.n_classes)
        return 1.0 / (1.0 + np.exp(-blocks.mean(axis=1)))


def drop_model_columns(Z, model_index, n_models=3, n_classes=4):
    assert 0 <= model_index < n_models, f"model_index {model_index} outside 0..{n_models - 1}"
    Z = np.asarray(Z)
    k = n_models * n_classes
    keep = [c for c in range(k) if not (n_classes * model_index <= c < n_classes * (model_index + 1))]
    return np.concatenate([Z[:, keep], Z[:, k:]], axis=1)


def best_tau_f1(y_true, p, taus=TAU_GRID):
    """Best F1 over the threshold grid — calibration-free comparison between differently
    calibrated arms (Phase E's lesson: a single shared ζ penalises the uncalibrated arm).

    Ties are broken toward the HIGHEST threshold: several τ often reach the same F1 (any τ that
    falls in the same gap between sorted scores gives identical predictions), and among equals the
    most selective one is the honest operating point to report.
    """
    y = np.asarray(y_true) >= 0.5
    p = np.asarray(p)
    scored = []
    for t in taus:
        yhat = p >= t
        tp = int(np.logical_and(y, yhat).sum())
        fp = int(np.logical_and(~y, yhat).sum())
        fn = int(np.logical_and(y, ~yhat).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        scored.append((2 * prec * rec / (prec + rec) if (prec + rec) else 0.0, t))
    top = max(f1 for f1, _ in scored)
    return top, max(t for f1, t in scored if f1 == top)


def arm_names(stems):
    return ["full-gb", "mean-logits"] + [f"drop-{s}" for s in stems]
