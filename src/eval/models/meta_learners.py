"""F_π meta-learners for Phase E: GB / MLP / linear over z(x), as binary-relevance multi-label
stacking (one estimator per strategy column). GradientBoosting/LogisticRegression raise on a
single-class train column (common for rare classes in a fold); _PerColumn falls back to a constant
predictor there. GB is the primary learner (interpretable: feature_importances_ per column). No
prior order is assumed among the three (IT&I is not a reference)."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression


class _PerColumn:
    def __init__(self, make):
        self.make = make

    def __getstate__(self):
        # `make` is a factory lambda used only during fit; drop it so a fitted _PerColumn is
        # picklable (joblib.dump for production persistence). predict_proba needs only self.cols,
        # whose fitted estimators pickle fine. Behavior-neutral — Phase E never pickled this object.
        s = self.__dict__.copy()
        s["make"] = None
        return s

    def fit(self, Z, Y):
        Y = np.asarray(Y)
        self.cols = []
        for c in range(Y.shape[1]):
            yc = (Y[:, c] >= 0.5).astype(int)
            u = np.unique(yc)
            if u.size < 2:
                self.cols.append(("const", float(u[0])))
            else:
                est = self.make()
                est.fit(Z, yc)
                self.cols.append(("est", est))
        return self

    def predict_proba(self, Z):
        Z = np.asarray(Z)
        out = np.zeros((Z.shape[0], len(self.cols)), dtype=np.float64)
        for c, (kind, obj) in enumerate(self.cols):
            if kind == "const":
                out[:, c] = obj
            else:
                out[:, c] = obj.predict_proba(Z)[:, 1]
        return out


def _mean_of_logits(seed=0):
    """Ablation arm: the untrained baseline of the DeSSerT-2025 design, registered here so that
    emit_plan.py can produce a metamodel-free plan Π_a through the ordinary --learner path.
    Requires RAW logits (emit_plan fits on unstandardised z(x), which is what this needs)."""
    from meta_ablation import MeanOfLogits
    return MeanOfLogits(n_models=3, n_classes=4)


LEARNERS = {
    "gb":     lambda seed=0: _PerColumn(lambda: GradientBoostingClassifier(random_state=seed)),
    "mean":   _mean_of_logits,
    "mlp":    lambda seed=0: _PerColumn(lambda: MLPClassifier(hidden_layer_sizes=(64,),
                                                              max_iter=500, random_state=seed)),
    "linear": lambda seed=0: _PerColumn(lambda: LogisticRegression(max_iter=1000, random_state=seed)),
}
