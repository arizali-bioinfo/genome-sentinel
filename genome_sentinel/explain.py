"""Explainability: feature importance, permutation importance, SHAP where
available, and attribution mapped from k-mer coordinates back onto positions.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.inspection import permutation_importance

from .models import TrainedModel


class Explainer:
    def __init__(self, model: TrainedModel):
        self.model = model
        self.names = model.featurizer.names_

    @staticmethod
    def _inner(est):
        """Unwrap Pipeline / CalibratedClassifierCV to reach the fitted estimator."""
        seen = 0
        while seen < 6:
            seen += 1
            if hasattr(est, "named_steps"):
                est = list(est.named_steps.values())[-1]
            elif hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
                inner = getattr(est.calibrated_classifiers_[0], "estimator", None)
                if inner is None:
                    break
                est = inner
            elif hasattr(est, "estimator") and not hasattr(est, "coef_") \
                    and not hasattr(est, "feature_importances_"):
                est = est.estimator
            else:
                break
        return est

    # ------------------------------------------------------------- global
    def feature_importance(self, top: int = 20) -> list[dict]:
        inner = self._inner(self.model.estimator)
        if hasattr(inner, "feature_importances_"):
            vals = np.asarray(inner.feature_importances_, dtype=float)
            kind = "impurity"
        elif hasattr(inner, "coef_"):
            coef = np.asarray(inner.coef_, dtype=float)
            vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
            kind = "absolute coefficient"
        else:
            return []
        order = np.argsort(-vals)[:top]
        return [{"feature": self.names[i], "importance": float(vals[i]), "kind": kind}
                for i in order]

    def signed_weights(self, class_index: int = 1, top: int = 12) -> dict:
        """Signed contribution per feature, for linear models."""
        inner = self._inner(self.model.estimator)
        if not hasattr(inner, "coef_"):
            return {}
        coef = np.asarray(inner.coef_, dtype=float)
        row = coef[min(class_index, coef.shape[0] - 1)] if coef.ndim > 1 else coef
        order = np.argsort(row)
        return {
            "towards": [{"feature": self.names[i], "weight": float(row[i])}
                        for i in order[::-1][:top]],
            "against": [{"feature": self.names[i], "weight": float(row[i])}
                        for i in order[:top]],
        }

    def permutation_importance(self, X, y, n_repeats: int = 5, top: int = 20) -> list[dict]:
        r = permutation_importance(self.model.estimator, X, y, n_repeats=n_repeats,
                                   random_state=2026, scoring="f1_macro", n_jobs=-1)
        order = np.argsort(-r.importances_mean)[:top]
        return [{"feature": self.names[i], "importance": float(r.importances_mean[i]),
                 "std": float(r.importances_std[i]), "kind": "permutation"}
                for i in order]

    # ------------------------------------------------- position attribution
    def positional_attribution(self, seq: str, class_index: int | None = None) -> list[float]:
        """Spread each k-mer's importance across the positions its occurrence covers.

        A k-mer feature is not located at one position: each occurrence spans k
        consecutive bases and the same k-mer may occur several times. The
        attribution of each occurrence is divided equally across its positions
        and summed, giving a track in sequence coordinates.
        """
        fz = self.model.featurizer
        k = fz.k
        est = self._inner(self.model.estimator)
        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            if coef.ndim > 1:
                ci = class_index if class_index is not None else 0
                vals = coef[min(ci, coef.shape[0] - 1)]
            else:
                vals = coef
        elif hasattr(est, "feature_importances_"):
            vals = np.asarray(est.feature_importances_, dtype=float)
        else:
            return [0.0] * len(seq)
        out = np.zeros(len(seq), dtype=float)
        for start, vocab_idx in fz.kmer_positions(seq.upper()):
            share = float(vals[vocab_idx]) / k
            out[start:start + k] += share
        return [float(v) for v in out]

    def shap_values(self, X_background, X_explain, max_display: int = 20):
        """SHAP attributions when the package is installed; otherwise None.

        SHAP is an optional dependency so that the framework still runs on a
        plain laptop install.
        """
        try:
            import shap  # noqa: F401
        except ImportError:
            return None
        import shap
        est = self._inner(self.model.estimator)
        try:
            explainer = shap.TreeExplainer(est)
            return explainer.shap_values(X_explain)
        except Exception:
            try:
                explainer = shap.LinearExplainer(est, X_background)
                return explainer.shap_values(X_explain)
            except Exception:
                return None

    # ---------------------------------------------------- counterfactual
    def counterfactual(self, seq: str, max_edits: int = 8) -> dict:
        """Greedy search for the smallest substitution set that flips the call."""
        m = self.model
        c0, _, probs0 = m.predict_seq(seq)
        i0 = m.classes.index(c0)
        cur = seq
        steps = []
        for _ in range(max_edits):
            # Every single-base candidate for this round is built first and
            # scored in one pass. Same search, same winner, one trip through
            # the featuriser instead of several hundred.
            cands = []
            meta = []
            for i, ref in enumerate(cur):
                if ref not in "ACGT":
                    continue
                for b in "ACGT":
                    if b == ref:
                        continue
                    cands.append(cur[:i] + b + cur[i + 1:])
                    meta.append((i + 1, ref, b))
            if not cands:
                break
            scores = m.predict_proba_many(cands)[:, i0]
            j = int(np.argmin(scores))
            pos, ref, alt = meta[j]
            cur = cands[j]
            cls, _, _ = m.predict_seq(cur)
            steps.append({"position": pos, "ref": ref, "alt": alt,
                          "prob": float(scores[j]), "predicted_class": cls})
            if cls != c0:
                break
        flipped = m.predict_seq(cur)[0] != c0
        return {"baseline_class": c0, "baseline_prob": float(probs0[i0]),
                "flipped": flipped, "n_edits": len(steps) if flipped else None,
                "steps": steps, "final_sequence": cur,
                "note": "A verdict reversible in one or two substitutions is one to "
                        "report with a tolerance figure beside it."}
