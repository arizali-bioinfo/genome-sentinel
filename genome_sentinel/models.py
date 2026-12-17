"""Model layer: train several classifiers on one fixed feature space, compare
them, calibrate, and persist the winner together with its featuriser.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import KmerFeaturizer
from .ingestion import Dataset

RANDOM_STATE = 2026


def build_candidates(fast: bool = False) -> dict[str, Any]:
    cands = {
        "random_forest": RandomForestClassifier(
            n_estimators=200 if not fast else 80, max_depth=None,
            min_samples_split=2, n_jobs=-1, random_state=RANDOM_STATE),
        # Linear models see features on very different scales (k-mer frequencies
        # near zero, positional indicators at 0/1), so they are scaled first.
        "logistic_regression": Pipeline([
            ("scale", StandardScaler(with_mean=True)),
            ("clf", LogisticRegression(max_iter=3000,
                                       random_state=RANDOM_STATE))]),
        "linear_svm": Pipeline([
            ("scale", StandardScaler(with_mean=True)),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="linear", C=1.0, random_state=RANDOM_STATE),
                ensemble=False, cv=3))]),
    }
    if not fast:
        cands["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators=150, random_state=RANDOM_STATE)
        cands["random_forest_deep"] = RandomForestClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=1,
            n_jobs=-1, random_state=RANDOM_STATE)
    return cands


@dataclass
class Metrics:
    accuracy: float
    balanced_accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc: float | None
    brier: float | None
    confusion: list[list[int]]
    report: str = ""
    n: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("report", None)
        return d


def evaluate(model, X, y, classes: Sequence[str]) -> Metrics:
    pred = model.predict(X)
    proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    auc = brier = None
    if proba is not None:
        try:
            if len(classes) == 2:
                auc = float(roc_auc_score(y, proba[:, 1]))
                brier = float(brier_score_loss((np.asarray(y) == 1).astype(int), proba[:, 1]))
            else:
                auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
                oh = np.zeros_like(proba)
                oh[np.arange(len(y)), np.asarray(y)] = 1.0
                brier = float(np.mean(np.sum((proba - oh) ** 2, axis=1)))
        except ValueError:
            pass
    return Metrics(
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        precision_macro=float(precision_score(y, pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y, pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y, pred, average="macro", zero_division=0)),
        roc_auc=auc, brier=brier,
        confusion=confusion_matrix(y, pred).tolist(),
        report=classification_report(y, pred, target_names=list(classes), zero_division=0),
        n=len(y),
    )


@dataclass
class TrainedModel:
    name: str
    estimator: Any
    featurizer: KmerFeaturizer
    classes: list[str]
    test_metrics: Metrics
    train_metrics: Metrics
    cv_mean: float
    cv_std: float
    params: dict
    train_seconds: float
    split: dict = field(default_factory=dict)

    # ------------------------------------------------------------- inference
    def predict_proba_seq(self, seq: str) -> np.ndarray:
        x = self.featurizer.transform_one(seq).reshape(1, -1)
        return self.estimator.predict_proba(x)[0]

    def predict_seq(self, seq: str) -> tuple[str, float, np.ndarray]:
        p = self.predict_proba_seq(seq)
        i = int(np.argmax(p))
        return self.classes[i], float(p[i]), p

    def predict_proba_many(self, seqs: Sequence[str]) -> np.ndarray:
        X = self.featurizer.transform(seqs)
        return self.estimator.predict_proba(X)

    # ------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self.estimator, "featurizer": self.featurizer,
                     "classes": self.classes, "name": self.name}, d / "model.joblib")
        (d / "model_card.json").write_text(json.dumps(self.card(), indent=2))
        return d / "model.joblib"

    @staticmethod
    def load(path: str | Path) -> dict:
        return joblib.load(Path(path))

    def card(self) -> dict:
        """The 'sequence model card' proposed in the synopsis."""
        return {
            "model": self.name,
            "classes": self.classes,
            "features": {
                "k": self.featurizer.k,
                "n_features": self.featurizer.n_features,
                "positional": self.featurizer.use_positional,
                "composition": self.featurizer.use_composition,
            },
            "hyperparameters": self.params,
            "cross_validation": {"mean_f1_macro": self.cv_mean, "std": self.cv_std},
            "test_metrics": self.test_metrics.to_dict(),
            "train_metrics": self.train_metrics.to_dict(),
            "split": self.split,
            "train_seconds": self.train_seconds,
            "random_state": RANDOM_STATE,
            "note": "Robustness fields are added by RobustnessEngine.model_card_section().",
        }


class ModelRegistry:
    """Trains every candidate on one fixed feature space and keeps the comparison."""

    def __init__(self, dataset: Dataset, k: int = 4, use_positional: bool = False,
                 test_size: float = 0.3, fast: bool = False):
        self.dataset = dataset
        self.k = k
        self.fast = fast
        self.featurizer = KmerFeaturizer(
            k=k, alphabet=dataset.profile.alphabet, use_positional=use_positional,
            seq_len=dataset.profile.length_median)
        self.classes = dataset.classes
        y = np.array(dataset.y_index())
        idx = np.arange(len(dataset))
        self.tr_idx, self.te_idx = train_test_split(
            idx, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
        self.featurizer.fit([dataset.sequences[i] for i in self.tr_idx])
        self.X = self.featurizer.transform(dataset.sequences)
        self.y = y
        self.results: dict[str, TrainedModel] = {}

    def train_all(self, cv_folds: int = 5) -> dict[str, TrainedModel]:
        Xtr, ytr = self.X[self.tr_idx], self.y[self.tr_idx]
        Xte, yte = self.X[self.te_idx], self.y[self.te_idx]
        for name, est in build_candidates(fast=self.fast).items():
            t0 = time.time()
            est.fit(Xtr, ytr)
            secs = time.time() - t0
            try:
                cv = cross_val_score(est, Xtr, ytr, cv=StratifiedKFold(
                    cv_folds, shuffle=True, random_state=RANDOM_STATE),
                    scoring="f1_macro", n_jobs=-1)
                cv_mean, cv_std = float(cv.mean()), float(cv.std())
            except Exception:
                cv_mean, cv_std = float("nan"), float("nan")
            self.results[name] = TrainedModel(
                name=name, estimator=est, featurizer=self.featurizer,
                classes=self.classes,
                test_metrics=evaluate(est, Xte, yte, self.classes),
                train_metrics=evaluate(est, Xtr, ytr, self.classes),
                cv_mean=cv_mean, cv_std=cv_std,
                params={k: v for k, v in est.get_params().items()
                        if isinstance(v, (int, float, str, bool, type(None)))},
                train_seconds=secs,
                split={"n_train": int(len(self.tr_idx)), "n_test": int(len(self.te_idx)),
                       "stratified": True, "random_state": RANDOM_STATE},
            )
        return self.results

    def best(self, metric: str = "f1_macro") -> TrainedModel:
        if not self.results:
            self.train_all()
        return max(self.results.values(), key=lambda m: getattr(m.test_metrics, metric))

    def comparison_table(self) -> list[dict]:
        rows = []
        for name, m in self.results.items():
            rows.append({
                "model": name,
                "accuracy": round(m.test_metrics.accuracy, 4),
                "balanced_accuracy": round(m.test_metrics.balanced_accuracy, 4),
                "f1_macro": round(m.test_metrics.f1_macro, 4),
                "roc_auc": round(m.test_metrics.roc_auc, 4) if m.test_metrics.roc_auc else None,
                "brier": round(m.test_metrics.brier, 4) if m.test_metrics.brier else None,
                "cv_f1_macro": round(m.cv_mean, 4),
                "train_seconds": round(m.train_seconds, 2),
            })
        return sorted(rows, key=lambda r: -r["f1_macro"])

    def calibrate(self, model: TrainedModel, method: str = "isotonic") -> TrainedModel:
        cal = CalibratedClassifierCV(model.estimator, method=method, cv="prefit")
        cal.fit(self.X[self.te_idx], self.y[self.te_idx])
        model.estimator = cal
        model.test_metrics = evaluate(cal, self.X[self.te_idx], self.y[self.te_idx], self.classes)
        return model
