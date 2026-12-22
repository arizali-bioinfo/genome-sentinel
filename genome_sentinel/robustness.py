"""Robustness engine: the measurements that accuracy cannot give."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Callable, Sequence

import numpy as np

from .models import TrainedModel
from .mutations import MUTATION_CLASSES, MutationEngine


@dataclass
class ComparisonResult:
    baseline_class: str
    baseline_prob: float
    mutated_class: str
    mutated_prob: float
    confidence_delta: float
    feature_drift: float
    class_flip: bool
    changed_features: list

    def to_dict(self) -> dict:
        return asdict(self)


class RobustnessEngine:
    def __init__(self, model: TrainedModel, seed: int = 2026):
        self.model = model
        self.engine = MutationEngine(seed)

    # ----------------------------------------------------------- single edit
    def compare(self, original: str, mutated: str) -> ComparisonResult:
        m = self.model
        c0, p0, probs0 = m.predict_seq(original)
        c1, _, probs1 = m.predict_seq(mutated)
        i0 = m.classes.index(c0)
        return ComparisonResult(
            baseline_class=c0, baseline_prob=float(probs0[i0]),
            mutated_class=c1, mutated_prob=float(probs1[i0]),
            confidence_delta=float(probs0[i0] - probs1[i0]),
            feature_drift=m.featurizer.drift(original, mutated),
            class_flip=c0 != c1,
            changed_features=m.featurizer.changed_features(original, mutated, limit=8),
        )

    # --------------------------------------------------------- tolerance
    def mutation_tolerance(self, seq: str, n_trials: int = 200, rate: float = 0.02,
                           prob_tolerance: float = 0.10) -> dict:
        """Fraction of random typed mutations under which the call and its
        confidence both stay within bounds."""
        m = self.model
        c0, _, probs0 = m.predict_seq(seq)
        i0 = m.classes.index(c0)
        p0 = float(probs0[i0])
        n_mut = max(1, int(round(len(seq) * rate)))
        muts = []
        for t in range(n_trials):
            self.engine.reseed(1000 + t)
            muts.append(self.engine.random_load(seq, n_mut))
        # One featurise-and-predict pass over every trial. Scoring them one at
        # a time gives identical numbers but costs far more on a small server.
        probs = m.predict_proba_many(muts)
        stable = flips = 0
        deltas = []
        for row in probs:
            c1 = m.classes[int(np.argmax(row))]
            d = p0 - float(row[i0])
            deltas.append(abs(d))
            if c1 != c0:
                flips += 1
            elif abs(d) <= prob_tolerance:
                stable += 1
        return {
            "tolerance_score": stable / n_trials,
            "class_flip_rate": flips / n_trials,
            "mean_abs_delta": float(np.mean(deltas)),
            "p95_abs_delta": float(np.percentile(deltas, 95)),
            "n_trials": n_trials, "rate_per_base": rate,
            "prob_tolerance": prob_tolerance,
            "baseline_class": c0, "baseline_prob": p0,
        }

    def _scan_profile(self, seq: str, i0: int, base_prob: float) -> list[float]:
        """Mean |Delta p| per position, scored in a single batched pass.

        Substituting every position with each alternative base gives 3n
        variants. They are built first and predicted together, which is the
        same arithmetic as scoring them one by one but one pass through the
        featuriser instead of 3n of them.
        """
        symbols = self.engine.symbols
        variants: list[str] = []
        counts: list[int] = []
        for i, ref in enumerate(seq):
            if ref not in symbols:
                counts.append(0)
                continue
            alts = [b for b in symbols if b != ref]
            variants.extend(self.engine._substitute(seq, i, b) for b in alts)
            counts.append(len(alts))
        if not variants:
            return [0.0] * len(seq)
        probs = self.model.predict_proba_many(variants)[:, i0]
        profile: list[float] = []
        cursor = 0
        for n in counts:
            if not n:
                profile.append(0.0)
                continue
            chunk = probs[cursor:cursor + n]
            cursor += n
            profile.append(float(np.abs(chunk - base_prob).mean()))
        return profile

    # ------------------------------------------------------ positional scan
    def positional_scan(self, seq: str) -> dict:
        m = self.model
        c0, _, probs0 = m.predict_seq(seq)
        i0 = m.classes.index(c0)

        profile = self._scan_profile(seq, i0, float(probs0[i0]))
        order = list(np.argsort(profile)[::-1])
        return {
            "profile": [float(x) for x in profile],
            "baseline_class": c0,
            "baseline_prob": float(probs0[i0]),
            "top_positions": [int(i) + 1 for i in order[:10]],
            "max": float(max(profile)) if profile else 0.0,
            "mean": float(np.mean(profile)) if profile else 0.0,
            "n_evaluations": len(seq) * 3,
        }

    def constraint_agreement(self, profile: Sequence[float],
                             information_content: Sequence[float]) -> dict:
        """Pearson correlation between model sensitivity and dataset constraint."""
        n = min(len(profile), len(information_content))
        if n < 3:
            return {"r": None, "n": n, "note": "too few positions"}
        a = np.asarray(profile[:n], dtype=float)
        b = np.asarray(information_content[:n], dtype=float)
        if a.std() < 1e-12 or b.std() < 1e-12:
            return {"r": None, "n": n, "note": "no variance in one track"}
        r = float(np.corrcoef(a, b)[0, 1])
        strength = ("strong" if abs(r) >= 0.5 else "moderate" if abs(r) >= 0.3
                    else "weak" if abs(r) >= 0.1 else "negligible")
        return {"r": round(r, 3), "n": n, "strength": strength,
                "note": "Correlation between model sensitivity and within-dataset "
                        "information content. A measured quantity, not an assumption."}

    # -------------------------------------------------------- dose response
    def dose_response(self, sequences: Sequence[str], labels: Sequence[str],
                      loads: Sequence[float] = (0, 2, 4, 6, 8, 10, 15, 20, 25, 30),
                      replicates: int = 4, floor: float = 0.70) -> dict:
        m = self.model
        points = []
        for load in loads:
            correct = total = 0
            confs = []
            for r in range(replicates):
                self.engine.reseed(500 + r)
                muts = []
                for s in sequences:
                    n_mut = int(round(len(s) * load / 100.0))
                    muts.append(self.engine.random_load(s, n_mut) if n_mut else s)
                probs = m.predict_proba_many(muts)
                preds = [m.classes[int(i)] for i in probs.argmax(axis=1)]
                correct += sum(1 for p, y in zip(preds, labels) if p == y)
                total += len(labels)
                confs.append(float(probs.max(axis=1).mean()))
                if load == 0:
                    break
            points.append({"load": float(load), "accuracy": correct / total,
                           "mean_confidence": float(np.mean(confs))})
        threshold = None
        for i in range(1, len(points)):
            a, b = points[i - 1], points[i]
            if a["accuracy"] >= floor > b["accuracy"]:
                t = (a["accuracy"] - floor) / max(1e-9, a["accuracy"] - b["accuracy"])
                threshold = a["load"] + t * (b["load"] - a["load"])
                break
        return {"points": points, "floor": floor,
                "tolerance_threshold": round(threshold, 2) if threshold else None,
                "unit": "mutations per 100 bases",
                "n_sequences": len(sequences), "replicates": replicates}

    # ----------------------------------------------------- class comparison
    def class_comparison(self, sequences: Sequence[str], frame: int = 0,
                         classes: Sequence[str] | None = None) -> list[dict]:
        m = self.model
        classes = list(classes or MUTATION_CLASSES)
        rows = []
        # The originals never change across classes, so they are scored once.
        base_probs = m.predict_proba_many(list(sequences))
        base_idx = [int(i) for i in base_probs.argmax(axis=1)]
        base_cls = [m.classes[i] for i in base_idx]
        for ci, cls in enumerate(classes):
            mutants: list[str] = []
            kept: list[int] = []
            for si, s in enumerate(sequences):
                self.engine.reseed(7000 + ci * 97 + si)
                pos = self.engine.rng.randrange(max(1, len(s) - 10))
                rec = self.engine.apply(s, cls, position=pos, frame=frame)
                if rec.failed:
                    continue
                mutants.append(rec.mutated)
                kept.append(si)
            if not mutants:
                continue
            mut_probs = m.predict_proba_many(mutants)
            flips = attempted = 0
            deltas = []
            for row, si in zip(mut_probs, kept):
                i0 = base_idx[si]
                deltas.append(abs(float(base_probs[si][i0]) - float(row[i0])))
                flips += int(m.classes[int(np.argmax(row))] != base_cls[si])
                attempted += 1
            if attempted:
                rows.append({
                    "mutation_class": cls,
                    "description": MUTATION_CLASSES.get(cls, ""),
                    "class_flip_rate": flips / attempted,
                    "mean_abs_delta": float(np.mean(deltas)),
                    "n": attempted,
                })
        return sorted(rows, key=lambda r: -r["class_flip_rate"])

    # ------------------------------------------------------------ model card
    def model_card_section(self, sequences: Sequence[str], labels: Sequence[str],
                           sample: int = 40) -> dict:
        sub = list(sequences)[:sample]
        tol = [self.mutation_tolerance(s, n_trials=40)["tolerance_score"] for s in sub[:12]]
        dose = self.dose_response(sub, list(labels)[:len(sub)], replicates=2)
        return {
            "mean_mutation_tolerance": float(np.mean(tol)) if tol else None,
            "tolerance_threshold": dose["tolerance_threshold"],
            "tolerance_unit": dose["unit"],
            "floor": dose["floor"],
            "note": "Tolerance is reported beside accuracy. Both are conditional on this "
                    "dataset, feature configuration, model and partition.",
        }
