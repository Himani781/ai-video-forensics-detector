"""Light-weight probe on top of the fused features, plus evaluation helpers."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import STREAMS, VideoFeatures, stack


class Detector:
    """Standardise + L2-regularised logistic regression (a 'linear probe')."""

    def __init__(self, streams=STREAMS, C: float = 1.0):
        self.streams = tuple(streams)
        self.pipe = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))

    def fit(self, feats: list[VideoFeatures], labels) -> "Detector":
        self.pipe.fit(stack(feats, self.streams), np.asarray(labels))
        return self

    def predict_proba(self, feats: list[VideoFeatures]) -> np.ndarray:
        """Probability that each video is AI-generated / manipulated (label 1)."""
        return self.pipe.predict_proba(stack(feats, self.streams))[:, 1]

    def save(self, path: str | Path) -> None:
        joblib.dump({"streams": self.streams, "pipe": self.pipe}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        d = joblib.load(path)
        det = cls(d["streams"])
        det.pipe = d["pipe"]
        return det


def evaluate(y_true, scores, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    out = {"n": int(len(y_true)), "acc": float(accuracy_score(y_true, scores >= threshold))}
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, scores))
        out["ap"] = float(average_precision_score(y_true, scores))
    return out


def ablation(train, y_train, test, y_test) -> dict:
    """Score each evidence stream alone and all together: shows what each one contributes."""
    combos = [(s,) for s in STREAMS] + [STREAMS]
    return {"+".join(c): evaluate(y_test, Detector(c).fit(train, y_train).predict_proba(test))
            for c in combos}
