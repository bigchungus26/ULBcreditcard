"""Combine explainable rule flags with an unsupervised IsolationForest.

Per transaction the detector produces ``(rule severity, anomaly score)`` and
applies the flag policy:

* a transaction hit by any severity-'high' rule is always flagged;
* otherwise it is flagged when its anomaly score clears the threshold.

The IsolationForest is fit purely unsupervised. Fraud labels enter only
through ``pick_threshold``, which must be given *training* labels: it picks
the highest score cutoff whose combined flag set still reaches the recall
target — i.e. the smallest flag volume consistent with the recall goal.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2}


def max_severity(severities: Iterable[str]) -> Optional[str]:
    """The strongest severity in a collection, or None when empty."""
    best = None
    for severity in severities:
        if best is None or SEVERITY_RANK[severity] > SEVERITY_RANK[best]:
            best = severity
    return best


def pick_threshold(
    scores: np.ndarray,
    always_flagged: np.ndarray,
    is_fraud: np.ndarray,
    target_recall: float = 0.90,
) -> float:
    """Highest anomaly-score threshold whose flags (always_flagged OR
    score >= threshold) reach the recall target on the given labels.

    Returns +inf when always_flagged alone already meets the target (no ML
    flags needed). Falls back to the lowest fraud score when even flagging
    every fraud-scored transaction cannot reach it.
    """
    scores = np.asarray(scores, dtype=float)
    always_flagged = np.asarray(always_flagged, dtype=bool)
    is_fraud = np.asarray(is_fraud, dtype=bool)
    n_fraud = int(is_fraud.sum())
    if n_fraud == 0:
        raise ValueError("cannot tune a threshold without any positive labels")

    needed = int(np.ceil(target_recall * n_fraud - 1e-9))
    needed -= int((always_flagged & is_fraud).sum())
    if needed <= 0:
        return float(np.inf)
    remaining = np.sort(scores[is_fraud & ~always_flagged])[::-1]
    if needed > len(remaining):
        return float(remaining[-1])
    return float(remaining[needed - 1])


class CombinedDetector:
    """IsolationForest scorer plus the severity-aware flag policy."""

    def __init__(
        self,
        random_state: int = 42,
        contamination="auto",
        n_estimators: int = 300,
        max_samples: int = 131_072,
    ):
        # max_samples is raised far above sklearn's 256 default because the
        # fraud signature (exact_full_drain, dest_gap_ratio ~ 1) covers only
        # ~0.1% of rows: a 256-row subsample almost never contains one, the
        # feature is then constant within the tree and can never be split
        # on. Bigger subsamples let every tree resolve the rare corner.
        self.forest = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.threshold: Optional[float] = None

    def fit(self, features: pd.DataFrame) -> "CombinedDetector":
        """Unsupervised fit; labels are never seen here."""
        self.forest.fit(features.to_numpy(dtype=float))
        return self

    def anomaly_score(self, features: pd.DataFrame) -> np.ndarray:
        """Higher = more anomalous (negated sklearn score_samples)."""
        return -self.forest.score_samples(features.to_numpy(dtype=float))

    def tune_threshold(
        self,
        scores: np.ndarray,
        always_flagged: np.ndarray,
        is_fraud: np.ndarray,
        target_recall: float = 0.90,
    ) -> float:
        """Pick and store the flag threshold using *training* labels only."""
        self.threshold = pick_threshold(scores, always_flagged, is_fraud, target_recall)
        return self.threshold

    def flag(
        self,
        scores: np.ndarray,
        always_flagged: np.ndarray,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Apply the policy: high-severity rules always flag, the rest need
        an anomaly score at/above the threshold."""
        cutoff = self.threshold if threshold is None else threshold
        if cutoff is None:
            raise RuntimeError("call tune_threshold() first or pass a threshold")
        return np.asarray(always_flagged, dtype=bool) | (
            np.asarray(scores, dtype=float) >= cutoff
        )
