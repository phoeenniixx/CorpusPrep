"""Scores a turn from its embedding, so turns no pattern matched still get a decision."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlacementClassifier:
    """A logistic regression over sentence embeddings.

    It is stored as its weights in JSON. Scoring is a dot product, so the
    frozen file does not depend on the scikit-learn version that trained it.
    """

    def __init__(self, coef, intercept: float):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)

    @classmethod
    def fit(cls, X: np.ndarray, label: np.ndarray, C: float, seed: int):
        """Train on combined labels between 0 and 1.

        A turn's class is its label rounded, and its weight is how far the
        label is from 0.5. A turn the sources could not decide therefore has
        almost no say. Returns ``None`` when only one class is present.
        """
        y = label >= 0.5
        weight = np.abs(2 * label - 1)
        if len(set(y[weight > 0])) < 2:
            return None
        model = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        model.fit(X, y, sample_weight=weight)
        return cls(model.coef_[0], model.intercept_[0])

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return the probability that each turn needs a tool call."""
        return 1 / (1 + np.exp(-(X @ self.coef + self.intercept)))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"coef": self.coef.round(6).tolist(), "intercept": round(self.intercept, 6)}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
