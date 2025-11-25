"""Small sklearn-based text classifier for demo purposes.

Provides train/save/load/predict helpers suitable for unit tests and CI.
"""
from __future__ import annotations

from typing import Iterable, List, Tuple
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


ModelType = Pipeline


def train_model(texts: Iterable[str], labels: Iterable[str]) -> ModelType:
    """Train and return a sklearn Pipeline model.

    The dataset is intentionally tiny for CI speed; extend for experiments.
    """
    pipeline = Pipeline(
        [
            ("vect", CountVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(list(texts), list(labels))
    return pipeline


def predict(model: ModelType, texts: Iterable[str]) -> List[str]:
    """Return predicted labels for the given texts."""
    return list(model.predict(list(texts)))


def save_model(model: ModelType, path: str) -> None:
    joblib.dump(model, path)


def load_model(path: str) -> ModelType:
    return joblib.load(path)


def demo_dataset() -> Tuple[List[str], List[str]]:
    """Return a tiny demo training dataset (texts, labels).

    Labels: "pos" / "neg"
    """
    texts = [
        "I love this product, it is fantastic",
        "Absolutely terrible, I hate it",
        "Very satisfied with the purchase",
        "Worst experience ever, not recommended",
        "Happy with the quality and support",
        "This is bad, broke within days",
    ]
    labels = ["pos", "neg", "pos", "neg", "pos", "neg"]
    return texts, labels
