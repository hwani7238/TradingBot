from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report


@dataclass
class TrainedModel:
    model: HistGradientBoostingClassifier
    classes: np.ndarray


def train_classifier(x_train: pd.DataFrame, y_train: pd.Series) -> TrainedModel:
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=4,
        max_iter=300,
        min_samples_leaf=50,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return TrainedModel(model=model, classes=model.classes_)


def predict_proba(trained: TrainedModel, x: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    proba = trained.model.predict_proba(x)
    return trained.classes, proba


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, digits=4)
