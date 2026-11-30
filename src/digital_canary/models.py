"""Beginner-friendly model training and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from .data import FEATURES, TARGET


@dataclass
class ModelRun:
    name: str
    model: object
    metrics: dict[str, float]
    y_test: pd.Series
    probabilities: object


def train_and_compare(data: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    """Train three classifiers on one shared, stratified holdout split."""
    x = data[FEATURES]
    y = data[TARGET].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    candidates = {
        "Logistic Regression": Pipeline(
            [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=220, max_depth=8, min_samples_leaf=6, class_weight="balanced", random_state=seed, n_jobs=-1),
    }
    runs = {}
    rows = []
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities),
        }
        runs[name] = ModelRun(name, model, metrics, y_test, probabilities)
        rows.append({"Model": name, **metrics})
    return runs, pd.DataFrame(rows).set_index("Model"), (x_test, y_test)


def feature_importance(model, feature_names=FEATURES) -> pd.Series:
    """Return native model importance/coefficient magnitude for a readable demo."""
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        values = abs(estimator.coef_[0])
    return pd.Series(values, index=feature_names).sort_values(ascending=False)


def predict_one(model, values: dict[str, float]) -> float:
    """Return model-estimated probability for one telemetry snapshot."""
    return float(model.predict_proba(pd.DataFrame([values])[FEATURES])[0, 1])
