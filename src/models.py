"""The three machine-learning models used in this project (same three for both tasks).

| Model                 | Regression (RUL)        | Classification (fault risk) | Syllabus unit        |
|-----------------------|-------------------------|-----------------------------|----------------------|
| Linear model          | Ridge Regression        | Logistic Regression         | Unit II + Unit IV    |
| Bagging ensemble      | Random Forest           | Random Forest               | Unit III + Unit IV   |
| Boosting ensemble     | HistGradientBoosting    | HistGradientBoosting        | Unit III             |
"""
from __future__ import annotations

from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg

RS = cfg.RANDOM_STATE
RIDGE, FOREST, BOOST = "Ridge Regression", "Random Forest", "Gradient Boosting"


def regression_models() -> dict:
    return {
        RIDGE: Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        FOREST: RandomForestRegressor(100, max_depth=14, min_samples_leaf=5, max_features=0.5,
                                      n_jobs=-1, random_state=RS),
        BOOST: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=RS),
    }


# Small hyper-parameter searches (GridSearchCV for the linear model, RandomizedSearchCV for the trees)
SEARCHES = {
    RIDGE: ("GridSearchCV", {"model__alpha": [0.1, 1, 10, 100, 1000]}, None),
    FOREST: ("RandomizedSearchCV", {"max_depth": [10, 14, 18], "min_samples_leaf": [3, 5, 10, 20],
                                    "max_features": [0.3, 0.5, 0.8]}, 4),
    BOOST: ("RandomizedSearchCV", {"learning_rate": [0.03, 0.05, 0.08, 0.12], "max_iter": [150, 250, 400],
                                   "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 50, 100]}, 6),
}


def classification_models() -> dict:
    return {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("model", LogisticRegression(class_weight="balanced", max_iter=2000))]),
        FOREST: RandomForestClassifier(100, max_depth=14, min_samples_leaf=5, max_features=0.5,
                                       class_weight="balanced", n_jobs=-1, random_state=RS),
        BOOST: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced",
                                              random_state=RS),
    }


def is_tree_model(est) -> bool:
    """True if SHAP's fast TreeExplainer supports the estimator."""
    return isinstance(est, (RandomForestRegressor, HistGradientBoostingRegressor))
