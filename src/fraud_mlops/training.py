"""Construcción del pipeline de sklearn + LightGBM y métricas de evaluación."""

from __future__ import annotations

import numpy as np

from fraud_mlops.config import CARD_FEATURES, CATEGORICAL_FEATURES, MERCHANT_FEATURES, REQUEST_COLUMNS


def feature_columns() -> tuple[list[str], list[str]]:
    """(numéricas, categóricas) que consume el modelo."""
    all_cols = REQUEST_COLUMNS + CARD_FEATURES + MERCHANT_FEATURES
    categorical = [c for c in all_cols if c in CATEGORICAL_FEATURES]
    numeric = [c for c in all_cols if c not in CATEGORICAL_FEATURES]
    return numeric, categorical


def build_preprocessor(numeric: list[str] | None = None, categorical: list[str] | None = None):
    """Preprocesamiento con transformadores estándar de sklearn (sin código propio en el pickle del modelo).

    Numéricas: `SimpleImputer` con -1 (= "sin historial"). Además de imputar, valida la entrada y convierte
    enteros nulos de pandas (`Int32/Int64` con `pandas.NA`, como llegan desde `score_batch` o Feature Views)
    a float; un `passthrough` los dejaría pasar y scikit-learn fallaría en inferencia.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    if numeric is None or categorical is None:
        numeric, categorical = feature_columns()
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="constant", fill_value=-1.0, keep_empty_features=True), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="desconocido")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(params: dict, scale_pos_weight: float, numeric: list[str] | None = None,
                   categorical: list[str] | None = None):
    """Preprocesamiento + LightGBM en un solo artefacto (lo que se registra en UC)."""
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import Pipeline

    clf = LGBMClassifier(objective="binary", scale_pos_weight=scale_pos_weight, verbose=-1, **params)
    return Pipeline([("preprocess", build_preprocessor(numeric, categorical)), ("classifier", clf)])


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
