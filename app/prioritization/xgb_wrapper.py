"""
Wrapper de XGBClassifier con etiquetas de texto (low/medium/high/critical).

Vive en app/ (y no en ml/) porque el artefacto joblib lo referencia y el
runtime debe poder despicklearlo sin la carpeta de entrenamiento.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder

CLASSES = ("low", "medium", "high", "critical")
RANDOM_STATE = 42


class LabeledXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=100, max_depth=4, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

    def fit(self, X, y):
        from xgboost import XGBClassifier

        self.encoder_ = LabelEncoder().fit(list(CLASSES))
        self.model_ = XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1,
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
        )
        encoded = self.encoder_.transform(y)
        # Pesos inversos a la frecuencia: la clase "baja" es minoritaria en
        # inventarios financieros reales.
        counts = np.bincount(encoded, minlength=len(CLASSES)).astype(float)
        weights = (len(encoded) / (len(CLASSES) * np.maximum(counts, 1)))[encoded]
        self.model_.fit(np.asarray(X, dtype=float), encoded, sample_weight=weights)
        self.classes_ = self.encoder_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.encoder_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_
