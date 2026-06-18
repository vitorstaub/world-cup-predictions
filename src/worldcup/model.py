"""Treina um classificador de resultados XGBoost e gera previsões de partidas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from worldcup.data import load_results
from worldcup.features import FEATURE_COLUMNS, FeatureSet, build_features, match_row

VALIDATION_START = "2023-01-01"
WORLD_CUP_WEIGHT = 4.0
HIGH_CONFIDENCE = 0.60
MEDIUM_CONFIDENCE = 0.45


@dataclass
class Prediction:
    home: str
    away: str
    date: pd.Timestamp
    home_win: float
    draw: float
    away_win: float

    @property
    def most_likely(self) -> str:
        options = {self.home: self.home_win, "Empate": self.draw, self.away: self.away_win}
        return max(options, key=options.get)

    @property
    def confidence(self) -> str:
        top = max(self.home_win, self.draw, self.away_win)
        if top >= HIGH_CONFIDENCE:
            return "alta"
        return "média" if top >= MEDIUM_CONFIDENCE else "baixa"


def fit_model(table: pd.DataFrame) -> tuple[XGBClassifier, dict[str, float]]:
    """Ajusta o classificador em um corte temporal e reporta as métricas de validação."""
    cutoff = pd.Timestamp(VALIDATION_START)
    train, val = table[table["date"] < cutoff], table[table["date"] >= cutoff]

    model = _new_model()
    model.fit(
        train[FEATURE_COLUMNS],
        train["outcome"],
        eval_set=[(val[FEATURE_COLUMNS], val["outcome"])],
        verbose=False,
    )

    probs = model.predict_proba(val[FEATURE_COLUMNS])
    metrics = {
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "accuracy": float(accuracy_score(val["outcome"], probs.argmax(axis=1))),
        "log_loss": float(log_loss(val["outcome"], probs, labels=[0, 1, 2])),
    }
    return model, metrics


def _new_model() -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=600,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        early_stopping_rounds=50,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )


class Predictor:
    def __init__(self, model: XGBClassifier, features: FeatureSet) -> None:
        self._model = model
        self._features = features

    @classmethod
    def train(cls, refresh: bool = False) -> tuple[Predictor, dict[str, float]]:
        """Carrega os dados, monta as features, ajusta o modelo e retorna as métricas de validação."""
        table, features = build_features(load_results(refresh=refresh))
        model, metrics = fit_model(table)
        return cls(model, features), metrics

    def predict(
        self, home: str, away: str, when: pd.Timestamp, neutral: bool = True
    ) -> Prediction:
        """Tira a média das duas orientações (mando/visitante) para anular o sinal de mando de campo."""
        forward = self._proba(home, away, when, neutral)
        reverse = self._proba(away, home, when, neutral)
        probs = np.array([
            (forward[0] + reverse[2]) / 2,  # vitória do mandante
            (forward[1] + reverse[1]) / 2,  # empate
            (forward[2] + reverse[0]) / 2,  # vitória do visitante
        ])
        probs /= probs.sum()
        return Prediction(home, away, when, float(probs[0]), float(probs[1]), float(probs[2]))

    def _proba(self, home: str, away: str, when: pd.Timestamp, neutral: bool) -> np.ndarray:
        row = match_row(self._features, home, away, when, neutral, WORLD_CUP_WEIGHT)
        return self._model.predict_proba(row)[0]
