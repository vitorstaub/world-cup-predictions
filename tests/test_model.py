import numpy as np
import pandas as pd

from worldcup.features import build_features
from worldcup.model import Prediction, Predictor


class _StubModel:
    def __init__(self, probabilities) -> None:
        self._probabilities = np.array(probabilities)

    def predict_proba(self, _):
        return self._probabilities.reshape(1, -1)


def _predictor(probabilities, sample_results) -> Predictor:
    _, features = build_features(sample_results)
    return Predictor(_StubModel(probabilities), features)


def test_probabilities_sum_to_one(sample_results):
    pred = _predictor([0.5, 0.3, 0.2], sample_results).predict(
        "Brazil", "Chile", pd.Timestamp("2026-06-20")
    )
    assert abs(pred.home_win + pred.draw + pred.away_win - 1.0) < 1e-9


def test_symmetric_averaging_cancels_home_bias(sample_results):
    pred = _predictor([0.6, 0.25, 0.15], sample_results).predict(
        "Brazil", "Chile", pd.Timestamp("2026-06-20")
    )
    assert abs(pred.home_win - pred.away_win) < 1e-9


def test_confidence_and_most_likely():
    pred = Prediction("Brazil", "Chile", pd.Timestamp("2026-06-20"), 0.2, 0.7, 0.1)
    assert pred.most_likely == "Empate"
    assert pred.confidence == "alta"

    toss_up = Prediction("Brazil", "Chile", pd.Timestamp("2026-06-20"), 0.34, 0.33, 0.33)
    assert toss_up.confidence == "baixa"
