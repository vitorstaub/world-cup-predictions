"""Resultados sintéticos usados nos testes (sem acesso à rede)."""

from __future__ import annotations

import pandas as pd
import pytest

from worldcup import AWAY_WIN, DRAW, HOME_WIN


def make_results(rows: list[tuple]) -> pd.DataFrame:
    records = []
    for date, home, away, hs, away_score, neutral in rows:
        outcome = HOME_WIN if hs > away_score else AWAY_WIN if hs < away_score else DRAW
        records.append({
            "date": pd.Timestamp(date),
            "home_team": home, "away_team": away,
            "home_score": hs, "away_score": away_score,
            "neutral": neutral, "weight": 1.0,
            "goal_diff": hs - away_score, "outcome": outcome,
        })
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    df["match_id"] = df.index
    return df


@pytest.fixture
def sample_results() -> pd.DataFrame:
    # Brazil vence o Chile com consistência; a Argentina fica no meio.
    return make_results([
        ("2010-01-01", "Brazil", "Chile", 3, 0, False),
        ("2010-03-01", "Chile", "Brazil", 0, 2, False),
        ("2010-06-01", "Argentina", "Chile", 2, 1, True),
        ("2010-09-01", "Brazil", "Argentina", 1, 1, True),
        ("2011-01-01", "Chile", "Argentina", 0, 1, False),
        ("2011-03-01", "Brazil", "Chile", 4, 1, True),
        ("2011-06-01", "Argentina", "Brazil", 0, 2, False),
        ("2011-09-01", "Chile", "Brazil", 1, 3, False),
    ])
