"""Engenharia de features sem vazamento: Elo, forma recente e confronto direto.

Toda feature de uma partida é calculada usando apenas jogos disputados antes dela,
então o conjunto de treino nunca enxerga informação do futuro.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Chamado periodicamente com o número de partidas processadas desde a última chamada.
ProgressCallback = Callable[[int], None]
PROGRESS_BATCH = 200

ELO_BASE = 1500.0
ELO_K = 32.0
HOME_ADVANTAGE = 60.0
SHORT_WINDOW = 5
LONG_WINDOW = 10

# Valores padrão quando uma seleção não tem histórico anterior na janela.
DEFAULT_WIN_RATE = 0.5
DEFAULT_GOAL_DIFF = 0.0
DEFAULT_REST_DAYS = 30.0

FEATURE_COLUMNS = [
    "neutral",
    "weight",
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_win5",
    "away_win5",
    "home_gd5",
    "away_gd5",
    "home_win10",
    "away_win10",
    "home_rest",
    "away_rest",
    "h2h_n",
    "h2h_home_win_rate",
    "h2h_home_gd",
]


class Elo:
    """Rastreador de Elo cronológico com multiplicador por margem de gols e consultas por data."""

    def __init__(self) -> None:
        self.ratings: dict[str, float] = {}
        self._dates: dict[str, list[pd.Timestamp]] = {}
        self._values: dict[str, list[float]] = {}

    def _expected(self, home: float, away: float, neutral: bool) -> float:
        advantage = 0.0 if neutral else HOME_ADVANTAGE
        return 1.0 / (1.0 + 10 ** ((away - (home + advantage)) / 400.0))

    @staticmethod
    def _multiplier(goal_diff: int, winner_gap: float) -> float:
        margin = abs(goal_diff)
        if margin == 0:
            return 1.0
        return math.log(margin + 1) * (2.2 / (winner_gap * 0.001 + 2.2))

    def _record(self, team: str, when: pd.Timestamp, rating: float) -> None:
        self._dates.setdefault(team, []).append(when)
        self._values.setdefault(team, []).append(rating)

    def fit(
        self, results: pd.DataFrame, on_progress: ProgressCallback | None = None
    ) -> pd.DataFrame:
        home_elos, away_elos = [], []
        since_report = 0
        for row in results.itertuples(index=False):
            rh = self.ratings.get(row.home_team, ELO_BASE)
            ra = self.ratings.get(row.away_team, ELO_BASE)
            home_elos.append(rh)
            away_elos.append(ra)

            advantage = 0.0 if row.neutral else HOME_ADVANTAGE
            if row.outcome == 0:
                actual, gap = 1.0, (rh + advantage) - ra
            elif row.outcome == 2:
                actual, gap = 0.0, ra - (rh + advantage)
            else:
                actual, gap = 0.5, 0.0

            delta = ELO_K * self._multiplier(row.goal_diff, gap) * (
                actual - self._expected(rh, ra, row.neutral)
            )
            self.ratings[row.home_team] = rh + delta
            self.ratings[row.away_team] = ra - delta
            self._record(row.home_team, row.date, rh + delta)
            self._record(row.away_team, row.date, ra - delta)

            since_report += 1
            if on_progress is not None and since_report >= PROGRESS_BATCH:
                on_progress(since_report)
                since_report = 0

        if on_progress is not None and since_report:
            on_progress(since_report)

        out = results.copy()
        out["home_elo"] = home_elos
        out["away_elo"] = away_elos
        out["elo_diff"] = out["home_elo"] - out["away_elo"]
        return out

    def rating_as_of(self, team: str, when: pd.Timestamp) -> float:
        dates = self._dates.get(team)
        if not dates:
            return ELO_BASE
        idx = bisect.bisect_left(dates, when)
        return ELO_BASE if idx == 0 else self._values[team][idx - 1]


class Form:
    """Taxa de vitória, saldo de gols e dias de descanso móveis por seleção."""

    def __init__(self) -> None:
        self._by_team: dict[str, pd.DataFrame] = {}

    @staticmethod
    def _to_long(results: pd.DataFrame) -> pd.DataFrame:
        home = pd.DataFrame(
            {
                "match_id": results["match_id"],
                "date": results["date"],
                "team": results["home_team"],
                "won": (results["outcome"] == 0).astype(float),
                "gd": results["goal_diff"].astype(float),
                "side": "home",
            }
        )
        away = pd.DataFrame(
            {
                "match_id": results["match_id"],
                "date": results["date"],
                "team": results["away_team"],
                "won": (results["outcome"] == 2).astype(float),
                "gd": (-results["goal_diff"]).astype(float),
                "side": "away",
            }
        )
        return pd.concat([home, away], ignore_index=True).sort_values(["team", "date"])

    def fit(self, results: pd.DataFrame) -> pd.DataFrame:
        long = self._to_long(results)
        grouped = long.groupby("team", sort=False)

        def rolling(series: pd.Series, window: int) -> pd.Series:
            # shift(1) descarta a partida atual; o rolling fica dentro do grupo.
            return series.shift(1).rolling(window, min_periods=1).mean()

        long["win5"] = grouped["won"].transform(lambda s: rolling(s, SHORT_WINDOW))
        long["gd5"] = grouped["gd"].transform(lambda s: rolling(s, SHORT_WINDOW))
        long["win10"] = grouped["won"].transform(lambda s: rolling(s, LONG_WINDOW))
        long["rest"] = grouped["date"].diff().dt.days

        for team, frame in long.groupby("team", sort=False):
            self._by_team[team] = frame[["date", "won", "gd"]].reset_index(drop=True)

        wide = long.pivot_table(
            index="match_id", columns="side", values=["win5", "gd5", "win10", "rest"]
        )
        wide.columns = [f"{side}_{metric}" for metric, side in wide.columns]
        out = results.merge(wide.reset_index(), on="match_id", how="left")
        return self._fill_defaults(out)

    @staticmethod
    def _fill_defaults(df: pd.DataFrame) -> pd.DataFrame:
        for col in ("home_win5", "away_win5", "home_win10", "away_win10"):
            df[col] = df[col].fillna(DEFAULT_WIN_RATE)
        for col in ("home_gd5", "away_gd5"):
            df[col] = df[col].fillna(DEFAULT_GOAL_DIFF)
        for col in ("home_rest", "away_rest"):
            df[col] = df[col].fillna(DEFAULT_REST_DAYS)
        return df

    def latest(self, team: str, when: pd.Timestamp) -> dict[str, float]:
        frame = self._by_team.get(team)
        prior = None if frame is None else frame[frame["date"] < when]
        if prior is None or prior.empty:
            return {"win5": DEFAULT_WIN_RATE, "gd5": DEFAULT_GOAL_DIFF,
                    "win10": DEFAULT_WIN_RATE, "rest": DEFAULT_REST_DAYS}
        return {
            "win5": float(prior.tail(SHORT_WINDOW)["won"].mean()),
            "gd5": float(prior.tail(SHORT_WINDOW)["gd"].mean()),
            "win10": float(prior.tail(LONG_WINDOW)["won"].mean()),
            "rest": float(np.clip((when - prior["date"].iloc[-1]).days, 0, 365)),
        }


class HeadToHead:
    """Confrontos anteriores entre duas seleções, guardados uma vez por par não ordenado."""

    def __init__(self) -> None:
        # chave -> [n, vitórias_da_primeira_seleção, empates, saldo_de_gols_da_primeira_seleção]
        self._pairs: dict[tuple[str, str], list[float]] = {}

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def _view(self, key: tuple[str, str], home: str) -> dict[str, float]:
        record = self._pairs.get(key)
        if record is None or record[0] == 0:
            return {"h2h_n": 0.0, "h2h_home_win_rate": DEFAULT_WIN_RATE,
                    "h2h_home_gd": DEFAULT_GOAL_DIFF}
        n, first_wins, draws, first_gd = record
        if home == key[0]:
            wins, goal_diff = first_wins, first_gd
        else:
            wins, goal_diff = n - first_wins - draws, -first_gd
        return {"h2h_n": n, "h2h_home_win_rate": wins / n, "h2h_home_gd": goal_diff / n}

    def _update(self, key: tuple[str, str], home: str, goal_diff: int, outcome: int) -> None:
        record = self._pairs.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        first = key[0]
        record[0] += 1
        record[3] += goal_diff if home == first else -goal_diff
        if outcome == 1:
            record[2] += 1
        else:
            home_won = outcome == 0
            first_won = home_won if home == first else not home_won
            record[1] += 1.0 if first_won else 0.0

    def fit(self, results: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for row in results.itertuples(index=False):
            key = self._key(row.home_team, row.away_team)
            rows.append(self._view(key, row.home_team))
            self._update(key, row.home_team, row.goal_diff, row.outcome)
        out = results.copy()
        for col in ("h2h_n", "h2h_home_win_rate", "h2h_home_gd"):
            out[col] = [r[col] for r in rows]
        return out

    def lookup(self, home: str, away: str) -> dict[str, float]:
        return self._view(self._key(home, away), home)


@dataclass
class FeatureSet:
    """Estado das features já ajustado, reutilizado ao pontuar uma nova partida."""

    elo: Elo
    form: Form
    h2h: HeadToHead


def build_features(
    results: pd.DataFrame, on_progress: ProgressCallback | None = None
) -> tuple[pd.DataFrame, FeatureSet]:
    elo, form, h2h = Elo(), Form(), HeadToHead()
    table = h2h.fit(form.fit(elo.fit(results, on_progress=on_progress)))
    table["neutral"] = table["neutral"].astype(float)
    return table, FeatureSet(elo=elo, form=form, h2h=h2h)


def match_row(
    features: FeatureSet, home: str, away: str, when: pd.Timestamp, neutral: bool, weight: float
) -> pd.DataFrame:
    """Monta um DataFrame de uma linha com as features de uma partida não disputada."""
    home_elo = features.elo.rating_as_of(home, when)
    away_elo = features.elo.rating_as_of(away, when)
    hf, af = features.form.latest(home, when), features.form.latest(away, when)
    h2h = features.h2h.lookup(home, away)
    row = {
        "neutral": float(neutral),
        "weight": weight,
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": home_elo - away_elo,
        "home_win5": hf["win5"], "away_win5": af["win5"],
        "home_gd5": hf["gd5"], "away_gd5": af["gd5"],
        "home_win10": hf["win10"], "away_win10": af["win10"],
        "home_rest": hf["rest"], "away_rest": af["rest"],
        **h2h,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
