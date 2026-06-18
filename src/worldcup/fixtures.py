"""Metadados dos jogos da Copa do Mundo de 2026 (data, grupo, estádio).

A tabela incluída vem da mesma fonte pública do projeto de referência.
Todas as partidas da Copa do Mundo são disputadas em sedes neutras.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from worldcup.data import canonical_name

FIXTURES_PATH = Path(__file__).with_name("fixtures_2026.csv")


@dataclass(frozen=True)
class Fixture:
    home: str
    away: str
    date: date
    group: str
    stadium: str


def _parse_teams(teams: str) -> tuple[str, str] | None:
    if " v " not in teams:
        return None
    home, away = teams.split(" v ", 1)
    return canonical_name(home), canonical_name(away)


def load_fixtures(path: Path = FIXTURES_PATH) -> dict[frozenset[str], Fixture]:
    df = pd.read_csv(path)
    fixtures: dict[frozenset[str], Fixture] = {}
    for row in df.itertuples(index=False):
        teams = _parse_teams(str(row.teams))
        if teams is None:
            continue
        home, away = teams
        fixtures[frozenset((home, away))] = Fixture(
            home=home,
            away=away,
            date=pd.Timestamp(row.date_dt).date(),
            group=str(row.group),
            stadium=str(row.stadium),
        )
    return fixtures


def find_fixture(home: str, away: str) -> Fixture | None:
    return load_fixtures().get(frozenset((canonical_name(home), canonical_name(away))))
