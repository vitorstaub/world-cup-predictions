"""Baixa, faz cache e normaliza os resultados internacionais históricos."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd
import requests

from worldcup import AWAY_WIN, DRAW, HOME_WIN

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
CACHE_PATH = Path("data/results.csv")
MIN_SEASON = 2006

# Fontes diferentes grafam algumas seleções de outro jeito; mapeamos para um nome canônico.
NAME_MAP = {
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "China PR": "China",
    "Côte d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Cabo Verde": "Cape Verde",
    "Türkiye": "Turkey",
}

# Importância da competição; maior significa mais informativo sobre a força real.
TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 4.0,
    "FIFA World Cup qualification": 3.0,
    "UEFA Euro": 4.0,
    "Copa América": 4.0,
    "African Cup of Nations": 3.5,
    "AFC Asian Cup": 3.5,
    "UEFA Nations League": 3.0,
    "Friendly": 1.0,
}
DEFAULT_WEIGHT = 2.0

# Nomes em português (BR) das seleções, mapeados para o nome canônico em inglês.
# A busca é feita sem diferenciar maiúsculas, então qualquer capitalização funciona.
PT_NAMES = {
    "argelia": "Algeria",
    "australia": "Australia",
    "austria": "Austria",
    "belgica": "Belgium",
    "bosnia": "Bosnia and Herzegovina",
    "bosnia e herzegovina": "Bosnia and Herzegovina",
    "brasil": "Brazil",
    "cabo verde": "Cape Verde",
    "canada": "Canada",
    "colombia": "Colombia",
    "congo": "Congo DR",
    "rd congo": "Congo DR",
    "republica democratica do congo": "Congo DR",
    "croacia": "Croatia",
    "curacao": "Curaçao",
    "tchequia": "Czech Republic",
    "republica tcheca": "Czech Republic",
    "costa do marfim": "Ivory Coast",
    "equador": "Ecuador",
    "egito": "Egypt",
    "inglaterra": "England",
    "franca": "France",
    "alemanha": "Germany",
    "gana": "Ghana",
    "ira": "Iran",
    "irao": "Iran",
    "iraque": "Iraq",
    "japao": "Japan",
    "jordania": "Jordan",
    "coreia do sul": "South Korea",
    "mexico": "Mexico",
    "marrocos": "Morocco",
    "holanda": "Netherlands",
    "paises baixos": "Netherlands",
    "nova zelandia": "New Zealand",
    "noruega": "Norway",
    "panama": "Panama",
    "paraguai": "Paraguay",
    "catar": "Qatar",
    "arabia saudita": "Saudi Arabia",
    "escocia": "Scotland",
    "africa do sul": "South Africa",
    "espanha": "Spain",
    "suecia": "Sweden",
    "suica": "Switzerland",
    "tunisia": "Tunisia",
    "turquia": "Turkey",
    "estados unidos": "United States",
    "eua": "United States",
    "uruguai": "Uruguay",
    "uzbequistao": "Uzbekistan",
}


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def canonical_name(name: str) -> str:
    cleaned = name.strip()
    if cleaned in NAME_MAP:
        return NAME_MAP[cleaned]
    # Aceita nomes em português, ignorando maiúsculas e acentos (ex.: "Brasil", "méxico").
    pt = PT_NAMES.get(_strip_accents(cleaned).lower())
    if pt is not None:
        return pt
    return cleaned


def _outcome(home_score: int, away_score: int) -> int:
    if home_score > away_score:
        return HOME_WIN
    if home_score < away_score:
        return AWAY_WIN
    return DRAW


def load_results(cache_path: Path = CACHE_PATH, refresh: bool = False) -> pd.DataFrame:
    """Retorna os resultados limpos e ordenados cronologicamente, baixando se necessário."""
    if refresh or not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(RESULTS_URL, timeout=60)
        response.raise_for_status()
        cache_path.write_bytes(response.content)

    df = pd.read_csv(cache_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df = df[df["date"].dt.year >= MIN_SEASON].copy()

    df["home_team"] = df["home_team"].map(canonical_name)
    df["away_team"] = df["away_team"].map(canonical_name)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)
    df["weight"] = df["tournament"].map(TOURNAMENT_WEIGHTS).fillna(DEFAULT_WEIGHT)
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["outcome"] = [
        _outcome(h, a) for h, a in zip(df["home_score"], df["away_score"], strict=True)
    ]

    df = df.sort_values("date").reset_index(drop=True)
    df["match_id"] = df.index
    return df
