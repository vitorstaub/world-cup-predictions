"""Interface de linha de comando: `worldcup <mandante> <visitante>`."""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from worldcup.data import canonical_name, load_results
from worldcup.features import PROGRESS_BATCH, build_features
from worldcup.fixtures import Fixture, find_fixture
from worldcup.model import Prediction, Predictor, fit_model

BAR_WIDTH = 28
HOME_COLOR = "cyan"
DRAW_COLOR = "grey70"
AWAY_COLOR = "magenta"

# Distribui a barra de análise sobre um tempo de relógio fixo para que continue legível,
# mesmo que o cálculo em si termine em bem menos de um segundo.
ANALYSIS_SECONDS = 2.5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="worldcup",
        description="Prevê o resultado de uma partida da Copa do Mundo de 2026.",
    )
    parser.add_argument("home", help="Primeira seleção, ex.: Brasil")
    parser.add_argument("away", help="Segunda seleção, ex.: Argentina")
    parser.add_argument("--date", help="Sobrescreve a data da partida (YYYY-MM-DD).")
    parser.add_argument("--refresh", action="store_true", help="Baixa novamente os dados de resultados.")
    parser.add_argument("--chart", metavar="CAMINHO", help="Salva um gráfico de probabilidade em CAMINHO.")
    return parser.parse_args(argv)


def _train(console: Console, refresh: bool) -> tuple[Predictor, dict[str, float]]:
    with console.status("Buscando histórico de partidas", spinner="dots"):
        results = load_results(refresh=refresh)

    teams = set(results["home_team"]) | set(results["away_team"])
    start, end = results["date"].min(), results["date"].max()
    console.print(
        f"  [dim]histórico[/]   {len(results):>6,} partidas   "
        f"{len(teams):>3} seleções   {start:%Y}–{end:%Y}"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("partidas"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("  analisando", total=len(results))
        updates = max(1, len(results) // PROGRESS_BATCH)
        delay = ANALYSIS_SECONDS / updates

        def advance(count: int) -> None:
            progress.advance(task, count)
            time.sleep(delay)

        table, features = build_features(results, on_progress=advance)

    with console.status("Treinando modelo com gradient boosting", spinner="dots"):
        model, metrics = fit_model(table)

    console.print(
        f"  [dim]modelo[/]     acurácia {metrics['accuracy']:.1%}   "
        f"log loss {metrics['log_loss']:.3f}   "
        f"{metrics['n_train']:,} treino / {metrics['n_val']:,} val"
    )
    return Predictor(model, features), metrics


def _probability_bar(probability: float, color: str) -> Text:
    filled = round(probability * BAR_WIDTH)
    bar = Text("█" * filled, style=color)
    bar.append("░" * (BAR_WIDTH - filled), style="grey30")
    return bar


def _render(console: Console, prediction: Prediction, fixture: Fixture | None) -> None:
    rows = [
        (prediction.home, prediction.home_win, HOME_COLOR),
        ("Empate", prediction.draw, DRAW_COLOR),
        (prediction.away, prediction.away_win, AWAY_COLOR),
    ]
    pick = prediction.most_likely

    grid = Table.grid(padding=(0, 2))
    grid.add_column(justify="left", min_width=16)
    grid.add_column()
    grid.add_column(justify="right", min_width=6)
    for label, probability, color in rows:
        style = f"bold {color}" if label == pick else color
        grid.add_row(
            Text(label, style=style),
            _probability_bar(probability, color),
            Text(f"{probability:.1%}", style=style),
        )

    if fixture is not None:
        subtitle = f"{fixture.date:%Y-%m-%d}  ·  {fixture.group}  ·  {fixture.stadium}"
    else:
        subtitle = f"{prediction.date:%Y-%m-%d}"

    console.print()
    console.print(
        Panel(
            grid,
            title=Text(f"{prediction.home}  vs  {prediction.away}", style="bold"),
            subtitle=Text(subtitle, style="dim"),
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
    top = max(prediction.home_win, prediction.draw, prediction.away_win)
    line = Text()
    line.append("  palpite  ", style="dim")
    line.append(f"{pick}  {top:.1%}", style="bold")
    line.append(f"  (confiança {prediction.confidence})", style="dim")
    console.print(line)


def _save_chart(prediction: Prediction, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [prediction.home, "Empate", prediction.away]
    values = [prediction.home_win, prediction.draw, prediction.away_win]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=("#1f77b4", "#7f7f7f", "#d62728"))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilidade")
    ax.set_title(f"{prediction.home} vs {prediction.away} ({prediction.date:%Y-%m-%d})")
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.0%}", ha="center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    console = Console()

    home, away = canonical_name(args.home), canonical_name(args.away)
    fixture = find_fixture(home, away)

    if args.date:
        when = pd.Timestamp(args.date)
    elif fixture is not None:
        when = pd.Timestamp(fixture.date)
    else:
        when = pd.Timestamp(date.today())

    predictor, _ = _train(console, args.refresh)
    prediction = predictor.predict(home, away, when)
    _render(console, prediction, fixture)

    if args.chart:
        _save_chart(prediction, Path(args.chart))
        console.print(f"  [dim]gráfico[/]     {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
