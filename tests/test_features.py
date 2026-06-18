import pandas as pd

from worldcup.features import (
    DEFAULT_WIN_RATE,
    FEATURE_COLUMNS,
    Elo,
    HeadToHead,
    build_features,
    match_row,
)


def test_elo_rewards_the_stronger_team(sample_results):
    elo = Elo()
    elo.fit(sample_results)
    assert elo.ratings["Brazil"] > 1500 > elo.ratings["Chile"]


def test_elo_as_of_before_history_is_base(sample_results):
    elo = Elo()
    elo.fit(sample_results)
    assert elo.rating_as_of("Brazil", pd.Timestamp("2009-01-01")) == 1500.0


def test_head_to_head_is_orientation_consistent(sample_results):
    h2h = HeadToHead()
    h2h.fit(sample_results)
    brazil, chile = h2h.lookup("Brazil", "Chile"), h2h.lookup("Chile", "Brazil")
    assert brazil["h2h_n"] == chile["h2h_n"]
    assert brazil["h2h_home_gd"] == -chile["h2h_home_gd"]
    assert brazil["h2h_home_win_rate"] > chile["h2h_home_win_rate"]


def test_build_features_produces_all_columns(sample_results):
    table, _ = build_features(sample_results)
    assert set(FEATURE_COLUMNS) <= set(table.columns)
    assert len(table) == len(sample_results)


def test_first_match_has_no_prior_form(sample_results):
    table, _ = build_features(sample_results)
    assert table.loc[0, "home_win5"] == DEFAULT_WIN_RATE
    assert table.loc[0, "h2h_n"] == 0


def test_match_row_has_feature_columns_in_order(sample_results):
    _, features = build_features(sample_results)
    row = match_row(features, "Brazil", "Chile", pd.Timestamp("2026-06-20"), True, 4.0)
    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1
