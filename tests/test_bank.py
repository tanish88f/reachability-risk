"""The bank run model and its discrimination test must behave as claimed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pandas", reason="the bank study needs the optional stack")
pytest.importorskip("scipy", reason="the bank study needs the optional stack")

from reachability_risk.bank.killtest import (
    DANGER_SIGN,
    discrimination_table,
    named_case_table,
    nested_within_quarter,
    roc_auc,
)
from reachability_risk.bank.model import CALM, RUN, BankPosition, BankRunEngine


def _position(**overrides) -> BankPosition:
    base = dict(
        immediate_ratio=0.05,
        afs_ratio=0.15,
        htm_ratio=0.02,
        fhlb_ratio=0.03,
        uninsured_share=0.25,
        deposits_ratio=0.85,
    )
    base.update(overrides)
    position = BankPosition.from_ratios(**base)
    assert position is not None
    return position


def test_capacities_are_disjoint_and_advances_encumber_the_cheap_route():
    """The same bond cannot be both pledged and sold."""

    plain = _position(afs_ratio=0.20, htm_ratio=0.10, fhlb_ratio=0.0)
    uninsured = 0.25 * 0.85
    assert plain.fast_capacity == pytest.approx(0.20 / uninsured)
    assert plain.slow_capacity == pytest.approx(0.10 / uninsured)

    encumbered = _position(afs_ratio=0.20, htm_ratio=0.10, fhlb_ratio=0.05)
    assert encumbered.fast_capacity == pytest.approx(0.15 / uninsured)
    assert encumbered.slow_capacity == pytest.approx(0.10 / uninsured)

    # Advances beyond the available-for-sale book eat into held-to-maturity.
    deep = _position(afs_ratio=0.05, htm_ratio=0.30, fhlb_ratio=0.12)
    assert deep.fast_capacity == pytest.approx(0.0)
    assert deep.slow_capacity == pytest.approx(0.23 / uninsured)


def test_a_bank_with_no_uninsured_deposits_is_excluded_not_scored_safe():
    assert (
        BankPosition.from_ratios(
            immediate_ratio=0.05,
            afs_ratio=0.2,
            htm_ratio=0.0,
            fhlb_ratio=0.0,
            uninsured_share=0.0,
            deposits_ratio=0.85,
        )
        is None
    )


def test_engine_preserves_the_ordering_invariants():
    engine = BankRunEngine()
    scores = engine.score(_position())
    assert scores["nominal"] <= scores["passive"] + 1e-12
    assert scores["nominal"] <= scores["robust"] + 1e-12
    assert all(0.0 <= value <= 1.0 for value in scores.values())


def test_more_of_every_resource_is_weakly_safer():
    engine = BankRunEngine()
    thin = engine.score(_position(immediate_ratio=0.02))["robust"]
    thick = engine.score(_position(immediate_ratio=0.20))["robust"]
    assert thick <= thin + 1e-12

    little = engine.score(_position(afs_ratio=0.05))["robust"]
    lots = engine.score(_position(afs_ratio=0.45))["robust"]
    assert lots <= little + 1e-12


def test_a_run_regime_is_never_safer_than_calm():
    engine = BankRunEngine()
    position = _position()
    assert (
        engine.score(position, regime=CALM)["robust"]
        <= engine.score(position, regime=RUN)["robust"] + 1e-12
    )


def test_the_route_split_changes_controlled_risk_but_not_passive_risk():
    """The counterexample: identical securities, different classification."""

    engine = BankRunEngine()
    shared = dict(
        immediate_ratio=0.0632,
        fhlb_ratio=0.0718,
        uninsured_share=0.9430,
        deposits_ratio=0.8390,
    )
    held = engine.score(_position(afs_ratio=0.1243, htm_ratio=0.4369, **shared))
    sellable = engine.score(_position(afs_ratio=0.5612, htm_ratio=0.0, **shared))
    # The passive policy draws on no route, so classification cannot reach it.
    assert held["passive"] == pytest.approx(sellable["passive"], abs=1e-12)
    # Under control the classification is decisive.
    assert held["robust"] > sellable["robust"] + 0.5


def test_solving_is_cached_so_scoring_is_a_lookup():
    engine = BankRunEngine()
    first = engine.value_tables()
    assert engine.value_tables() is first


def test_roc_auc_matches_hand_computed_cases():
    assert roc_auc(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 1.0])) == 1.0
    assert roc_auc(np.array([3.0, 2.0, 1.0]), np.array([0.0, 0.0, 1.0])) == 0.0
    # Ties take half credit.
    assert roc_auc(np.array([1.0, 1.0]), np.array([0.0, 1.0])) == pytest.approx(0.5)
    assert np.isnan(roc_auc(np.array([1.0, 2.0]), np.array([0.0, 0.0])))


def test_danger_signs_are_declared_for_every_scored_metric():
    for name in (
        "bank_robust_ruin",
        "equity_ratio",
        "leverage_ratio",
        "uninsured_share",
    ):
        assert name in DANGER_SIGN
    assert DANGER_SIGN["equity_ratio"] == -1
    assert DANGER_SIGN["bank_robust_ruin"] == +1


def _synthetic_panel(n_quarters: int = 8, n_banks: int = 60) -> pd.DataFrame:
    generator = np.random.default_rng(31)
    rows = []
    for quarter in range(n_quarters):
        date = pd.Timestamp("2010-03-31") + pd.DateOffset(months=3 * quarter)
        for bank in range(n_banks):
            danger = generator.random()
            rows.append(
                {
                    "report_date": date,
                    "CERT": bank,
                    "bank_robust_ruin": danger,
                    "equity_ratio": 1.0 - danger + generator.normal(0.0, 0.05),
                    "uninsured_share": generator.random(),
                    "failed_within_horizon": float(generator.random() < danger**3),
                }
            )
    return pd.DataFrame(rows)


def test_discrimination_table_orients_by_the_declared_sign():
    panel = _synthetic_panel()
    table = discrimination_table(
        panel, metrics=["bank_robust_ruin", "equity_ratio", "uninsured_share"]
    )
    # Both the danger score and its negated mirror should exceed one half once
    # the declared sign is applied.
    assert table.loc["bank_robust_ruin", "pooled"] > 0.6
    assert table.loc["equity_ratio", "pooled"] > 0.55
    assert 0.4 < table.loc["uninsured_share", "pooled"] < 0.6


def test_nested_test_finds_nothing_when_the_candidate_is_noise():
    panel = _synthetic_panel()
    panel["noise"] = np.random.default_rng(5).normal(size=len(panel))
    result = nested_within_quarter(
        panel, baseline_features=["equity_ratio", "uninsured_share"], candidate="noise"
    )
    assert result.wald_p_value > 0.05
    assert result.incremental_r_squared < 0.01


def test_named_case_table_reports_percentiles():
    panel = _synthetic_panel()
    table = named_case_table(panel, {"BANK 7": 7}, metrics=["bank_robust_ruin"])
    assert list(table.index) == ["BANK 7"]
    assert 0.0 <= float(table.loc["BANK 7", "bank_robust_ruin"]) <= 1.0
