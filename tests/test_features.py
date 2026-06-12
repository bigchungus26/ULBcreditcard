"""Sanity checks for feature engineering and baseline scoping."""
import numpy as np
import pandas as pd
import pytest

from src import ingest
from src.detector import max_severity, pick_threshold
from src.features import FEATURE_COLUMNS, build_features, fit_baselines


def paysim_frame():
    return pd.DataFrame({
        "step": [1, 2, 30],
        "type": ["TRANSFER", "PAYMENT", "CASH_IN"],
        "amount": [500.0, 100.0, 200.0],
        "nameOrig": ["C1", "C2", "C1"],
        "oldbalanceOrg": [500.0, 0.0, 100.0],
        "newbalanceOrig": [0.0, 0.0, 300.0],
        "nameDest": ["C9", "M7", "C9"],
        "oldbalanceDest": [0.0, 0.0, 700.0],
        "newbalanceDest": [0.0, 0.0, 500.0],
        "isFraud": [1, 0, 0],
    })


class TestBuildFeatures:
    def test_one_finite_row_per_transaction(self):
        canonical = ingest.from_paysim(paysim_frame())
        X = build_features(canonical, fit_baselines(canonical))
        assert list(X.index) == [0, 1, 2]  # txn_id spine
        assert list(X.columns) == list(FEATURE_COLUMNS)
        assert np.isfinite(X.to_numpy()).all()

    def test_feature_semantics(self):
        canonical = ingest.from_paysim(paysim_frame())
        X = build_features(canonical, fit_baselines(canonical))
        # txn 0: 500 sent from a 500 balance -> exact full drain, zeroed, and
        # the destination was never credited (gap == amount, ratio == 1).
        assert X.loc[0, "drain_ratio"] == pytest.approx(1.0)
        assert X.loc[0, "balance_zeroed"] == 1.0
        assert X.loc[0, "exact_full_drain"] == 1.0
        assert X.loc[0, "dest_balance_gap"] == pytest.approx(np.log1p(500.0))
        assert X.loc[0, "dest_gap_ratio"] == pytest.approx(1.0)
        assert X.loc[0, "type_TRANSFER"] == 1.0
        # txn 1 overdraws nothing exactly (amount 100 from a zero balance).
        assert X.loc[1, "exact_full_drain"] == 0.0
        # txn 1: merchant destination -> balances unknown, gap neutral.
        assert X.loc[1, "dest_balance_known"] == 0.0
        assert X.loc[1, "dest_balance_gap"] == 0.0
        # txn 2: CASH_IN debits the destination agent: 700 - 200 == 500 (consistent),
        # and C1 already knows C9 from txn 0 -> not novel.
        assert X.loc[2, "dest_balance_gap"] == pytest.approx(0.0)
        assert X.loc[2, "counterparty_novel"] == 0.0
        assert X.loc[0, "counterparty_novel"] == 1.0
        # hour-of-day from the step (epoch is midnight): steps 1, 2, 30.
        assert list(X["hour_of_day"]) == [1.0, 2.0, 6.0]

    def test_baseline_scope_switches_to_account_with_history(self):
        # Account A: 25 identical statement debits -> enough history for an
        # account-level baseline. Account B: 2 txns -> population fallback.
        def statement(n, amount, account, offset):
            df = pd.DataFrame({
                "date": pd.date_range("2024-01-01", periods=n, freq="D"),
                "description": ["shop"] * n,
                "debit": [amount] * n,
                "credit": [np.nan] * n,
                "balance": np.arange(n, dtype=float)[::-1] * amount,
            })
            canon = ingest.from_bank_csv(df, account=account)
            canon["txn_id"] += offset  # keep txn_id unique across accounts
            return canon

        canonical = pd.concat(
            [statement(25, 100.0, "acct_a", 0), statement(2, 10_000.0, "acct_b", 100)],
            ignore_index=True,
        )
        auto = build_features(canonical, fit_baselines(canonical, scope="auto"))
        pop = build_features(canonical, fit_baselines(canonical, scope="population"))

        a_auto = auto[auto.index < 100]["amount_z"]
        a_pop = pop[pop.index < 100]["amount_z"]
        # Account-level baseline: A's identical amounts are exactly typical.
        assert np.allclose(a_auto, 0.0, atol=1e-6)
        # Population baseline blends in B's 10k txns, so A sits below it.
        assert (a_pop < 0.0).all()
        # B lacks history in both scopes -> identical (population) z-scores.
        assert auto[auto.index >= 100]["amount_z"].equals(
            pop[pop.index >= 100]["amount_z"]
        )


class TestDetectorHelpers:
    def test_max_severity(self):
        assert max_severity([]) is None
        assert max_severity(["medium", "high", "low"]) == "high"
        assert max_severity(["low", "medium"]) == "medium"

    def test_pick_threshold_smallest_flag_set_reaching_recall(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
        fraud = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 1], dtype=bool)  # 5 frauds
        none = np.zeros(10, dtype=bool)
        # 80% recall -> 4 of 5 frauds -> threshold lands on the 4th-highest
        # fraud score (0.3).
        assert pick_threshold(scores, none, fraud, 0.80) == pytest.approx(0.3)
        # Rules already catch two frauds -> only 2 more needed from scores.
        rules = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
        assert pick_threshold(scores, rules, fraud, 0.80) == pytest.approx(0.5)
        # Rules alone reach the target -> no ML flags needed.
        assert pick_threshold(scores, fraud, fraud, 0.90) == np.inf
