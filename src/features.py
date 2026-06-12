"""Per-transaction feature engineering for the anomaly detector.

Builds one numeric feature row per transaction (indexed by ``txn_id``) from
the canonical frame produced by ``src.ingest``. The originator's view is the
spine; the destination view (when present) contributes the balance-
consistency features. ``txn_id`` must be unique per transaction within the
frame. All features are label-free.

Baseline scope — amount z-scores need a notion of "normal for whom".
PaySim accounts originate at most 2 transactions, so per-account baselines
are useless there: the population baseline is a z-score of log-amount within
transaction type. With ``scope='auto'`` (default), accounts whose fitted
history has at least ``min_account_history`` transactions (e.g. a bank
statement) automatically switch to account-level baselines instead;
``scope='population'`` forces the population path.

Features:
    log_amount          log1p(amount)
    amount_z            z-score of log_amount vs the chosen baseline scope
    drain_ratio         amount / max(balance_before, 1), clipped to [0, 3] so
                        the "exactly emptied" region (~1.0) keeps resolution;
                        unknown balances contribute 0
    balance_zeroed      1.0 when the originator's balance went >0 -> 0
    exact_full_drain    1.0 when the amount equals the prior balance to the
                        cent (and both are positive). PaySim's takeover fraud
                        moves the entire balance exactly; legitimate
                        full-drains overdraw or round instead, so this corner
                        of feature space is where fraud isolates
    dest_balance_gap    log1p(|expected dest balance - actual|); the expected
                        destination balance is old +/- amount (CASH_IN debits
                        the destination agent). 0 where not computable
                        (merchants have NaN balances; bank statements carry
                        no destination view)
    dest_gap_ratio      that gap relative to the amount, clipped to [0, 2]:
                        ~1.0 means the destination was never credited at all
                        (the PaySim fraud-TRANSFER signature), ~0 means the
                        ledger is consistent
    dest_balance_known  1.0 when both destination balances were present
    hour_of_day         ts.hour (PaySim: step % 24, epoch is midnight)
    counterparty_novel  1.0 when this is the first time the account interacts
                        with the counterparty, either direction, in the frame
    type_*              fixed-vocabulary one-hot of the PaySim type (all zero
                        for bank statements)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TYPE_VOCABULARY = ("TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT")
UNKNOWN_TYPE = "UNKNOWN"
MIN_STD = 1e-6
DRAIN_RATIO_CLIP = 3.0
DEST_GAP_RATIO_CLIP = 2.0

FEATURE_COLUMNS = (
    "log_amount",
    "amount_z",
    "drain_ratio",
    "balance_zeroed",
    "exact_full_drain",
    "dest_balance_gap",
    "dest_gap_ratio",
    "dest_balance_known",
    "hour_of_day",
    "counterparty_novel",
) + tuple(f"type_{t}" for t in TYPE_VOCABULARY)


@dataclass
class Baselines:
    """Log-amount location/scale statistics, fit once and reused across
    splits so train/test feature spaces are identical."""

    global_mean: float
    global_std: float
    type_stats: pd.DataFrame      # index: txn_type -> mean, std
    account_stats: pd.DataFrame   # index: account  -> mean, std, count
    min_account_history: int = 20
    scope: str = "auto"           # 'auto' | 'population'


def fit_baselines(
    canonical: pd.DataFrame, *, scope: str = "auto", min_account_history: int = 20
) -> Baselines:
    """Fit amount baselines on the originator rows of a canonical frame."""
    if scope not in ("auto", "population"):
        raise ValueError(f"scope must be 'auto' or 'population', got {scope!r}")
    origin = canonical[canonical["is_origin"]]
    log_amount = np.log1p(origin["amount"].astype(float))
    type_key = origin["txn_type"].fillna(UNKNOWN_TYPE)

    type_stats = log_amount.groupby(type_key).agg(["mean", "std"])
    type_stats["std"] = type_stats["std"].fillna(0.0).clip(lower=MIN_STD)
    account_stats = log_amount.groupby(origin["account"]).agg(["mean", "std", "count"])
    account_stats["std"] = account_stats["std"].fillna(0.0).clip(lower=MIN_STD)

    global_std = float(log_amount.std()) if len(log_amount) > 1 else 0.0
    return Baselines(
        global_mean=float(log_amount.mean()) if len(log_amount) else 0.0,
        global_std=max(global_std if np.isfinite(global_std) else 0.0, MIN_STD),
        type_stats=type_stats,
        account_stats=account_stats,
        min_account_history=min_account_history,
        scope=scope,
    )


def build_features(canonical: pd.DataFrame, baselines: Baselines) -> pd.DataFrame:
    """One finite float row per transaction, indexed by txn_id.

    counterparty_novel is causal (first-occurrence over the time-sorted
    frame) and therefore safe to compute over the full stream regardless of
    any train/test split.
    """
    ordered = canonical.sort_values(["ts", "txn_id"], kind="stable")
    novel = ~ordered.duplicated(subset=["account", "counterparty"])
    ordered = ordered.assign(counterparty_novel=novel)

    origin = ordered[ordered["is_origin"]].set_index("txn_id")
    dest = ordered[~ordered["is_origin"]].set_index("txn_id")

    amount = origin["amount"].astype(float)
    log_amount = np.log1p(amount)
    type_key = origin["txn_type"].fillna(UNKNOWN_TYPE)

    type_mean = type_key.map(baselines.type_stats["mean"]).fillna(baselines.global_mean)
    type_std = type_key.map(baselines.type_stats["std"]).fillna(baselines.global_std)
    mean, std = type_mean, type_std
    if baselines.scope == "auto":
        stats = baselines.account_stats
        eligible = stats[stats["count"] >= baselines.min_account_history]
        mean = origin["account"].map(eligible["mean"]).fillna(type_mean)
        std = origin["account"].map(eligible["std"]).fillna(type_std)
    amount_z = (log_amount - mean) / std

    balance_before = origin["balance_before"].astype(float)
    balance_after = origin["balance_after"].astype(float)
    drain_ratio = (amount / np.maximum(balance_before, 1.0)).clip(0.0, DRAIN_RATIO_CLIP)
    balance_zeroed = ((balance_after == 0) & (balance_before > 0)).astype(float)
    exact_full_drain = (
        (amount > 0) & (balance_before > 0) & (amount == balance_before)
    ).astype(float)

    if len(dest):
        dest_before = dest["balance_before"].reindex(origin.index).astype(float)
        dest_after = dest["balance_after"].reindex(origin.index).astype(float)
    else:
        dest_before = pd.Series(np.nan, index=origin.index, dtype=float)
        dest_after = pd.Series(np.nan, index=origin.index, dtype=float)
    sign = np.where(type_key == "CASH_IN", -1.0, 1.0)
    gap = ((dest_before + sign * amount) - dest_after).abs().fillna(0.0)
    dest_balance_known = (dest_before.notna() & dest_after.notna()).astype(float)
    dest_balance_gap = np.log1p(gap)
    dest_gap_ratio = (gap / np.maximum(amount, 1.0)).clip(0.0, DEST_GAP_RATIO_CLIP)

    features = pd.DataFrame(
        {
            "log_amount": log_amount,
            "amount_z": amount_z,
            "drain_ratio": drain_ratio.fillna(0.0),
            "balance_zeroed": balance_zeroed,
            "exact_full_drain": exact_full_drain,
            "dest_balance_gap": dest_balance_gap,
            "dest_gap_ratio": dest_gap_ratio,
            "dest_balance_known": dest_balance_known,
            "hour_of_day": origin["ts"].dt.hour.astype(float),
            "counterparty_novel": origin["counterparty_novel"].astype(float),
        },
        index=origin.index,
    )
    for type_name in TYPE_VOCABULARY:
        features[f"type_{type_name}"] = (type_key == type_name).astype(float)
    features = features[list(FEATURE_COLUMNS)]
    return features.replace([np.inf, -np.inf], 0.0).fillna(0.0)
