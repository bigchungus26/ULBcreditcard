"""70/30 stratified evaluation: rules vs IsolationForest vs combined.

Usage:
    python -m src.eval [--input data/paysim_dev.parquet] [--target-recall 0.9]

Protocol (no label leakage):
* rule flags are computed unsupervised over the full sample (they are pure
  functions of account windows and never see labels);
* feature baselines and the IsolationForest are fit on the 70% train split
  only, unsupervised;
* fraud labels are used exactly twice — to tune flag thresholds on the train
  split and to report metrics on the held-out 30% test split.

Reports a precision/recall/flag-count table for (a) rules alone, (b) the
IsolationForest alone, (c) the combined policy (severity-high rules always
flag, the rest need the anomaly score to clear the tuned threshold), plus a
short error analysis of what only the ML catches and what only rules catch.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):  # support `python src/eval.py` too
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import features, ingest  # noqa: E402
from src.detector import SEVERITY_RANK, CombinedDetector, pick_threshold  # noqa: E402
from src.rules import ALL_RULES, iter_windows  # noqa: E402

TEST_FRACTION = 0.30
SEED = 42


def collect_rule_flags(canonical: pd.DataFrame) -> pd.DataFrame:
    """Run every rule over every account window; one row per flag."""
    flags = []
    for _, window in iter_windows(canonical):
        for rule in ALL_RULES:
            flag = rule(window)
            if flag is not None:
                flags.append(flag)
    return pd.DataFrame(
        [(f.txn_id, f.rule_name, f.severity, f.rationale) for f in flags],
        columns=["txn_id", "rule", "severity", "rationale"],
    )


def metrics(flagged: np.ndarray, fraud: np.ndarray) -> tuple[int, int, float, float]:
    n_flags = int(flagged.sum())
    hits = int((flagged & fraud).sum())
    precision = hits / n_flags if n_flags else 0.0
    recall = hits / int(fraud.sum()) if fraud.sum() else 0.0
    return n_flags, hits, precision, recall


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="rules vs ML vs combined eval")
    parser.add_argument("--input", type=Path, default=Path("data/paysim_dev.parquet"))
    parser.add_argument("--target-recall", type=float, default=0.90)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    raw = pd.read_parquet(args.input)
    fraud_all = raw["isFraud"].to_numpy() == 1
    canonical = ingest.from_paysim(raw)
    print(f"Loaded {len(raw):,} txns ({int(fraud_all.sum()):,} fraud) "
          f"({time.perf_counter() - t0:.0f}s)")

    # ------------------------------------------------------------------ rules
    flags_df = collect_rule_flags(canonical)
    rule_txns = flags_df.groupby("txn_id")["severity"].agg(
        lambda s: max(s, key=SEVERITY_RANK.get)
    )
    any_rule = np.zeros(len(raw), dtype=bool)
    any_rule[rule_txns.index.to_numpy()] = True
    high_rule = np.zeros(len(raw), dtype=bool)
    high_rule[rule_txns.index[rule_txns == "high"].to_numpy()] = True
    print(f"Rules: {len(flags_df):,} flags on {int(any_rule.sum()):,} txns "
          f"({int(high_rule.sum()):,} severity-high) "
          f"({time.perf_counter() - t0:.0f}s)")

    # ------------------------------------------------------------------ split
    ids = np.arange(len(raw))
    train_ids, test_ids = train_test_split(
        ids, test_size=TEST_FRACTION, stratify=fraud_all, random_state=SEED
    )

    # --------------------------------------------------------------- features
    train_mask_canonical = canonical["txn_id"].isin(train_ids)
    baselines = features.fit_baselines(canonical[train_mask_canonical])
    X = features.build_features(canonical, baselines)
    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    print(f"Features: {X.shape[1]} columns ({time.perf_counter() - t0:.0f}s)")

    # --------------------------------------------------------------- detector
    detector = CombinedDetector(random_state=SEED).fit(X_train)
    score_train = detector.anomaly_score(X_train)
    score_test = detector.anomaly_score(X_test)

    y_train, y_test = fraud_all[train_ids], fraud_all[test_ids]
    none_train = np.zeros(len(train_ids), dtype=bool)
    iso_threshold = pick_threshold(score_train, none_train, y_train, args.target_recall)
    combined_threshold = detector.tune_threshold(
        score_train, high_rule[train_ids], y_train, args.target_recall
    )
    print(f"Thresholds tuned on train for recall >= {args.target_recall:.0%}: "
          f"iso-alone {iso_threshold:.4f}, combined {combined_threshold:.4f} "
          f"({time.perf_counter() - t0:.0f}s)")

    # ----------------------------------------------------- report on test 30%
    systems = {
        "rules alone": any_rule[test_ids],
        "isolation forest alone": score_test >= iso_threshold,
        "combined (high + iso)": detector.flag(score_test, high_rule[test_ids]),
    }
    print(f"\nHeld-out test split: {len(test_ids):,} txns, {int(y_test.sum()):,} fraud")
    print(f"{'system':<26}{'flags':>9}{'fraud':>7}{'precision':>11}{'recall':>9}")
    print("-" * 62)
    for name, flagged in systems.items():
        n_flags, hits, precision, recall = metrics(flagged, y_test)
        print(f"{name:<26}{n_flags:>9,}{hits:>7,}{precision:>11.1%}{recall:>9.1%}")

    # ----------------------------------------------------------- error analysis
    combined = systems["combined (high + iso)"]
    rules_test = systems["rules alone"]
    test_rows = raw.iloc[test_ids]

    def describe(mask: np.ndarray, label: str) -> None:
        rows = test_rows[mask & y_test]
        print(f"\n{label}: {len(rows)} fraud txns")
        if len(rows):
            by_type = rows["type"].value_counts().to_dict()
            zero_balance = int((rows["oldbalanceOrg"] == 0).sum())
            capped = int((rows["amount"] == 10_000_000).sum())
            print(f"  types: {by_type} | median amount: {rows['amount'].median():,.0f}"
                  f" | oldbalanceOrg==0: {zero_balance} | at 10M cap: {capped}")

    describe(combined & ~rules_test, "Caught by ML only (no rule fired)")
    describe(rules_test & ~combined, "Seen by rules only (combined missed)")
    describe(~combined & ~rules_test, "Missed by both")

    fraud_scores = score_test[y_test]
    legit_scores = score_test[~y_test]
    print(f"\nAnomaly score medians on test — fraud: {np.median(fraud_scores):.4f}, "
          f"legit: {np.median(legit_scores):.4f}")


if __name__ == "__main__":
    main()
