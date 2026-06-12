"""Qualitative pipeline run over a single-account bank statement.

Real statements carry no fraud labels, so this chapter is qualitative:
(a) how often each rule fires over the statement's account window, and
(b) the top-N transactions by IsolationForest anomaly score with any rule
rationales attached. With months of single-account history, the amount
baselines switch to account scope automatically (>= 20 txns).

Usage:
    python -m src.case_study [data/whish_sample_pseudo.csv] [--top 10]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ingest  # noqa: E402
from src.detector import CombinedDetector  # noqa: E402
from src.features import build_features, fit_baselines  # noqa: E402
from src.rules import ITER_RULES, iter_windows  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="single-statement case study")
    parser.add_argument("path", nargs="?", type=Path,
                        default=Path("data/whish_sample_pseudo.csv"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.path)
    raw_desc = raw[[c for c in raw.columns if str(c).strip().lower() == "description"][0]]
    canonical = ingest.load_transactions(args.path)
    print(f"{args.path}: {len(canonical)} transactions, "
          f"{canonical['counterparty'].nunique()} distinct counterparties, "
          f"{canonical['ts'].min().date()} -> {canonical['ts'].max().date()}")

    # ---------------------------------------------------------------- rules
    flags = []
    for _, window in iter_windows(canonical):
        for rule_iter in ITER_RULES:
            flags.extend(rule_iter(window))
    counts = Counter(f.rule_name for f in flags)
    print("\nFlags per rule (all occurrences):")
    for rule_iter in ITER_RULES:
        name = rule_iter.__name__.removeprefix("iter_")
        print(f"  {name:<16}{counts.get(name, 0):>4}")

    by_txn = defaultdict(list)
    for f in flags:
        by_txn[f.txn_id].append(f)

    # ------------------------------------------------------------- detector
    baselines = fit_baselines(canonical)
    eligible = (baselines.account_stats["count"] >= baselines.min_account_history).sum()
    print(f"\nBaseline scope: account-level active for {eligible} account(s) "
          f"(history >= {baselines.min_account_history} txns)")
    X = build_features(canonical, baselines)
    detector = CombinedDetector(max_samples=min(131_072, len(X))).fit(X)
    scores = pd.Series(detector.anomaly_score(X), index=X.index).sort_values(ascending=False)

    # ------------------------------------------------------------ top flags
    print(f"\nTop {args.top} transactions by anomaly score:")
    for rank, (txn_id, score) in enumerate(scores.head(args.top).items(), start=1):
        row = canonical.loc[canonical["txn_id"] == txn_id].iloc[0]
        sign = "-" if row["direction"] == "debit" else "+"
        print(f"\n{rank:>2}. score {score:.3f} | {row['ts'].date()} | "
              f"{sign}{row['amount']:,.2f} | balance after {row['balance_after']:,.2f}")
        print(f"    {raw_desc.iloc[txn_id]}")
        for f in sorted(by_txn.get(txn_id, []), key=lambda f: f.rule_name):
            print(f"    [{f.rule_name}/{f.severity}] {f.rationale}")
        if not by_txn.get(txn_id):
            print("    (no rule fired - anomaly score only)")

    flagged_in_top = sum(1 for t in scores.head(args.top).index if by_txn.get(t))
    print(f"\n{flagged_in_top}/{args.top} of the top-{args.top} also carry rule flags; "
          f"{len(by_txn)} transactions carry >=1 rule flag overall.")


if __name__ == "__main__":
    main()
