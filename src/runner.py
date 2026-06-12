"""Run every rule over the PaySim dev sample and summarize against isFraud.

Usage:
    python -m src.runner [--input data/paysim_dev.parquet] [--out data/flags.csv]

Writes one CSV row per flag (txn_id, rule, severity, rationale) and prints
per-rule flag counts, per-rule precision against isFraud, and overall fraud
recall (share of labeled fraud transactions caught by at least one rule).
The output lands in data/ so derived artifacts stay out of git.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):  # support `python src/runner.py` too
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ingest  # noqa: E402
from src.rules import ALL_RULES, iter_windows  # noqa: E402


def run(input_path: Path, out_path: Path) -> pd.DataFrame:
    t0 = time.perf_counter()
    raw = pd.read_parquet(input_path)
    canonical = ingest.from_paysim(raw)
    print(
        f"Loaded {len(raw):,} transactions -> {len(canonical):,} canonical "
        f"account-view rows ({time.perf_counter() - t0:.1f}s)"
    )

    flags = []
    n_windows = 0
    for _, window in iter_windows(canonical):
        n_windows += 1
        for rule in ALL_RULES:
            flag = rule(window)
            if flag is not None:
                flags.append(flag)
    print(
        f"Evaluated {len(ALL_RULES)} rules over {n_windows:,} account windows "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    flags_df = pd.DataFrame(
        [(f.txn_id, f.rule_name, f.severity, f.rationale) for f in flags],
        columns=["txn_id", "rule", "severity", "rationale"],
    ).sort_values(["txn_id", "rule"], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flags_df.to_csv(out_path, index=False)
    print(f"Wrote {len(flags_df):,} flags to {out_path}")

    if "isFraud" in raw.columns:
        _print_summary(flags_df, raw)
    return flags_df


def _print_summary(flags_df: pd.DataFrame, raw: pd.DataFrame) -> None:
    # Ingest emits two canonical views per PaySim transaction (originator +
    # destination) sharing one txn_id, so every metric here is computed on
    # deduplicated txn_ids: a transaction counts as flagged if either view
    # triggered the rule. "flags" is the raw row-level count; "txns",
    # "fraud hits", precision and recall are all per-transaction.
    fraud_ids = set(map(int, (raw["isFraud"].to_numpy() == 1).nonzero()[0]))
    n_fraud = len(fraud_ids)

    print()
    print("Eval is per-transaction: txn_ids are deduplicated before scoring.")
    print(f"{'rule':<16}{'flags':>8}{'txns':>8}{'fraud hits':>12}{'precision':>12}")
    print("-" * 56)
    union: set[int] = set()
    for rule in ALL_RULES:
        name = rule.__name__
        rule_rows = flags_df.loc[flags_df["rule"] == name, "txn_id"]
        ids = set(rule_rows.astype(int))
        union |= ids
        hits = len(ids & fraud_ids)
        precision = f"{hits / len(ids):.1%}" if ids else "n/a"
        print(f"{name:<16}{len(rule_rows):>8,}{len(ids):>8,}{hits:>12,}{precision:>12}")
    print("-" * 56)
    overall_hits = len(union & fraud_ids)
    overall_precision = f"{overall_hits / len(union):.1%}" if union else "n/a"
    print(
        f"{'any rule':<16}{len(flags_df):>8,}{len(union):>8,}"
        f"{overall_hits:>12,}{overall_precision:>12}"
    )
    print()
    print(f"Fraud transactions in sample: {n_fraud:,}")
    if n_fraud:
        print(
            f"Fraud transactions flagged by >=1 rule: {overall_hits:,} "
            f"(recall: {overall_hits / n_fraud:.1%})"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Apply anomaly rules to a PaySim parquet sample."
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data/paysim_dev.parquet"),
        help="PaySim parquet to scan (default: the 500k dev sample)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/flags.csv"),
        help="where to write the flags CSV (default: data/flags.csv)",
    )
    args = parser.parse_args(argv)
    run(args.input, args.out)


if __name__ == "__main__":
    main()
