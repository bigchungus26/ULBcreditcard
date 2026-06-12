# txn-anomaly

Explainable transaction-anomaly detection. Fraud review queues fail in one
of two ways: hand-written rules catch everything and bury the analysts
(94k flags on a 500k-transaction sample), while opaque models flag without
explaining. This project layers the two — a normalizing ingest feeds
plain-English rules whose every flag carries a one-line rationale with the
actual numbers in it, an unsupervised IsolationForest scores every
transaction, and a combined policy (high-severity rules always flag, the
rest need the score) keeps the explanations while gating the volume. On
PaySim's held-out test split this holds **91.2% fraud recall** with a
**~30x smaller review queue** than rules alone, at precision **143x above
the 0.13% base rate**.

## Quickstart

```bash
pip install datasets pandas pyarrow scikit-learn pytest
python data/get_data.py     # fetch + validate PaySim (writes data/, never committed)
python -m src.eval          # 70/30 eval: rules vs IsolationForest vs combined
```

Also available: `pytest` (every rule has a crafted positive and a silent
control), `python -m src.runner` (rules-only scan, writes data/flags.csv),
and `python -m src.case_study` (qualitative run over a bank statement).

## Architecture

```
data/get_data.py      fetch PaySim -> data/paysim.parquet (+ 500k stratified dev sample)
        |
        v
src/ingest.py         normalize to one canonical schema (account, ts, amount,
        |             direction, counterparty, balance_after, ...); auto-detects
        |             PaySim parquet vs generic bank-statement CSV; PaySim rows
        |             are emitted from both the originator's and destination's
        |             view (shared txn_id) so each account window sees money
        |             in and out
        v
src/rules.py          pure functions over per-account windows -> Flag(rule,
        |             severity, plain-English rationale with the numbers):
        |             velocity, drain, structuring, dormancy_break,
        |             round_trip, cap_hit
        v
src/features.py       one label-free feature row per transaction; amount
        |             baselines are population-level by type on PaySim and
        |             switch to account-level automatically at >=20-txn history
        v
src/detector.py       IsolationForest (contamination='auto', random_state=42)
        |             + flag policy: severity-high rules always flag, the rest
        |             need the anomaly score to clear a threshold tuned on
        |             training labels for the recall target
        v
src/runner.py         rules-only scan -> data/flags.csv + per-rule stats
src/eval.py           70/30 stratified eval: rules vs forest vs combined
```

## Results (500k dev sample)

Rules alone (full dev sample, per-transaction): the drain rule carries
PaySim — 94,331 flags catching 618/645 fraud, and cap_hit recovers most of
the rest (251 flags, 32 fraud, 12.7% precision). Together: **98.6% recall at
0.7% precision** — great coverage, unreviewable volume.

Held-out 30% test split (thresholds tuned on the disjoint 70%):

| system                 | flags  | fraud caught | precision | recall |
|------------------------|--------|--------------|-----------|--------|
| rules alone            | 28,487 | 193/194      | 0.7%      | 99.5%  |
| isolation forest alone | 915    | 177/194      | 19.3%     | 91.2%  |
| combined (high + iso)  | 954    | 177/194      | 18.6%     | 91.2%  |

The combined policy cuts the review queue ~30x (28,487 -> 954 flags) while
holding recall above 90%. Each flagged transaction carries its rule
rationale(s) and anomaly score; rules explain, the forest prioritizes.

*Feature-engineering hygiene:* the exact-full-drain and destination-gap
patterns were first noticed in a data inspection that included test rows,
so they were re-verified on the train split alone — all 431 train-split
drain candidates with `amount == oldbalanceOrg` are fraud and zero
legitimate rows match (gap-ratio medians: 1.0 fraud vs 0.0 legit). All
model fitting, baseline fitting and threshold tuning touch only the train
split; labels are used solely for threshold selection (train) and
reporting (test).

## Dataset limitations (PaySim)

- **Fraud only occurs in TRANSFER and CASH_OUT** (0.13% of rows), simulated
  as account takeover: drain the victim to a mule, mule cashes out.
- **Four rules are structurally dormant on PaySim.** velocity, structuring,
  dormancy_break and round_trip cannot fire because the simulator never
  repeats an (origin, destination) pair, no account originates more than 2
  transactions, and no pair ever appears in both directions. They are kept
  (with crafted-window tests) because they target the bank-statement input
  format, where those behaviours exist.
- **Balance columns are noisy.** Many rows carry oldbalanceOrg == 0 despite a
  positive amount, and merchant accounts (nameDest starting with "M") have no
  balance data at all — ingest nulls them, rows are never dropped. The drain
  rule hard-requires a known, strictly positive prior balance so it never
  fires on bookkeeping noise.
- **Separability is simulator-grade.** Takeover fraud moves the entire
  balance to the cent (amount == oldbalanceOrg) and fraud TRANSFERs never
  credit the destination; the exact_full_drain / dest_gap_ratio features
  exploit this and will not transfer as-is to real data.
- **Transfers are capped at 10,000,000** — drains of larger balances are
  truncated to exactly the cap (so the drain rule can't see them; cap_hit
  exists for this). Legitimate large transfers are truncated too, which is
  why cap_hit is not a pure fraud signal.
- **Per-account baselines are impossible** (<= 2 originated transactions per
  account), so amount z-scores use population-by-type baselines; the code
  switches to account-level baselines automatically once an account has
  >= 20 transactions of history (e.g. bank statements).

## Data

`data/` is **never committed** (the full dataset exceeds GitHub's 100MB file
limit) and is re-fetched per environment by running `python data/get_data.py`.
The script downloads PaySim from the HuggingFace mirror
[`kohdified/synthetic-financial-data`](https://huggingface.co/datasets/kohdified/synthetic-financial-data),
validates it (6,362,620 rows, 8,213 frauds), and writes:

- `data/paysim.parquet` — the full dataset (reserved for final evaluation)
- `data/paysim_dev.parquet` — a 500k-row dev sample, stratified on `isFraud`

Only `data/get_data.py` is tracked in git; everything else under `data/`
(including derived artifacts like `flags.csv`) is gitignored.
