"""Fetch the PaySim dataset and build the local parquet artifacts.

Downloads the PaySim synthetic mobile-money transactions dataset from the
HuggingFace mirror, validates it against the known row/fraud counts, writes
the full table to data/paysim.parquet, and writes a 500k stratified
(on isFraud) dev sample to data/paysim_dev.parquet.

These files live only in the local environment (data/ is gitignored).

Usage:
    pip install datasets pandas pyarrow scikit-learn
    python data/get_data.py
"""

from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

HF_REPO = "kohdified/synthetic-financial-data"
DATA_DIR = Path(__file__).resolve().parent
FULL_PATH = DATA_DIR / "paysim.parquet"
DEV_PATH = DATA_DIR / "paysim_dev.parquet"

EXPECTED_ROWS = 6_362_620
EXPECTED_FRAUDS = 8_213
DEV_ROWS = 500_000
SEED = 42


def main() -> None:
    print(f"Downloading {HF_REPO} ...", flush=True)
    ds = load_dataset(HF_REPO, split="train")
    df = ds.to_pandas()

    n_frauds = int(df["isFraud"].sum())
    assert len(df) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS:,} rows, got {len(df):,}"
    assert n_frauds == EXPECTED_FRAUDS, f"expected {EXPECTED_FRAUDS:,} frauds, got {n_frauds:,}"
    print(f"Validated: {len(df):,} rows, {n_frauds:,} frauds", flush=True)

    df.to_parquet(FULL_PATH, index=False)
    print(f"Wrote {FULL_PATH}", flush=True)

    dev, _ = train_test_split(
        df, train_size=DEV_ROWS, stratify=df["isFraud"], random_state=SEED
    )
    dev = dev.reset_index(drop=True)
    dev.to_parquet(DEV_PATH, index=False)
    print(
        f"Wrote {DEV_PATH} ({len(dev):,} rows, {int(dev['isFraud'].sum()):,} frauds)",
        flush=True,
    )


if __name__ == "__main__":
    main()
