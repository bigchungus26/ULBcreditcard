"""Fetch the PaySim dataset and build the local parquet files.

Nothing under data/ except this script is ever committed (GitHub's 100 MB
file limit); every environment re-fetches with:

    pip install datasets pandas pyarrow scikit-learn pytest
    python data/get_data.py

Outputs:
    data/paysim.parquet      full dataset (6,362,620 rows, 8,213 fraud)
    data/paysim_dev.parquet  500k sample, stratified on isFraud, seed 42
"""
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

HF_DATASET = "kohdified/synthetic-financial-data"

DATA_DIR = Path(__file__).resolve().parent
FULL_PATH = DATA_DIR / "paysim.parquet"
DEV_PATH = DATA_DIR / "paysim_dev.parquet"

EXPECTED_ROWS = 6_362_620
EXPECTED_FRAUD = 8_213
DEV_ROWS = 500_000
SEED = 42


def main() -> None:
    print(f"downloading {HF_DATASET} ...")
    df = load_dataset(HF_DATASET, split="train").to_pandas()

    n_rows, n_fraud = len(df), int(df["isFraud"].sum())
    assert n_rows == EXPECTED_ROWS, f"expected {EXPECTED_ROWS:,} rows, got {n_rows:,}"
    assert n_fraud == EXPECTED_FRAUD, f"expected {EXPECTED_FRAUD:,} fraud rows, got {n_fraud:,}"

    df.to_parquet(FULL_PATH, index=False)
    print(f"wrote {FULL_PATH} ({n_rows:,} rows, {n_fraud:,} fraud)")

    dev, _ = train_test_split(
        df, train_size=DEV_ROWS, stratify=df["isFraud"], random_state=SEED
    )
    dev.reset_index(drop=True).to_parquet(DEV_PATH, index=False)
    print(f"wrote {DEV_PATH} ({len(dev):,} rows, {int(dev['isFraud'].sum()):,} fraud)")


if __name__ == "__main__":
    main()
