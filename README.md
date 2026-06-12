# txn-anomaly

Transaction anomaly detection on the PaySim synthetic mobile-money dataset.

## Setup

```bash
pip install datasets pandas pyarrow scikit-learn pytest
python data/get_data.py
```

## Data

`data/` is **never committed** (the full dataset exceeds GitHub's 100MB file
limit) and is re-fetched per environment by running `python data/get_data.py`.
The script downloads PaySim from the HuggingFace mirror
[`kohdified/synthetic-financial-data`](https://huggingface.co/datasets/kohdified/synthetic-financial-data),
validates it (6,362,620 rows, 8,213 frauds), and writes:

- `data/paysim.parquet` — the full dataset
- `data/paysim_dev.parquet` — a 500k-row dev sample, stratified on `isFraud`

Only `data/get_data.py` is tracked in git; everything else under `data/` is
gitignored.
