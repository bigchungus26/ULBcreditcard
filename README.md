# txn-anomaly

Transaction anomaly detection on the PaySim synthetic mobile-money dataset.

## Data

`data/` is **never committed** — the full parquet is well over GitHub's 100 MB
file limit. It is re-fetched per environment via the checked-in script:

```bash
pip install datasets pandas pyarrow scikit-learn pytest
python data/get_data.py
```

The script downloads PaySim from the HuggingFace mirror
[`kohdified/synthetic-financial-data`](https://huggingface.co/datasets/kohdified/synthetic-financial-data),
verifies it (6,362,620 rows, 8,213 fraud), and writes:

| file | contents |
|---|---|
| `data/paysim.parquet` | full dataset |
| `data/paysim_dev.parquet` | 500k dev sample, stratified on `isFraud`, seed 42 |
