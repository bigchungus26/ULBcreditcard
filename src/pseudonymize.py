"""Create a committable, pseudonymized copy of a real bank statement.

* Counterparty identities (phone numbers, names, merchant strings) become
  stable LETTER-ONLY tokens derived from SHA1 — letters only, so no digit
  sequence (e.g. a 961... phone prefix) can survive or reappear by accident.
  The same counterparty always maps to the same token, preserving the
  relationship structure the rules need (velocity, round_trip, dormancy).
* Amounts are jittered +/-5% (seeded rng) and the balance column is
  recomputed as a consistent running ledger from a jittered opening balance.
* Dates and the (date, description, debit, credit, balance) structure are
  preserved; rows are written in chronological order.

The script refuses to finish if any digit survives in the description
column or any original phone number appears anywhere in the output.

Usage:
    python -m src.pseudonymize data/whish_statement.csv data/whish_sample_pseudo.csv
"""
from __future__ import annotations

import hashlib
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import _CHANNEL_PREFIXES, parse_counterparty  # noqa: E402

SEED = 42
JITTER = 0.05
TOKEN_LENGTH = 8


def _token(identity: str) -> str:
    """Stable letter-only pseudonym (SHA1 used for stability, not security)."""
    digest = hashlib.sha1(identity.encode("utf-8")).digest()
    n = int.from_bytes(digest[:10], "big")
    letters = []
    for _ in range(TOKEN_LENGTH):
        n, r = divmod(n, 26)
        letters.append(string.ascii_uppercase[r])
    return "".join(letters)


def pseudonymize_description(description: str) -> str:
    """Replace the identifying part of a description, keep the channel."""
    counterparty = parse_counterparty(description)
    token = f"CP-{_token(counterparty)}"
    if counterparty.isdigit():  # wallet-to-wallet row (phone number)
        return f"W2W {token}"
    upper = " ".join(str(description).split()).upper()
    for channel in _CHANNEL_PREFIXES:
        if upper.startswith(channel):
            return f"{channel} {token}"
    return token


def pseudonymize(real_path: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(real_path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    df = df.sort_values(cols["date"], kind="stable").reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    debit = pd.to_numeric(df[cols["debit"]], errors="coerce").fillna(0.0).to_numpy()
    credit = pd.to_numeric(df[cols["credit"]], errors="coerce").fillna(0.0).to_numpy()
    balance = pd.to_numeric(df[cols["balance"]], errors="coerce").to_numpy()

    debit_j = np.round(debit * rng.uniform(1 - JITTER, 1 + JITTER, len(df)), 2)
    credit_j = np.round(credit * rng.uniform(1 - JITTER, 1 + JITTER, len(df)), 2)
    opening = (balance[0] + debit[0] - credit[0]) * rng.uniform(1 - JITTER, 1 + JITTER)
    balance_j = np.round(opening + np.cumsum(credit_j - debit_j), 2)

    out = pd.DataFrame({
        "date": df[cols["date"]],
        "description": df[cols["description"]].astype(str).map(pseudonymize_description),
        "debit": np.where(debit > 0, debit_j, np.nan),
        "credit": np.where(credit > 0, credit_j, np.nan),
        "balance": balance_j,
    })
    out.to_csv(out_path, index=False)

    # hard verification: nothing identifying may survive. Digit *sequences*
    # (2+) are banned from descriptions — the channel keyword "W2W" carries a
    # lone benign digit.
    text = out_path.read_text()
    assert not out["description"].str.contains(r"\d{2,}", regex=True).any(), \
        "digit sequences survived in the description column"
    phones = {p for p in df[cols["description"]].astype(str).map(parse_counterparty)
              if p.isdigit()}
    leaked = sorted(p for p in phones if p in text)
    assert not leaked, f"original phone numbers leaked: {leaked}"
    print(f"Wrote {out_path}: {len(out)} rows, "
          f"{out['description'].nunique()} pseudonymous counterparties, "
          f"{len(phones)} phone numbers verified absent")
    return out


def main(argv=None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    real = Path(args[0]) if args else Path("data/whish_statement.csv")
    out = Path(args[1]) if len(args) > 1 else Path("data/whish_sample_pseudo.csv")
    pseudonymize(real, out)


if __name__ == "__main__":
    main()
