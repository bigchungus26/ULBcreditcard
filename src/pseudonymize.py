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

from src.ingest import parse_counterparty  # noqa: E402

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


#: channel keywords worth preserving in the pseudonymized description so the
#: demo file still reads like a statement (checked in order, longest first).
_PSEUDO_CHANNELS = (
    "PAY BY CARD", "SCAN TO PAY", "CURRENCY EXCHANGE", "CASH OUT", "E-SIM",
    "W2W", "ALFA", "TOPUP", "PSN", "WHISH",
)


def pseudonymize_description(description: str) -> str:
    """Replace the identifying part of a description, keep the channel."""
    counterparty = parse_counterparty(description)
    token = f"CP-{_token(counterparty)}"
    upper = " ".join(str(description).split()).upper()
    for channel in _PSEUDO_CHANNELS:
        if upper.startswith(channel):
            return f"{channel} {token}"
    if counterparty.isdigit():  # bare person-to-person row (phone number)
        return f"W2W {token}"
    return f"TXN {token}"


def pseudonymize(real_path: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(real_path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    df = df.sort_values(cols["date"], kind="stable").reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    debit = pd.to_numeric(df[cols["debit"]], errors="coerce").fillna(0.0).to_numpy()
    credit = pd.to_numeric(df[cols["credit"]], errors="coerce").fillna(0.0).to_numpy()
    balance = pd.to_numeric(df[cols["balance"]], errors="coerce").to_numpy()
    pre_balance = balance + debit - credit  # original pre-txn balance per row

    # Walk the ledger forward with per-row jitter. Independent jitter drifts
    # the running balance away from the original path, so a debit that would
    # overdraw the jittered wallet instead spends the same *fraction* of the
    # balance the original row did — preserving near-zero drains and keeping
    # the ledger non-negative and internally consistent.
    factors = rng.uniform(1 - JITTER, 1 + JITTER, len(df))
    bal = max(round(float(pre_balance[0]) * rng.uniform(1 - JITTER, 1 + JITTER), 2), 0.01)
    debit_j = np.full(len(df), np.nan)
    credit_j = np.full(len(df), np.nan)
    balance_j = np.zeros(len(df))
    for i in range(len(df)):
        if debit[i] > 0:
            amount = round(debit[i] * factors[i], 2)
            if amount > bal:
                fraction = debit[i] / pre_balance[i] if pre_balance[i] > 0 else 1.0
                amount = round(bal * min(fraction, 1.0), 2)
            bal = round(bal - amount, 2)
            debit_j[i] = amount
        else:
            amount = round(credit[i] * factors[i], 2)
            bal = round(bal + amount, 2)
            credit_j[i] = amount
        balance_j[i] = bal
    assert (balance_j >= 0).all(), "pseudonymized ledger went negative"

    out = pd.DataFrame({
        "date": df[cols["date"]],
        "description": df[cols["description"]].astype(str).map(pseudonymize_description),
        "debit": debit_j,
        "credit": credit_j,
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
