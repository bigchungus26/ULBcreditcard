"""Normalize transaction sources into one canonical transaction schema.

Two supported input formats, auto-detected from column names:

* PaySim parquet/CSV — columns: step, type, amount, nameOrig, oldbalanceOrg,
  newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, [isFraud, ...]
* Generic bank-statement CSV — columns: date, description, debit, credit,
  balance

Canonical schema (one row per *account view* of a transaction):

    txn_id         int      row number in the source file; PaySim rows appear
                            twice (originator view + destination view) and
                            both views share the same txn_id
    account        str      the account this row is viewed from
    ts             datetime transaction time; for PaySim this is
                            PAYSIM_EPOCH + step hours (1 step == 1 hour)
    amount         float    positive transaction amount
    direction      str      'debit' = money out of account, 'credit' = money in
    counterparty   str      the other account / the statement description
    balance_after  float    account balance after the txn (NaN if unknown)
    balance_before float    account balance before the txn (NaN if unknown)
    txn_type       str|None PaySim type; None for bank statements
    is_origin      bool     True when this account initiated the transaction
    is_fraud       float    PaySim label (NaN when the source is unlabeled)

PaySim rows are emitted from both sides so that one account's window contains
its incoming *and* outgoing money movements (required by rules like
round_trip). Merchant accounts (names starting with "M") carry no balance
data in PaySim: their balances are emitted as NaN. Rows are never dropped.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

#: 1 PaySim step == 1 hour from this fixed (arbitrary) epoch.
PAYSIM_EPOCH = pd.Timestamp("2024-01-01 00:00:00")

PAYSIM_REQUIRED = {
    "step", "type", "amount", "nameorig", "namedest",
    "oldbalanceorg", "newbalanceorig",
}
BANK_REQUIRED = {"date", "description", "debit", "credit", "balance"}

CANONICAL_COLUMNS = [
    "txn_id", "account", "ts", "amount", "direction", "counterparty",
    "balance_after", "balance_before", "txn_type", "is_origin", "is_fraud",
]


def detect_format(df: pd.DataFrame) -> str:
    """Return 'paysim' or 'bank_csv' based on the columns present."""
    cols = {str(c).strip().lower() for c in df.columns}
    if PAYSIM_REQUIRED <= cols:
        return "paysim"
    if BANK_REQUIRED <= cols:
        return "bank_csv"
    raise ValueError(
        "Unrecognized transaction format: expected PaySim columns "
        f"{sorted(PAYSIM_REQUIRED)} or bank-statement columns "
        f"{sorted(BANK_REQUIRED)}, got {sorted(cols)}"
    )


def from_paysim(df: pd.DataFrame) -> pd.DataFrame:
    """PaySim frame -> canonical frame (two view rows per source transaction)."""
    n = len(df)
    txn_id = np.arange(n, dtype=np.int64)
    ts = PAYSIM_EPOCH + pd.to_timedelta(df["step"].to_numpy(), unit="h")
    amount = df["amount"].to_numpy(dtype=float)
    txn_type = df["type"].astype(str).to_numpy()
    name_orig = df["nameOrig"].astype(str).to_numpy()
    name_dest = df["nameDest"].astype(str).to_numpy()
    cash_in = txn_type == "CASH_IN"
    is_fraud = (
        df["isFraud"].to_numpy(dtype=float)
        if "isFraud" in df.columns
        else np.full(n, np.nan)
    )
    merchant_dest = df["nameDest"].astype(str).str.startswith("M").to_numpy()

    origin_view = pd.DataFrame({
        "txn_id": txn_id,
        "account": name_orig,
        "ts": ts,
        "amount": amount,
        # CASH_IN tops up the originator; every other type moves money out.
        "direction": np.where(cash_in, "credit", "debit"),
        "counterparty": name_dest,
        "balance_after": df["newbalanceOrig"].to_numpy(dtype=float),
        "balance_before": df["oldbalanceOrg"].to_numpy(dtype=float),
        "txn_type": txn_type,
        "is_origin": True,
        "is_fraud": is_fraud,
    })
    dest_view = pd.DataFrame({
        "txn_id": txn_id,
        "account": name_dest,
        "ts": ts,
        "amount": amount,
        "direction": np.where(cash_in, "debit", "credit"),
        "counterparty": name_orig,
        # Merchants have no balance data: keep the rows, null the balances.
        "balance_after": np.where(
            merchant_dest, np.nan, df["newbalanceDest"].to_numpy(dtype=float)
        ),
        "balance_before": np.where(
            merchant_dest, np.nan, df["oldbalanceDest"].to_numpy(dtype=float)
        ),
        "txn_type": txn_type,
        "is_origin": False,
        "is_fraud": is_fraud,
    })
    out = pd.concat([origin_view, dest_view], ignore_index=True)
    return out[CANONICAL_COLUMNS]


#: trailing phone-like token: optional +/00 prefix, then 10-15 digits at the
#: end of the description (wallet P2P and telecom top-up rows end in the
#: counterparty's number). Minimum 10 digits so card processor refs like
#: "LINKEDINPREA*28941333" (8 digits) are not mistaken for phones.
_TRAILING_PHONE = re.compile(r"(?:\+|00)?(\d{10,15})\s*$")
#: channel keywords that may prefix a merchant description.
_CHANNEL_PREFIXES = ("PAY BY CARD", "SCAN TO PAY", "W2W")


def parse_counterparty(description: str) -> str:
    """Stable counterparty identity from a bank-statement description.

    Wallet-to-wallet rows carry a phone number, either with a name
    ("SLEIMAN SALLOUM - 96170230393") or bare ("+96179106076") — both
    normalize to the digits of the number, so the same person matches
    across spellings. Card/QR rows ("PAY BY CARD - SHOP") identify the
    counterparty by the merchant string after the channel keyword.
    """
    text = " ".join(str(description).split())
    match = _TRAILING_PHONE.search(text)
    if match:
        return match.group(1)
    upper = text.upper()
    for channel in _CHANNEL_PREFIXES:
        if upper.startswith(channel):
            merchant = text[len(channel):].lstrip(" -:/")
            return merchant if merchant else text
    return text


def _numeric(series: pd.Series) -> pd.Series:
    """Parse a possibly currency-formatted statement column to float."""
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        series = (
            series.astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.strip()
        )
        series = series.replace("", None)
    return pd.to_numeric(series, errors="coerce")


def from_bank_csv(df: pd.DataFrame, account: str = "statement") -> pd.DataFrame:
    """Bank-statement frame -> canonical frame (single-account view)."""
    cols = {str(c).strip().lower(): c for c in df.columns}
    debit = _numeric(df[cols["debit"]]).fillna(0.0).to_numpy()
    credit = _numeric(df[cols["credit"]]).fillna(0.0).to_numpy()
    balance = _numeric(df[cols["balance"]]).to_numpy()
    is_debit = debit > 0
    out = pd.DataFrame({
        "txn_id": np.arange(len(df), dtype=np.int64),
        "account": account,
        "ts": pd.to_datetime(df[cols["date"]]).to_numpy(),
        "amount": np.where(is_debit, debit, credit),
        "direction": np.where(is_debit, "debit", "credit"),
        "counterparty": df[cols["description"]].astype(str).map(parse_counterparty).to_numpy(),
        "balance_after": balance,
        # The statement balance is post-transaction; undoing the transaction
        # recovers the prior balance.
        "balance_before": balance + debit - credit,
        "is_origin": True,
        "is_fraud": np.nan,
    })
    out["txn_type"] = pd.Series([None] * len(out), dtype=object)
    return out[CANONICAL_COLUMNS]


def load_transactions(
    path: Union[str, Path], account: Optional[str] = None
) -> pd.DataFrame:
    """Read a parquet/CSV file, auto-detect its format, return canonical txns."""
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    fmt = detect_format(df)
    if fmt == "paysim":
        return from_paysim(df)
    return from_bank_csv(df, account=account or p.stem)
