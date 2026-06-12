"""Explainable anomaly rules over per-account transaction windows.

A *window* is the chronologically sorted sequence of canonical transactions
(``Txn``) for a single account, as produced by ``iter_windows``. Each rule is
a pure function ``window -> Optional[Flag]``: it scans the window and returns
a ``Flag`` for the first transaction that triggers the rule, or ``None``.
Every rule also has an ``iter_<rule>`` generator variant that yields *every*
occurrence in the window — the per-account windows of PaySim rarely contain
more than one, but a months-long single-account bank statement is one big
window and needs them (see ``iter_all_flags``).

Rationales are one-line plain-English explanations carrying the actual
numbers involved.

Time: 1 PaySim step == 1 hour, so "N steps" thresholds are implemented as
N-hour windows and work unchanged on real timestamped data (bank statements).

Rules never see fraud labels; evaluation joins flags back by ``txn_id``.
Rules that describe an account's own behaviour (velocity, drain, structuring,
dormancy_break, cap_hit, and the outbound leg of round_trip) only consider
rows where the account initiated the transaction (``is_origin``), so
high-traffic recipients such as merchants cannot trigger them via inbound
noise.

Severity encodes how actionable a rule is on its own: 'high' rules are
precise enough that the scoring layer (src/detector.py) always flags them;
'medium'/'low' rules are corroborating signals that additionally need the
anomaly score to clear the threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd


class Txn(NamedTuple):
    """One canonical transaction seen from one account's perspective."""

    txn_id: int
    account: str
    ts: pd.Timestamp
    amount: float
    direction: str            # 'debit' (money out) | 'credit' (money in)
    counterparty: str
    balance_after: float      # NaN when unknown (e.g. merchant accounts)
    balance_before: float     # NaN when unknown
    txn_type: Optional[str]   # PaySim type; None for bank statements
    is_origin: bool           # True when this account initiated the txn


@dataclass(frozen=True)
class Flag:
    rule_name: str
    severity: str             # 'low' | 'medium' | 'high'
    rationale: str            # one line, plain English, with the numbers in it
    txn_id: int               # the transaction the flag points at


Window = Sequence[Txn]


def _hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return (end - start) / pd.Timedelta(hours=1)


def _is_num(x: Optional[float]) -> bool:
    return x is not None and not np.isnan(x)


# --------------------------------------------------------------------------
# 1. velocity — >3 transactions to the same counterparty within 10 steps
# --------------------------------------------------------------------------
VELOCITY_MAX_TO_SAME = 3
VELOCITY_WINDOW_STEPS = 10.0


def iter_velocity(window: Window) -> Iterator[Flag]:
    """Every burst of >3 outgoing txns to one counterparty within 10 steps.

    After a burst fires, that counterparty's tally resets so one sustained
    burst yields one flag instead of one per extra transaction.
    """
    if len(window) <= VELOCITY_MAX_TO_SAME:
        return
    recent: dict[str, list[Txn]] = {}
    for t in window:
        if not (t.is_origin and t.direction == "debit"):
            continue
        burst = recent.setdefault(t.counterparty, [])
        burst.append(t)
        while _hours(burst[0].ts, t.ts) > VELOCITY_WINDOW_STEPS:
            burst.pop(0)
        if len(burst) > VELOCITY_MAX_TO_SAME:
            span = _hours(burst[0].ts, t.ts)
            yield Flag(
                "velocity",
                "medium",
                f"{len(burst)} transactions to {t.counterparty} within "
                f"{span:.0f} steps (threshold: more than "
                f"{VELOCITY_MAX_TO_SAME} within {VELOCITY_WINDOW_STEPS:.0f} steps)",
                t.txn_id,
            )
            burst.clear()


def velocity(window: Window) -> Optional[Flag]:
    """More than 3 outgoing transactions to one counterparty within 10 steps."""
    return next(iter_velocity(window), None)


# --------------------------------------------------------------------------
# 2. drain — a TRANSFER/CASH_OUT that empties >=95% of the balance
# --------------------------------------------------------------------------
DRAIN_FRACTION = 0.95
DRAIN_TYPES = {"TRANSFER", "CASH_OUT"}


def iter_drain(window: Window) -> Iterator[Flag]:
    """Every transaction that empties >=95% of the originator's balance."""
    for t in window:
        if not (t.is_origin and t.direction == "debit"):
            continue
        if t.txn_type is not None and t.txn_type not in DRAIN_TYPES:
            continue
        # PaySim quirk: the balance columns are known-inconsistent for some
        # rows (e.g. oldbalanceOrg == 0 despite a positive amount, and
        # merchant-side balances are nulled at ingest). Requiring a known,
        # strictly positive prior balance keeps the rule from firing on that
        # bookkeeping noise — keep this guard hard.
        if not (_is_num(t.balance_before) and _is_num(t.balance_after)):
            continue
        if t.balance_before <= 0:
            continue
        drained = (t.balance_before - t.balance_after) / t.balance_before
        if drained >= DRAIN_FRACTION:
            label = t.txn_type or "Debit"
            yield Flag(
                "drain",
                # 0.7% precision on the PaySim dev sample: a strong recall
                # signal but far too noisy to auto-flag on its own, so it
                # corroborates the anomaly score instead (src/detector.py).
                "medium",
                f"{label} of {t.amount:,.2f} emptied {drained:.0%} of the "
                f"account (balance went {t.balance_before:,.2f} -> "
                f"{t.balance_after:,.2f})",
                t.txn_id,
            )


def drain(window: Window) -> Optional[Flag]:
    """A TRANSFER or CASH_OUT that empties >=95% of the originator's balance.

    Mirrors PaySim's actual fraud pattern (account takeover, then drain):
    oldbalanceOrg > 0 and newbalanceOrig ~ 0. Rows without balance data
    (e.g. merchants, untracked accounts) can never trigger it. For sources
    with no transaction types (bank statements) every debit is eligible.
    """
    return next(iter_drain(window), None)


# --------------------------------------------------------------------------
# 3. structuring — 3+ amounts just under a round threshold within 168 steps
# --------------------------------------------------------------------------
STRUCTURING_THRESHOLDS = (10_000.0, 50_000.0, 100_000.0, 200_000.0)
STRUCTURING_MARGIN = 0.05
STRUCTURING_MIN_COUNT = 3
STRUCTURING_WINDOW_STEPS = 168.0


def _just_under(amount: float) -> Optional[float]:
    """The round threshold this amount sits within 5% under, if any."""
    for threshold in STRUCTURING_THRESHOLDS:
        if threshold * (1 - STRUCTURING_MARGIN) <= amount < threshold:
            return threshold
    return None


def iter_structuring(window: Window) -> Iterator[Flag]:
    """Every cluster of 3+ just-under-threshold amounts within 168 steps.

    A cluster resets once it fires, so a long run of near-threshold amounts
    yields one flag per 3 rather than one per transaction.
    """
    if len(window) < STRUCTURING_MIN_COUNT:
        return
    recent: dict[tuple[str, float], list[Txn]] = {}
    for t in window:
        if not t.is_origin:
            continue
        threshold = _just_under(t.amount)
        if threshold is None:
            continue
        cluster = recent.setdefault((t.direction, threshold), [])
        cluster.append(t)
        while _hours(cluster[0].ts, t.ts) > STRUCTURING_WINDOW_STEPS:
            cluster.pop(0)
        if len(cluster) >= STRUCTURING_MIN_COUNT:
            span = _hours(cluster[0].ts, t.ts)
            amounts = ", ".join(f"{x.amount:,.2f}" for x in cluster)
            yield Flag(
                "structuring",
                "high",
                f"{len(cluster)} {t.direction}s of {amounts} all within 5% "
                f"under {threshold:,.0f} inside {span:.0f} steps",
                t.txn_id,
            )
            cluster.clear()


def structuring(window: Window) -> Optional[Flag]:
    """3+ same-direction amounts each within 5% under one round threshold
    (10k/50k/100k/200k) inside 168 steps (7 days)."""
    return next(iter_structuring(window), None)


# --------------------------------------------------------------------------
# 4. dormancy_break — large payment to a long-unseen counterparty
# --------------------------------------------------------------------------
DORMANCY_GAP_STEPS = 360.0
DORMANCY_PERCENTILE = 90
DORMANCY_MIN_HISTORY = 5


def iter_dormancy_break(window: Window) -> Iterator[Flag]:
    """Every large payment that revives a 360+ step dormant counterparty."""
    if len(window) <= DORMANCY_MIN_HISTORY:
        return
    last_paid: dict[str, pd.Timestamp] = {}
    outflows: list[float] = []
    for t in window:
        if not (t.is_origin and t.direction == "debit"):
            continue
        previous = last_paid.get(t.counterparty)
        if previous is not None and len(outflows) >= DORMANCY_MIN_HISTORY:
            gap = _hours(previous, t.ts)
            if gap >= DORMANCY_GAP_STEPS:
                p90 = float(np.percentile(outflows, DORMANCY_PERCENTILE))
                if t.amount > p90:
                    yield Flag(
                        "dormancy_break",
                        "medium",
                        f"Sent {t.amount:,.2f} to {t.counterparty} after "
                        f"{gap:.0f} steps without paying them; amount exceeds "
                        f"the account's 90th-percentile outgoing payment "
                        f"({p90:,.2f})",
                        t.txn_id,
                    )
        last_paid[t.counterparty] = t.ts
        outflows.append(t.amount)


def dormancy_break(window: Window) -> Optional[Flag]:
    """A counterparty this account hasn't paid in 360+ steps suddenly
    receives an amount above the account's 90th-percentile outgoing payment.

    Fully originator-relative — this is an *unusual outflow destination*
    check: the dormancy gap is measured from the last time this account paid
    that counterparty, and the percentile is computed over the account's own
    prior outgoing amounts. At least DORMANCY_MIN_HISTORY prior outgoing
    payments are required for the percentile to mean anything.
    """
    return next(iter_dormancy_break(window), None)


# --------------------------------------------------------------------------
# 5. round_trip — A->B then B->A within 48 steps at +/-10% of the amount
# --------------------------------------------------------------------------
ROUND_TRIP_WINDOW_STEPS = 48.0
ROUND_TRIP_TOLERANCE = 0.10


def iter_round_trip(window: Window) -> Iterator[Flag]:
    """Every inbound transaction that returns a recent outbound amount.

    Each outbound leg is consumed by the first return that matches it, so a
    pair yields exactly one flag.
    """
    if len(window) < 2:
        return
    sent: dict[str, list[Txn]] = {}
    for t in window:
        if t.is_origin and t.direction == "debit":
            sent.setdefault(t.counterparty, []).append(t)
        elif t.direction == "credit":
            outbound = sent.get(t.counterparty)
            if not outbound:
                continue
            while outbound and _hours(outbound[0].ts, t.ts) > ROUND_TRIP_WINDOW_STEPS:
                outbound.pop(0)
            for i, out in enumerate(outbound):
                if out.amount > 0 and abs(t.amount - out.amount) <= (
                    ROUND_TRIP_TOLERANCE * out.amount
                ):
                    gap = _hours(out.ts, t.ts)
                    yield Flag(
                        "round_trip",
                        "high",
                        f"{out.amount:,.2f} sent to {t.counterparty} came back "
                        f"as {t.amount:,.2f} just {gap:.0f} steps later "
                        f"(within +/-10%)",
                        t.txn_id,
                    )
                    del outbound[i]
                    break


def round_trip(window: Window) -> Optional[Flag]:
    """Money sent to a counterparty comes back within 48 steps at +/-10%.

    Flags the returning (inbound) transaction.
    """
    return next(iter_round_trip(window), None)


# --------------------------------------------------------------------------
# 6. cap_hit — amount exactly at a system transfer cap
# --------------------------------------------------------------------------
TRANSFER_CAPS = (10_000_000.0,)


def iter_cap_hit(
    window: Window, caps: Sequence[float] = TRANSFER_CAPS
) -> Iterator[Flag]:
    """Every outgoing amount sitting exactly on a system transfer cap."""
    for t in window:
        if not (t.is_origin and t.direction == "debit"):
            continue
        for cap in caps:
            if t.amount == cap:
                yield Flag(
                    "cap_hit",
                    "high",
                    f"Amount {t.amount:,.2f} is exactly at the system "
                    f"transfer limit of {cap:,.2f}",
                    t.txn_id,
                )
                break


def cap_hit(
    window: Window, caps: Sequence[float] = TRANSFER_CAPS
) -> Optional[Flag]:
    """An outgoing amount exactly equal to a system transfer cap.

    When a drained balance exceeds the cap, the movement is truncated to
    exactly the cap (PaySim caps at 10,000,000), so the account is *not*
    emptied and the drain rule stays silent. Note PaySim truncates large
    legitimate transfers too, so this is not a pure fraud signal — but on
    the dev sample it still runs ~18x the precision of drain while
    recovering the cap-blocked drains. The cap list is configurable per
    deployment.
    """
    return next(iter_cap_hit(window, caps), None)


ALL_RULES = (velocity, drain, structuring, dormancy_break, round_trip, cap_hit)
ITER_RULES = (
    iter_velocity,
    iter_drain,
    iter_structuring,
    iter_dormancy_break,
    iter_round_trip,
    iter_cap_hit,
)


def apply_rules(window: Window, rules: Sequence = ALL_RULES) -> list[Flag]:
    """Run every rule over one window; collect the first flag of each."""
    flags = []
    for rule in rules:
        flag = rule(window)
        if flag is not None:
            flags.append(flag)
    return flags


def iter_all_flags(window: Window) -> Iterator[Flag]:
    """Every occurrence of every rule in one window (case-study mode)."""
    for rule_iter in ITER_RULES:
        yield from rule_iter(window)


def iter_windows(canonical: pd.DataFrame) -> Iterator[tuple[str, list[Txn]]]:
    """Yield (account, time-sorted list of Txn) for each account."""
    ordered = canonical.sort_values(["account", "ts", "txn_id"], kind="stable")
    current_account: Optional[str] = None
    bucket: list[Txn] = []
    for row in ordered.itertuples(index=False):
        if row.account != current_account and bucket:
            yield current_account, bucket
            bucket = []
        current_account = row.account
        bucket.append(
            Txn(
                txn_id=int(row.txn_id),
                account=row.account,
                ts=row.ts,
                amount=float(row.amount),
                direction=row.direction,
                counterparty=row.counterparty,
                balance_after=float(row.balance_after),
                balance_before=float(row.balance_before),
                txn_type=row.txn_type if isinstance(row.txn_type, str) else None,
                is_origin=bool(row.is_origin),
            )
        )
    if bucket:
        yield current_account, bucket
