"""Per-rule crafted positives (must fire) and controls (must stay silent),
plus small sanity checks for the ingest normalization."""
import re

import numpy as np
import pandas as pd
import pytest

from src import ingest
from src.rules import (
    ALL_RULES,
    Txn,
    cap_hit,
    dormancy_break,
    drain,
    round_trip,
    structuring,
    velocity,
)

EPOCH = pd.Timestamp("2024-01-01")
_ids = iter(range(1_000, 100_000))


def txn(
    hour,
    amount,
    cp="C_other",
    direction="debit",
    txn_type="PAYMENT",
    origin=True,
    before=float("nan"),
    after=float("nan"),
    txn_id=None,
):
    """A canonical transaction with test-friendly defaults."""
    return Txn(
        txn_id=next(_ids) if txn_id is None else txn_id,
        account="C_account",
        ts=EPOCH + pd.Timedelta(hours=hour),
        amount=float(amount),
        direction=direction,
        counterparty=cp,
        balance_after=float(after),
        balance_before=float(before),
        txn_type=txn_type,
        is_origin=origin,
    )


class TestVelocity:
    def test_fires_on_burst_to_same_counterparty(self):
        window = [
            txn(h, 100, cp="C_burst", txn_id=i)
            for i, h in enumerate([0, 2, 5, 9], start=1)
        ]
        flag = velocity(window)
        assert flag is not None
        assert flag.rule_name == "velocity"
        assert flag.txn_id == 4  # the transaction that completes the burst
        assert "4 transactions" in flag.rationale
        assert "C_burst" in flag.rationale

    def test_silent_when_spread_out_or_split_across_counterparties(self):
        spread = [txn(h, 100, cp="C_burst") for h in [0, 5, 11, 20]]
        assert velocity(spread) is None
        split = [txn(h, 100, cp=f"C_{h}") for h in [0, 2, 5, 9]]
        assert velocity(split) is None


class TestDrain:
    def test_fires_on_transfer_emptying_account(self):
        window = [
            txn(3, 9_700, cp="C_mule", txn_type="TRANSFER",
                before=10_000, after=300, txn_id=7)
        ]
        flag = drain(window)
        assert flag is not None
        assert flag.rule_name == "drain"
        # corroborating signal, not an auto-flag (0.7% precision on PaySim)
        assert flag.severity == "medium"
        assert flag.txn_id == 7
        assert "97%" in flag.rationale
        assert "10,000.00" in flag.rationale

    def test_silent_on_partial_drain_or_ineligible_rows(self):
        partial = [txn(3, 8_000, txn_type="CASH_OUT", before=10_000, after=2_000)]
        assert drain(partial) is None
        payment_full = [txn(3, 10_000, txn_type="PAYMENT", before=10_000, after=0)]
        assert drain(payment_full) is None
        untracked = [txn(3, 5_000, txn_type="TRANSFER", before=0, after=0)]
        assert drain(untracked) is None


class TestStructuring:
    def test_fires_on_three_just_under_10k_within_window(self):
        window = [
            txn(0, 9_700, txn_id=1),
            txn(50, 9_900, txn_id=2),
            txn(160, 9_510, txn_id=3),
        ]
        flag = structuring(window)
        assert flag is not None
        assert flag.rule_name == "structuring"
        assert flag.txn_id == 3
        for expected in ("9,700.00", "9,900.00", "9,510.00", "10,000"):
            assert expected in flag.rationale

    def test_silent_when_too_slow_or_amounts_not_just_under(self):
        slow = [txn(0, 9_700), txn(100, 9_900), txn(200, 9_510)]
        assert structuring(slow) is None
        not_under = [txn(0, 10_000), txn(5, 9_400), txn(10, 9_900)]
        assert structuring(not_under) is None


class TestDormancyBreak:
    @staticmethod
    def history():
        # 6 transactions; amounts [100, 200, 250, 300, 400, 500] -> P90 = 450.
        # The dormant counterparty C_dorm is last seen at step 10.
        return [
            txn(0, 100, cp="C_reg"),
            txn(5, 200, cp="C_reg"),
            txn(10, 250, cp="C_dorm"),
            txn(20, 300, cp="C_reg"),
            txn(30, 400, cp="C_reg"),
            txn(40, 500, cp="C_reg"),
        ]

    def test_fires_on_large_payment_after_long_gap(self):
        window = self.history() + [txn(400, 5_000, cp="C_dorm", txn_id=99)]
        flag = dormancy_break(window)
        assert flag is not None
        assert flag.rule_name == "dormancy_break"
        assert flag.txn_id == 99
        assert "C_dorm" in flag.rationale
        assert "390 steps" in flag.rationale
        assert "5,000.00" in flag.rationale
        assert "450.00" in flag.rationale

    def test_silent_on_small_amount_short_gap_or_new_counterparty(self):
        small = self.history() + [txn(400, 300, cp="C_dorm")]
        assert dormancy_break(small) is None
        short_gap = self.history() + [txn(110, 5_000, cp="C_dorm")]
        assert dormancy_break(short_gap) is None
        brand_new = self.history() + [txn(400, 5_000, cp="C_never_seen")]
        assert dormancy_break(brand_new) is None


class TestRoundTrip:
    def test_fires_when_money_returns_within_tolerance(self):
        window = [
            txn(0, 1_000, cp="C_peer", txn_type="TRANSFER", txn_id=11),
            txn(24, 950, cp="C_peer", direction="credit", origin=False,
                txn_type="TRANSFER", txn_id=12),
        ]
        flag = round_trip(window)
        assert flag is not None
        assert flag.rule_name == "round_trip"
        assert flag.txn_id == 12  # the returning leg gets flagged
        assert "1,000.00" in flag.rationale
        assert "950.00" in flag.rationale
        assert "24 steps" in flag.rationale

    def test_silent_when_return_too_late_or_amount_off(self):
        late = [
            txn(0, 1_000, cp="C_peer"),
            txn(60, 1_000, cp="C_peer", direction="credit", origin=False),
        ]
        assert round_trip(late) is None
        off_amount = [
            txn(0, 1_000, cp="C_peer"),
            txn(24, 700, cp="C_peer", direction="credit", origin=False),
        ]
        assert round_trip(off_amount) is None


class TestCapHit:
    def test_fires_on_amount_exactly_at_cap(self):
        window = [
            txn(5, 10_000_000, cp="C_mule", txn_type="TRANSFER",
                before=25_000_000, after=15_000_000, txn_id=31)
        ]
        flag = cap_hit(window)
        assert flag is not None
        assert flag.rule_name == "cap_hit"
        assert flag.severity == "high"
        assert flag.txn_id == 31
        assert "exactly at the system transfer limit" in flag.rationale
        assert "10,000,000.00" in flag.rationale

    def test_silent_near_cap_or_on_inbound_amounts(self):
        near = [txn(5, 9_999_999.99, txn_type="TRANSFER")]
        assert cap_hit(near) is None
        inbound = [txn(5, 10_000_000, direction="credit", origin=False)]
        assert cap_hit(inbound) is None


@pytest.mark.parametrize("rule", ALL_RULES, ids=lambda r: r.__name__)
def test_rules_stay_silent_on_empty_window(rule):
    assert rule([]) is None


class TestIngest:
    def test_paysim_detection_and_normalization(self):
        raw = pd.DataFrame({
            "step": [1, 2],
            "type": ["TRANSFER", "CASH_IN"],
            "amount": [500.0, 200.0],
            "nameOrig": ["C1", "C1"],
            "oldbalanceOrg": [600.0, 100.0],
            "newbalanceOrig": [100.0, 300.0],
            "nameDest": ["M99", "C2"],
            "oldbalanceDest": [0.0, 250.0],
            "newbalanceDest": [0.0, 50.0],
            "isFraud": [0, 0],
        })
        assert ingest.detect_format(raw) == "paysim"
        canon = ingest.from_paysim(raw)
        assert len(canon) == 4  # an originator view + a destination view per row
        origin = canon[canon["is_origin"]].set_index("txn_id")
        assert origin.loc[0, "direction"] == "debit"
        assert origin.loc[1, "direction"] == "credit"  # CASH_IN tops up origin
        assert origin.loc[0, "ts"] == ingest.PAYSIM_EPOCH + pd.Timedelta(hours=1)
        merchant = canon[canon["account"] == "M99"].iloc[0]
        assert np.isnan(merchant["balance_after"])
        assert np.isnan(merchant["balance_before"])

    def test_counterparty_parsing_from_descriptions(self):
        # wallet-to-wallet rows normalize to the phone number, with or
        # without a name; channel-prefixed rows keep the merchant string
        assert ingest.parse_counterparty("SLEIMAN SALLOUM - 96170230393") == "96170230393"
        assert ingest.parse_counterparty("+96179106076") == "96179106076"
        assert ingest.parse_counterparty("PAY BY CARD - CAFE YOUNES") == "CAFE YOUNES"
        assert ingest.parse_counterparty("SCAN TO PAY: SPINNEYS DBAYEH") == "SPINNEYS DBAYEH"
        assert ingest.parse_counterparty("  SALARY  ") == "SALARY"
        # telecom top-ups also end in the beneficiary phone number
        assert ingest.parse_counterparty("ALFA ALFA $10-+96170315068") == "96170315068"
        # 8-digit card processor refs are NOT phones
        assert (ingest.parse_counterparty("PAY BY CARD LINKEDINPREA*28941333")
                == "LINKEDINPREA*28941333")

    def test_pseudonymizer_emits_stable_letter_tokens(self):
        from src.pseudonymize import _token, pseudonymize_description

        assert _token("96170230393") == _token("96170230393")
        assert _token("96170230393").isalpha()
        masked = pseudonymize_description("SLEIMAN SALLOUM - 96170230393")
        assert masked.startswith("W2W CP-")
        # no digit sequences (the lone '2' in the W2W channel keyword is fine)
        assert not re.search(r"\d{2,}", masked)
        # same phone, different spelling -> same pseudonym
        assert masked == pseudonymize_description("S. SALLOUM - 96170230393")

    def test_bank_csv_detection_and_normalization(self, tmp_path):
        csv = tmp_path / "stmt.csv"
        csv.write_text(
            "date,description,debit,credit,balance\n"
            "2024-03-01,COFFEE SHOP,4.50,,995.50\n"
            "2024-03-02,SALARY,,2000.00,2995.50\n"
        )
        assert ingest.detect_format(pd.read_csv(csv)) == "bank_csv"
        canon = ingest.load_transactions(csv, account="acct_1")
        assert list(canon["direction"]) == ["debit", "credit"]
        assert list(canon["amount"]) == [4.5, 2000.0]
        assert canon.loc[0, "balance_before"] == pytest.approx(1000.0)
        assert canon.loc[1, "balance_before"] == pytest.approx(995.5)
        assert canon["txn_type"].isna().all()
