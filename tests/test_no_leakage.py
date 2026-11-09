"""Leakage guard for the default model: features must use only activity strictly before the loan date.

1. Every feature row's latest transaction used is before its loan date.
2. Adding huge synthetic transactions on and after the loan date changes no feature value.
3. The feature list contains nothing derived from the outcome.
Fails if anyone later adds a feature that reads post-decision data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROC  # noqa: E402
from features import FEATURES, build_features  # noqa: E402
from s5_default import load_loans  # noqa: E402

COLS = ["account_id", "date", "type", "amount", "category", "day_end_balance"]


def _data(n=60):
    trans = pd.read_parquet(PROC / "transactions.parquet", columns=COLS)
    loans = load_loans().sample(n, random_state=0)
    trans = trans[trans["account_id"].isin(loans["account_id"])]
    return trans, loans.drop(columns=["status", "bad"])


def test_history_strictly_before_loan_date():
    trans, loans = _data()
    X = build_features(trans, loans)
    assert (X["max_tx_date_used"] < X["loan_date"]).all()


def test_post_decision_transactions_do_not_change_features():
    trans, loans = _data()
    base = build_features(trans, loans).set_index("loan_id")[FEATURES]
    poison = []
    for ln in loans.itertuples(index=False):
        for days, ttype, amt, cat in [(0, "credit", 9e6, "pension"), (1, "debit", 9e6, "penalty_interest"), (40, "credit", 9e6, None)]:
            poison.append({"account_id": ln.account_id, "date": ln.date + pd.Timedelta(days=days), "type": ttype,
                           "amount": amt, "category": cat, "day_end_balance": -9e6})
    poisoned = pd.concat([trans, pd.DataFrame(poison)], ignore_index=True)
    after = build_features(poisoned, loans).set_index("loan_id")[FEATURES]
    pd.testing.assert_frame_equal(base, after)


def test_no_outcome_columns_in_features():
    banned = {"status", "bad", "default", "loan_status"}
    assert not banned & set(FEATURES)
