"""Checks on step 6: scores are out of fold, and the cutoff, swap set and limits do what the README says."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROC, load_json  # noqa: E402
from s5_default import out_of_fold  # noqa: E402
from s6_decision import LGD, LOSS_BUDGET, MARGIN, MAX_MONTHS, approve_same_number, break_even, expected_profit, limit_months, realized_profit  # noqa: E402


@pytest.fixture(scope="module")
def d():
    return pd.read_parquet(PROC / "loan_scores.parquet")


@pytest.fixture(scope="module")
def s6():
    return load_json("s6_decision.json")


def test_scores_never_see_their_own_outcome():
    # A model that memorizes its training rows is perfect in sample and a coin flip out of fold on random labels.
    rng = np.random.default_rng(0)
    X, y = pd.DataFrame(rng.normal(size=(600, 3))), rng.integers(0, 2, 600)
    memorizer = KNeighborsClassifier(1)
    assert roc_auc_score(y, memorizer.fit(X, y).predict_proba(X)[:, 1]) == 1
    oof, _ = out_of_fold(memorizer, X, y, RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0))
    assert abs(roc_auc_score(y, oof) - 0.5) < 0.1


def test_worked_example():
    # 10 earned on a good 100, 60 lost on a bad one: break-even at 1 in 7
    assert break_even(0.6, 0.1) == pytest.approx(1 / 7)
    assert expected_profit(1 / 7, 100, 0.6, 0.1) == pytest.approx(0)
    assert expected_profit(0.05, 100, 0.6, 0.1) == pytest.approx(0.95 * 10 - 0.05 * 60)
    assert list(realized_profit(np.array([0, 1]), np.array([100, 100]), 0.6, 0.1)) == pytest.approx([10, -60])


def test_cutoff_tightens_with_losses_and_loosens_with_margin():
    assert break_even(0.8, 0.1) < break_even(0.6, 0.1) < break_even(0.4, 0.1)
    assert break_even(0.6, 0.05) < break_even(0.6, 0.1) < break_even(0.6, 0.15)


def test_bands_cover_every_loan_and_match_the_cutoff(d, s6):
    assert sum(b["loans"] for b in s6["bands"]) == len(d)
    assert sum(b["defaults"] for b in s6["bands"]) == d["bad"].sum()
    approved = [b for b in s6["bands"] if b["approved"]]
    assert sum(b["loans"] for b in approved) == (d["model"] < break_even()).sum() == s6["model"]["approved"]
    assert all(b["expected_profit_per_100"] > 0 for b in approved)
    assert all(b["expected_profit_per_100"] < 0 for b in s6["bands"] if not b["approved"])


def test_swap_set_explains_the_whole_profit_gap(d, s6):
    ok = d["model"] < break_even()
    base = approve_same_number(d["baseline"], ok.sum())
    assert ok.sum() == base.sum() and s6["swap_in"]["loans"] == s6["swap_out"]["loans"]
    profit = realized_profit(d["bad"], d["amount"], LGD, MARGIN)
    assert s6["swap_gain"] == pytest.approx(profit[ok].sum() - profit[base].sum(), abs=1)


def test_limits_stay_inside_the_loss_budget(s6):
    assert limit_months(0.0001) == MAX_MONTHS
    limits = [b["limit_months"] for b in s6["bands"]]
    assert limits == sorted(limits, reverse=True)
    for b in s6["bands"]:
        assert b["expected_loss_share_of_inflow"] <= LOSS_BUDGET
        assert b["approved"] == (b["limit_months"] > 0)
