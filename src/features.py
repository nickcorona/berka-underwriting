"""Loan-level features built only from account activity strictly before the loan date.

District statistics are deliberately excluded: they were measured in 1995-96 and would leak future
information into loans granted earlier.
"""
import numpy as np
import pandas as pd

FEATURES = ["months_history", "avg_inflow_12m", "avg_outflow_12m", "avg_net_12m", "cv_inflow_12m",
            "min_balance_12m", "avg_balance_12m", "share_days_negative", "n_penalty_interest",
            "n_months_no_inflow_12m", "amount", "duration", "payments", "payment_to_inflow",
            "payment_to_avg_balance"]


def build_features(trans, loans):
    """trans: cleaned transactions (needs account_id, date, type, amount, category, day_end_balance).
    loans: loan_id, account_id, date, amount, duration, payments. Returns one row per loan plus
    `max_tx_date_used` so leakage can be tested."""
    rows = []
    tg = dict(tuple(trans.groupby("account_id")))
    for ln in loans.itertuples(index=False):
        h = tg.get(ln.account_id, trans.iloc[0:0])
        h = h[h["date"] < ln.date]  # the only place history is cut: strictly before the decision
        last12 = h[h["date"] >= ln.date - pd.DateOffset(months=12)]
        months = pd.period_range((ln.date - pd.DateOffset(months=12)).to_period("M"), (ln.date - pd.DateOffset(months=1)).to_period("M"), freq="M")
        mon = last12.assign(m=last12["date"].dt.to_period("M"))
        infl = mon[mon["type"] == "credit"].groupby("m")["amount"].sum().reindex(months, fill_value=0.0)
        outf = mon[mon["type"] == "debit"].groupby("m")["amount"].sum().reindex(months, fill_value=0.0)
        days = h.drop_duplicates(["date"], keep="last")
        avg_in = infl.mean()
        rows.append({
            "loan_id": ln.loan_id, "account_id": ln.account_id, "loan_date": ln.date,
            "max_tx_date_used": h["date"].max() if len(h) else pd.NaT,
            "months_history": (len(h["date"].dt.to_period("M").unique()) if len(h) else 0),
            "avg_inflow_12m": avg_in, "avg_outflow_12m": outf.mean(), "avg_net_12m": (infl - outf).mean(),
            "cv_inflow_12m": float(infl.std() / avg_in) if avg_in > 0 else np.nan,
            "min_balance_12m": last12["day_end_balance"].min() if len(last12) else np.nan,
            "avg_balance_12m": last12["day_end_balance"].mean() if len(last12) else np.nan,
            "share_days_negative": float((days["day_end_balance"] < 0).mean()) if len(days) else np.nan,
            "n_penalty_interest": int((h["category"] == "penalty_interest").sum()),
            "n_months_no_inflow_12m": int((infl == 0).sum()),
            "amount": ln.amount, "duration": ln.duration, "payments": ln.payments,
            "payment_to_inflow": ln.payments / avg_in if avg_in > 0 else np.nan,
            "payment_to_avg_balance": ln.payments / last12["day_end_balance"].mean() if len(last12) and last12["day_end_balance"].mean() > 0 else np.nan,
        })
    return pd.DataFrame(rows)
