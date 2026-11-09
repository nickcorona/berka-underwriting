"""Step 3: recurring inflow/outflow detection.

A counterparty series (account, partner bank + account, direction) is recurring when it is paid in
at least MIN_MONTHS distinct months, in at least 80% of the months between its first and last
payment, with a stable amount (coefficient of variation <= 0.10) and a stable day of month
(median absolute deviation <= 3 days). Uses no purpose codes.

Labels: outflows are scored against the bank's standing-order table (order.asc, a snapshot taken at
the end of the data), so only series still active in the last 3 months are scored. Inflows are scored
on the series the bank coded as pension (a known recurring inflow).
"""
import numpy as np
import pandas as pd
from common import PROC, RAW, save_json

MIN_MONTHS = 4


def detect(t):
    x = t[t["has_partner"].eq(1)].copy()
    x["direction"] = np.where(x["type"] == "credit", "in", "out")
    x["month"] = x["date"].dt.to_period("M")
    g = x.groupby(["account_id", "direction", "bank", "account"])
    s = g.agg(n=("amount", "size"), months=("month", "nunique"), first=("month", "min"), last=("month", "max"),
              amt_mean=("amount", "mean"), amt_std=("amount", "std"), day_med=("date", lambda d: d.dt.day.median()),
              day_mad=("date", lambda d: (d.dt.day - d.dt.day.median()).abs().median()),
              last_date=("date", "max"), pension_share=("category", lambda c: (c == "pension").mean())).reset_index()
    span = (s["last"] - s["first"]).apply(lambda p: p.n) + 1
    s["coverage"] = s["months"] / span
    s["cv"] = (s["amt_std"].fillna(0) / s["amt_mean"]).fillna(0)
    s["recurring"] = (s["months"] >= MIN_MONTHS) & (s["coverage"] >= 0.8) & (s["cv"] <= 0.10) & (s["day_mad"] <= 3)
    return s


def main():
    t = pd.read_parquet(PROC / "transactions.parquet", columns=["account_id", "date", "type", "amount", "bank",
                                                               "account", "has_partner", "category"])
    s = detect(t)
    s.to_parquet(PROC / "recurring_series.parquet", index=False)

    # Outflows vs standing orders (snapshot at data end): score series active in the final 3 months.
    o = pd.read_csv(RAW / "order.asc", sep=";", dtype={"account_to": str, "bank_to": str})
    o_keys = set(zip(o["account_id"], o["bank_to"], o["account_to"]))
    end = t["date"].max()
    out = s[(s["direction"] == "out") & (s["last_date"] >= end - pd.Timedelta(days=92))].copy()
    out["is_order"] = [k in o_keys for k in zip(out["account_id"], out["bank"], out["account"])]
    det = out[out["recurring"]]
    precision_out = det["is_order"].mean()
    recall_out = out.loc[out["is_order"], "recurring"].mean()

    # Inflows: pension-coded series are known recurring inflows.
    inn = s[s["direction"] == "in"]
    pension = inn[inn["pension_share"] >= 0.9]
    recall_pension = pension["recurring"].mean()
    det_in = inn[inn["recurring"]]

    save_json("s3_recurring.json", {
        "counterparty_series": int(len(s)),
        "outflow_series_scored": int(len(out)),
        "outflow_detected_recurring": int(len(det)),
        "outflow_precision_vs_standing_orders": round(float(precision_out), 4),
        "outflow_base_rate_standing_orders": round(float(out["is_order"].mean()), 4),
        "outflow_recall_vs_standing_orders": round(float(recall_out), 4),
        "inflow_detected_recurring": int(len(det_in)),
        "inflow_pension_series": int(len(pension)),
        "inflow_recall_on_pension_series": round(float(recall_pension), 4),
        "inflow_detected_share_coded_pension": round(float((det_in["pension_share"] >= 0.9).mean()), 4),
    })


if __name__ == "__main__":
    main()
