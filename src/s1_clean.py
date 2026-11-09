"""Step 1: clean transactions (English codes, real dates) and monthly cash flow per account.

Outputs data/processed/transactions.parquet, data/processed/monthly.parquet, results/s1_clean.json.
"""
import numpy as np
import pandas as pd
from common import PROC, RAW, save_json

TYPE = {"PRIJEM": "credit", "VYDAJ": "debit", "VYBER": "debit"}  # VYBER as type = withdrawal (debit)
OPERATION = {
    "VYBER KARTOU": "card_withdrawal", "VKLAD": "cash_deposit", "PREVOD Z UCTU": "transfer_in",
    "VYBER": "cash_withdrawal", "PREVOD NA UCET": "transfer_out",
}
K_SYMBOL = {
    "POJISTNE": "insurance", "SLUZBY": "statement_fee", "UROK": "interest_credit",
    "SANKC. UROK": "penalty_interest", "SIPO": "household", "DUCHOD": "pension", "UVER": "loan_payment",
}


def parse_date(s):
    s = s.astype(int).astype(str).str.zfill(6)
    return pd.to_datetime("19" + s, format="%Y%m%d")


def main():
    t = pd.read_csv(RAW / "trans.asc", sep=";", dtype={"bank": "string", "account": "string", "k_symbol": "string"},
                    keep_default_na=False, na_values=[""])
    raw_rows = len(t)
    t["date"] = parse_date(t["date"])
    t["type"] = t["type"].map(TYPE)
    t["operation"] = t["operation"].map(OPERATION).fillna("none")
    ks = t["k_symbol"].fillna("").str.strip()
    t["category"] = ks.map(K_SYMBOL)  # NaN where the bank left the purpose code blank
    t["bank"] = t["bank"].fillna("").str.strip()
    t["has_partner"] = t["account"].fillna("").str.strip().ne("").astype(int)
    t["signed_amount"] = np.where(t["type"] == "credit", t["amount"], -t["amount"])
    t = t.drop(columns=["k_symbol"]).sort_values(["account_id", "date", "trans_id"]).reset_index(drop=True)
    assert len(t) == raw_rows, "row count changed during cleaning"
    assert t["type"].notna().all()
    # Day-end balance: the bank's same-day ordering is unreliable and amounts are rounded to 0.1,
    # so pick, for each day, the recorded balance closest to previous day-end + that day's net.
    t["month"] = t["date"].dt.to_period("M").dt.to_timestamp()
    day = t.groupby(["account_id", "date"], sort=True).agg(net=("signed_amount", "sum"),
                                                          bals=("balance", list), n=("balance", "size")).reset_index()
    day_end, recon = [], []
    prev_acc, prev_end = None, 0.0
    for acc, net, bals, n in zip(day["account_id"], day["net"], day["bals"], day["n"]):
        if acc != prev_acc:
            prev_acc, prev_end = acc, 0.0
        target = prev_end + net
        best = min(bals, key=lambda b: abs(b - target))
        recon.append(abs(best - target) <= 0.15 * n + 0.01)
        day_end.append(best)
        prev_end = best
    day["day_end_balance"] = day_end
    day["reconciles"] = recon
    t = t.merge(day[["account_id", "date", "day_end_balance"]], on=["account_id", "date"])
    t.drop(columns=["month"]).to_parquet(PROC / "transactions.parquet", index=False)
    day["month"] = day["date"].dt.to_period("M").dt.to_timestamp()

    g = t.groupby(["account_id", "month"])
    credit = t[t["type"] == "credit"].groupby(["account_id", "month"])["amount"].sum()
    debit = t[t["type"] == "debit"].groupby(["account_id", "month"])["amount"].sum()
    m = pd.DataFrame({"inflow": credit, "outflow": debit}).fillna(0.0)
    m["net"] = m["inflow"] - m["outflow"]
    dg = day.groupby(["account_id", "month"])
    m["end_balance"] = dg["day_end_balance"].last()
    m["min_balance"] = dg["day_end_balance"].min()
    m["n_tx"] = g.size()
    m = m.reset_index()
    # Fill months with no transactions so every account has a contiguous monthly series.
    full = []
    for acc, d in m.groupby("account_id"):
        idx = pd.date_range(d["month"].min(), d["month"].max(), freq="MS")
        d = d.set_index("month").reindex(idx)
        d["account_id"] = acc
        d[["inflow", "outflow", "net", "n_tx"]] = d[["inflow", "outflow", "net", "n_tx"]].fillna(0)
        d["end_balance"] = d["end_balance"].ffill()
        d["min_balance"] = d["min_balance"].fillna(d["end_balance"])
        full.append(d.rename_axis("month").reset_index())
    m = pd.concat(full, ignore_index=True)
    m.to_parquet(PROC / "monthly.parquet", index=False)

    save_json("s1_clean.json", {
        "transactions": int(raw_rows),
        "accounts": int(t["account_id"].nunique()),
        "date_min": str(t["date"].min().date()),
        "date_max": str(t["date"].max().date()),
        "share_with_purpose_code": round(float(t["category"].notna().mean()), 4),
        "account_months": int(len(m)),
        "amount_rounding_step": round(float(np.median(np.diff(np.sort(t.loc[t["category"].eq("interest_credit"), "amount"].unique())))), 2),
        "days_reconciling_within_rounding": round(float(day["reconciles"].mean()), 4),
    })


if __name__ == "__main__":
    main()
