"""Step 4: next-month inflow ("revenue") forecast per account.

Rolling-origin backtest: for each target month in 1998, models see only data before that month.
Seasonal baseline: same month last year, with an 80% interval from that baseline's past residuals.
Gradient boosting: one global model on lags 1-12, rolling means and month of year; 80% interval from
10th/90th percentile quantile models. Metrics: WAPE, MAE, interval coverage and width.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from common import PROC, SEED, save_json

LEVEL = 0.8  # central prediction interval
ORIGINS = pd.date_range("1998-01-01", "1998-12-01", freq="MS")
LAGS = range(1, 13)


def make_panel():
    m = pd.read_parquet(PROC / "monthly.parquet", columns=["account_id", "month", "inflow"])
    m = m.sort_values(["account_id", "month"])
    g = m.groupby("account_id")["inflow"]
    for k in LAGS:
        m[f"lag{k}"] = g.shift(k)
    m["mean3"] = m[["lag1", "lag2", "lag3"]].mean(axis=1)
    m["mean12"] = m[[f"lag{k}" for k in LAGS]].mean(axis=1)
    m["moy"] = m["month"].dt.month
    return m.dropna(subset=[f"lag{k}" for k in LAGS])


def main():
    p = make_panel()
    feats = [f"lag{k}" for k in LAGS] + ["mean3", "mean12", "moy"]
    rows = []
    for origin in ORIGINS:
        train = p[p["month"] < origin]
        test = p[p["month"] == origin]
        # Seasonal naive + interval from its own historical residuals (train period only).
        resid = (train["inflow"] - train["lag12"]).values
        lo_q, hi_q = np.quantile(resid, [0.1, 0.9])
        sn = test["lag12"].values
        fits = {}
        for name, kw in {"mid": {"loss": "absolute_error"}, "lo": {"loss": "quantile", "quantile": 0.1},
                         "hi": {"loss": "quantile", "quantile": 0.9}}.items():
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=SEED, **kw)
            fits[name] = mdl.fit(train[feats], train["inflow"]).predict(test[feats])
        rows.append(pd.DataFrame({"origin": origin, "account_id": test["account_id"].values, "y": test["inflow"].values,
                                  "sn": sn, "sn_lo": np.maximum(sn + lo_q, 0), "sn_hi": sn + hi_q,
                                  "gb": fits["mid"], "gb_lo": np.minimum(fits["lo"], fits["mid"]),
                                  "gb_hi": np.maximum(fits["hi"], fits["mid"])}))
    r = pd.concat(rows, ignore_index=True)
    r.to_parquet(PROC / "forecast_backtest.parquet", index=False)

    def summary(pred, lo, hi):
        e = (r["y"] - r[pred]).abs()
        return {"wape": round(float(e.sum() / r["y"].sum()), 4), "mae": round(float(e.mean()), 1),
                "interval_coverage_80": round(float(((r["y"] >= r[lo]) & (r["y"] <= r[hi])).mean()), 4),
                "interval_mean_width": round(float((r[hi] - r[lo]).mean()), 1)}

    save_json("s4_forecast.json", {
        "origins": len(ORIGINS), "first_origin": str(ORIGINS[0].date()), "last_origin": str(ORIGINS[-1].date()),
        "accounts_per_origin_mean": round(float(r.groupby("origin").size().mean()), 1),
        "interval_level": LEVEL, "forecasts": int(len(r)), "mean_monthly_inflow": round(float(r["y"].mean()), 1),
        "seasonal_naive": summary("sn", "sn_lo", "sn_hi"),
        "gradient_boosting": summary("gb", "gb_lo", "gb_hi"),
    })


if __name__ == "__main__":
    main()
