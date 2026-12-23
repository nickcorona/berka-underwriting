"""Step 6: turn the default score into lending decisions (cutoff, swap set, limits).

Uses only the out-of-fold scores saved by step 5: no loan is judged by a model that saw its outcome.
A good loan earns MARGIN per crown lent and a bad one loses LGD per crown lent, so lending pays while
    (1 - p) * MARGIN > p * LGD    which is    p < MARGIN / (MARGIN + LGD)
The cutoff is that break-even point. It comes from the assumptions, not from searching these outcomes.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PROC, RESULTS, SEED, save_json

# ---- Assumptions: none of these are in the data, change them here ----
LGD = 0.60          # share of the amount lent that is lost when a loan goes bad (exposure = full amount)
MARGIN = 0.10       # net earnings on a good loan over its life, per crown lent, after funding and servicing
LOSS_BUDGET = 0.05  # most expected loss allowed on a limit, as a share of one month's inflow
MAX_MONTHS = 3.0    # no limit above this many months of inflow, however good the score
LGD_TESTS = [0.40, 0.60, 0.80]
MARGIN_TESTS = [0.05, 0.10, 0.15]
# (the bands below need a cutoff between 5% and 30%)
# ----------------------------------------------------------------------

BANDS = ["A", "B", "C", "D", "E"]


def break_even(lgd=LGD, margin=MARGIN):
    return margin / (margin + lgd)


def band_edges(cutoff):
    return [0, 0.02, 0.05, cutoff, 0.30, 1]  # A to C are approved, D and E declined


def expected_profit(p, amount, lgd=LGD, margin=MARGIN):
    return amount * ((1 - p) * margin - p * lgd)


def realized_profit(bad, amount, lgd=LGD, margin=MARGIN):
    return amount * np.where(bad == 1, -lgd, margin)


def limit_months(default_rate, lgd=LGD):
    """Months of inflow to lend so that expected loss stays inside the budget, rounded down to a half."""
    return min(MAX_MONTHS, np.floor(2 * LOSS_BUDGET / (default_rate * lgd)) / 2)


def wilson(k, n, z=1.96):
    """95% interval for a default rate, usable when a band has only a few defaults."""
    mid, half = (k + z**2 / 2) / (n + z**2), z * np.sqrt(k * (n - k) / n + z**2 / 4) / (n + z**2)
    return mid - half, mid + half


def approve_same_number(baseline_score, n):
    """The n loans the baseline likes best, so both policies approve the same number."""
    return baseline_score.rank(method="first") <= n


def band_table(d, cutoff):
    rows = []
    for band, g in d.groupby(pd.cut(d["model"], band_edges(cutoff), labels=BANDS, right=False), observed=True):
        lo, hi = wilson(g["bad"].sum(), len(g))
        approved = band in "ABC"
        rate = max(g["model"].mean(), g["bad"].mean())  # the worse of predicted and observed
        months = limit_months(rate) if approved else 0.0
        limit = months * g["avg_inflow_12m"].mean()
        rows.append({
            "band": band, "score_from": g["model"].min(), "score_to": g["model"].max(), "loans": len(g), "defaults": int(g["bad"].sum()),
            "predicted": g["model"].mean(), "observed": g["bad"].mean(), "observed_low": lo, "observed_high": hi,
            "calibrated": bool(lo <= g["model"].mean() <= hi), "approved": approved,
            "expected_profit_per_100": 100 * expected_profit(g["model"], g["amount"]).sum() / g["amount"].sum(),
            "realized_profit_per_100": 100 * realized_profit(g["bad"], g["amount"]).sum() / g["amount"].sum(),
            "limit_months": months, "avg_monthly_inflow": g["avg_inflow_12m"].mean(), "avg_limit": limit,
            "limit_default_rate": rate, "expected_loss_per_account": rate * LGD * limit,
            "expected_loss_share_of_inflow": rate * LGD * months,
        })
    return rows


def policy(d, approved, profit):
    return {"approved": int(approved.sum()), "approval_rate": approved.mean(), "bad_rate": d["bad"][approved].mean(),
            "profit": profit[approved].sum()}


def chart(d, profit, cutoff):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#ffffff"); ax.set_facecolor("#ffffff")
    share = np.arange(len(d) + 1) / len(d) * 100
    n = int((d["model"] < cutoff).sum())
    for col, name, color, dx, dy in [("model", "Model", "#257de0", 2, 0.5), ("baseline", "Two-ratio baseline", "#f47230", -2, -0.5)]:
        run = np.append(0, profit.iloc[np.argsort(d[col], kind="stable")].cumsum()) / 1e6
        ax.plot(share, run, color=color, lw=2, label=name)
        ax.plot(share[n], run[n], "o", ms=9, color=color, mec="#ffffff", mew=2)
        ax.annotate(f"{name}: {run[n]:.1f}M", (share[n], run[n]), xytext=(share[n] + dx, run[n] + dy), ha="left" if dx > 0 else "right", va="center", color="#191919", fontsize=9)
    ax.axvline(share[n], color="#666666", lw=1, ls=":")
    ax.annotate(f"Approve everyone: {run[-1]:.1f}M", (100, run[-1]), xytext=(97.5, run[-1]), ha="right", va="center", color="#666666", fontsize=9)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("Share of loans approved, safest first (%)", color="#666666")
    ax.set_ylabel("Profit, million CZK", color="#666666")
    ax.set_title(f"Profit by how many loans are approved (dotted line: {100 * cutoff:.1f}% cutoff)", loc="left", fontsize=11, color="#191919")
    ax.set_xlim(0, 100); ax.set_ylim(run[-1] - 0.5); ax.grid(axis="y", color="#e7e7e7", lw=0.6); ax.tick_params(colors="#666666")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "s6_profit_curve.png", dpi=160, metadata={"Software": None})


def main():
    d = pd.read_parquet(PROC / "loan_scores.parquet")
    cutoff = break_even()
    profit = pd.Series(realized_profit(d["bad"], d["amount"]), index=d.index)
    model_ok = d["model"] < cutoff
    base_ok = approve_same_number(d["baseline"], model_ok.sum())
    swap_in, swap_out = model_ok & ~base_ok, base_ok & ~model_ok

    # How sure is the gain? Redraw the 682 loans 5,000 times, keeping each loan's two decisions fixed.
    gain = np.where(swap_in, profit, 0) - np.where(swap_out, profit, 0)
    draws = np.random.default_rng(SEED).integers(0, len(d), (5000, len(d)))
    low, high = np.percentile(gain[draws].sum(axis=1), [5, 95])

    finished = d["status"].isin(["A", "B"])  # loans whose full term has been seen
    by_profit = d.sort_values("model")
    best = profit[by_profit.index].cumsum()
    tests = []
    for lgd in LGD_TESTS:
        for margin in MARGIN_TESTS:
            c = break_even(lgd, margin)
            tests.append({"lgd": lgd, "margin": margin, "cutoff": c, "approval_rate": (d["model"] < c).mean(), "bad_rate": d["bad"][d["model"] < c].mean()})

    out = {
        "assumptions": {"lgd": LGD, "margin": MARGIN, "loss_budget": LOSS_BUDGET, "max_months": MAX_MONTHS},
        "cutoff": cutoff,
        "expected_defaults": d["model"].sum(), "actual_defaults": int(d["bad"].sum()),
        "bands": band_table(d, cutoff),
        "model": policy(d, model_ok, profit),
        "baseline_same_approvals": policy(d, base_ok, profit),
        "baseline_own_cutoff": policy(d, d["baseline"] < cutoff, profit),
        "approve_everyone": policy(d, d["bad"] >= 0, profit),
        "hindsight_best": {"cutoff": by_profit["model"][best.idxmax()], "profit": best.max()},
        "swap_in": {"loans": int(swap_in.sum()), "defaults": int(d["bad"][swap_in].sum()), "bad_rate": d["bad"][swap_in].mean()},
        "swap_out": {"loans": int(swap_out.sum()), "defaults": int(d["bad"][swap_out].sum()), "bad_rate": d["bad"][swap_out].mean()},
        "swap_gain": gain.sum(), "swap_gain_low90": low, "swap_gain_high90": high,
        "finished_loans": {"loans": int(finished.sum()), "bad_rate": d["bad"][finished].mean(), "bad_rate_approved": d["bad"][finished & model_ok].mean()},
        "loan_months_of_inflow_median": (d["amount"] / d["avg_inflow_12m"]).median(),
        "sensitivity": tests,
    }
    save_json("s6_decision.json", json.loads(json.dumps(out, default=float), parse_float=lambda x: round(float(x), 4)))
    chart(d, profit, cutoff)
    print("wrote results/s6_profit_curve.png")


if __name__ == "__main__":
    main()
