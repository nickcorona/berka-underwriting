"""Step 7: render README.md. Every number in the output is read from results/*.json or the labels file;
the only digits typed here are names (PKDD'99, the 1990s, 1998 status date, step numbers)."""
import pandas as pd
from common import LABELS, ROOT, load_json
from features import FEATURES

s1, s2, s3, s4, s5, s6 = (load_json(f) for f in ["s1_clean.json", "s2_classify.json", "s3_recurring.json",
                                              "s4_forecast.json", "s5_default.json", "s6_decision.json"])
pct = lambda x: f"{100 * x:.1f}%"
r2, t2 = s2["rules"], s2["transformer"]
sn, gb = s4["seasonal_naive"], s4["gradient_boosting"]
lb, gm = s5["baseline_logistic_2_ratios"], s5["gradient_boosting_all_features"]
shap_top = ", ".join(list(s5["shap_mean_abs_top8"])[:4])
fc_cut = 1 - gb["wape"] / sn["wape"]
full_w = "beats" if t2["accuracy_test"] > r2["accuracy_test"] else "does not beat"
hand_w = "beats" if t2["accuracy_hand_checked_200"] > r2["accuracy_hand_checked_200"] else "does not beat"
cmp_line = f"The transformer {full_w} the rules on the full test set and {hand_w} them on the balanced hand-checked sample:"
labels = pd.read_csv(LABELS / "hand_labels_200.csv").fillna("")
n_flagged = int((labels["check_note"] != "consistent with data dictionary").sum())
n_human = int(labels["nick_spot_check"].str.startswith("agreed").sum())
n_human_total = int((labels["nick_spot_check"] != "").sum())
wide = "slightly conservative (wider than nominal)" if gb["interval_coverage_80"] > 0.82 else ("close to nominal" if gb["interval_coverage_80"] >= 0.78 else "too narrow")

a6, mod, base, own, every = s6["assumptions"], s6["model"], s6["baseline_same_approvals"], s6["baseline_own_cutoff"], s6["approve_everyone"]
sin, sout, fin = s6["swap_in"], s6["swap_out"], s6["finished_loans"]
mil = lambda x: f"{x / 1e6:.1f}M"
months = lambda x: f"{x:g} month" + ("" if x == 1 else "s")
band_rows = "\n".join(
    f"| {b['band']} | {pct(b['score_from'])} to {pct(b['score_to'])} | {b['loans']} | {pct(b['predicted'])} | {pct(b['observed'])} ({pct(b['observed_low'])} to {pct(b['observed_high'])}) "
    f"| {b['expected_profit_per_100']:+.1f} | {b['realized_profit_per_100']:+.1f} | {'approve' if b['approved'] else 'decline'} |" for b in s6["bands"])
limit_rows = "\n".join(
    f"| {b['band']} | {pct(b['limit_default_rate'])} | {months(b['limit_months'])} | {b['avg_limit']:,.0f} | {b['expected_loss_per_account']:,.0f} | {pct(b['expected_loss_share_of_inflow'])} |"
    for b in s6["bands"] if b["approved"])
margins = sorted({t["margin"] for t in s6["sensitivity"]})
cell = lambda t: f"{pct(t['cutoff'])} (approve {pct(t['approval_rate'])}, bad {pct(t['bad_rate'])})"
sens_rows = "\n".join(f"| {pct(l)} | " + " | ".join(cell(t) for t in s6["sensitivity"] if t["lgd"] == l) + " |" for l in sorted({t["lgd"] for t in s6["sensitivity"]}))
n_cal = sum(b["calibrated"] for b in s6["bands"])
last_ok = [b for b in s6["bands"] if b["approved"]][-1]

md = f"""# Cash-flow underwriting on bank transactions (Berka, PKDD'99)

A small, reproducible version of a cash-flow underwriting pipeline: turn raw bank transactions into a
view of an account's health, then use it to predict loan default. Built as a learning project to work
on the problems a small-business lender faces (transaction classification, recurring flows, revenue
forecasting, default risk, and what to do with the score) on the only public dataset with real transactions and loan outcomes.

`make all` downloads the data (checksummed), runs every step and regenerates this file. `make test`
runs the leakage guard and the decision checks.

## Data
{s1['transactions']:,} transactions on {s1['accounts']:,} accounts, {s1['date_min']} to {s1['date_max']}, plus
{s5['loans']} loans with outcomes. The bank's purpose code is present on {pct(s1['share_with_purpose_code'])} of
transactions. Same-day ordering in the raw file is unreliable and amounts are rounded to {s1['amount_rounding_step']}, so day-end
balances are rebuilt by chaining: {pct(s1['days_reconciling_within_rounding'])} of account-days reconcile within rounding.

## Results

| Step | Method | Result |
|---|---|---|
| 1. Clean + monthly cash flow | English codes, day-end balances, contiguous monthly series | {s1['account_months']:,} account-months |
| 2. Transaction category ({len(r2['per_class_f1'])} classes) | Rules baseline | accuracy {pct(r2['accuracy_test'])}, macro F1 {r2['macro_f1_test']:.2f}; hand-checked {s2['hand_checked_rows']}: {pct(r2['accuracy_hand_checked_200'])} |
| | Small transformer (field tokens, {s2['transformer_layers']} layers) | accuracy {pct(t2['accuracy_test'])}, macro F1 {t2['macro_f1_test']:.2f}; hand-checked {s2['hand_checked_rows']}: {pct(t2['accuracy_hand_checked_200'])} |
| 3. Recurring flows | Counterparty series: cadence, amount and day stability | outflows: precision {s3['outflow_precision_vs_standing_orders']:.3f}, recall {s3['outflow_recall_vs_standing_orders']:.3f} vs standing orders (base rate {s3['outflow_base_rate_standing_orders']:.3f}); pension inflows recall {s3['inflow_recall_on_pension_series']:.3f} |
| 4. Next-month inflow forecast | Seasonal naive (same month last year) | WAPE {sn['wape']:.3f}; {int(round(100 * s4['interval_level']))}% interval coverage {pct(sn['interval_coverage_80'])} |
| | Gradient boosting, quantile intervals | WAPE {gb['wape']:.3f}; {int(round(100 * s4['interval_level']))}% interval coverage {pct(gb['interval_coverage_80'])} |
| 5. Loan default ({s5['loans']} loans, bad rate {pct(s5['bad_rate'])}) | Logistic on 2 ratios | AUC {lb['auc_mean']:.3f} (sd {lb['auc_std']:.3f}), Brier {lb['brier']:.3f} |
| | Gradient boosting, {len(FEATURES)} pre-loan features | AUC {gm['auc_mean']:.3f} (sd {gm['auc_std']:.3f}), Brier {gm['brier']:.3f} (base-rate Brier {gm['brier_climatology']:.3f}) |

Forecasts: {s4['origins']} rolling origins ({s4['first_origin']} to {s4['last_origin']}), {s4['forecasts']:,} account-month forecasts,
each model refit on data before its origin. Default model: {s5['cv']} CV, out-of-fold predictions for
calibration (table in `results/s5_default.json`); top SHAP drivers: {shap_top}.

## From score to decision
A score is not a decision. This step turns it into a cutoff and a limit, using only out-of-fold scores
(no loan is judged by a model that saw its outcome). The data has no interest rate, recovery or cost on it,
so these are assumptions, set in one block at the top of `src/s6_decision.py`:

- Loss given default: {pct(a6['lgd'])} of the amount lent. Exposure is the full amount, the cautious choice.
- Margin: a good loan earns {pct(a6['margin'])} of the amount lent over its life, after funding and servicing.

**Cutoff.** Lending pays while (1 - p) x margin > p x loss given default, so the break-even chance of default is
margin / (margin + loss given default) = **{pct(s6['cutoff'])}**. Approve below it, decline above it.

| Band | Score (chance of default) | Loans | Predicted | Observed (95% interval) | Expected profit per 100 lent | Realized | Decision |
|---|---|---|---|---|---|---|---|
{band_rows}

Calibration matters here because the cutoff uses the probability itself, not just the ranking. Predicted sits inside the
observed interval in {n_cal} of {len(s6['bands'])} bands, and the scores add up to {s6['expected_defaults']:.0f} defaults against {s6['actual_defaults']} actual.

**Result against the two-ratio baseline**

| Policy | Approved | Bad rate among approved | Profit (CZK) |
|---|---|---|---|
| Model, {pct(s6['cutoff'])} cutoff | {pct(mod['approval_rate'])} | {pct(mod['bad_rate'])} | {mil(mod['profit'])} |
| Baseline, same number approved | {pct(base['approval_rate'])} | {pct(base['bad_rate'])} | {mil(base['profit'])} |
| Baseline, same {pct(s6['cutoff'])} cutoff | {pct(own['approval_rate'])} | {pct(own['bad_rate'])} | {mil(own['profit'])} |
| Approve everyone | {pct(every['approval_rate'])} | {pct(every['bad_rate'])} | {mil(every['profit'])} |

**Swap set** (both policies approving {mod['approved']} loans)

| | Loans | Defaults | Default rate |
|---|---|---|---|
| Model approves, baseline declines | {sin['loans']} | {sin['defaults']} | {pct(sin['bad_rate'])} |
| Baseline approves, model declines | {sout['loans']} | {sout['defaults']} | {pct(sout['bad_rate'])} |

The swap is worth {mil(s6['swap_gain'])} CZK (90% bootstrap interval {mil(s6['swap_gain_low90'])} to {mil(s6['swap_gain_high90'])}).

![Profit by share of loans approved](results/s6_profit_curve.png)

The baseline is ahead at low approval rates because the loans it ranks safest are larger, not because fewer of them default.

**How the cutoff moves with the assumptions**

| Loss given default | {" | ".join(f"Margin {pct(m)}" for m in margins)} |
|---|{"---|" * len(margins)}
{sens_rows}

**Limit.** Lend a number of months of average inflow, set so expected loss (default rate x loss given default x limit)
stays within {pct(a6['loss_budget'])} of one month's inflow, rounded down to half a month and never above {months(a6['max_months'])}. The default rate
used is the worse of predicted and observed in the band.

| Band | Default rate used | Limit, months of inflow | Average limit (CZK) | Expected loss per account (CZK) | Expected loss, share of a month's inflow |
|---|---|---|---|---|---|
{limit_rows}

This is a starting limit for a card or credit line. The loans in the data are term loans with a median size of
{s6['loan_months_of_inflow_median']:.1f} months of inflow, so default rates at these smaller limits are assumed to be no worse, not observed.
Average inflow counts months before the account opened as zero, which keeps limits low for new accounts.

**What this data can't tell you.** Every loan here was approved by the bank, so there is no outcome for anyone it declined.
The swap set compares two policies inside that approved group; it says nothing about applicants the bank turned away. Live, I would:

1. Run in shadow mode first: score every application, let the current policy decide, and compare.
2. Move a share of applications to the new cutoff as the challenger, with the current policy as champion, and compare
   approval rate, bad rate and profit on the same months.
3. Approve a small random slice just below the bar at a low limit. Those outcomes are the only way to learn whether the
   cutoff is too tight, and the losses on that slice are the price of finding out.

## What the results say
- {cmp_line}
  insurance and loan payments look like household bills on every field a single transaction carries
  (insurance F1 {t2['per_class_f1']['insurance']:.2f}). Telling them apart needs counterparty history, which is what step 3 provides.
- Recurring outflows are almost all standing orders here, so the detector's job is mostly to reject the
  irregular remainder; the base rate is the bar to beat, not zero.
- Gradient boosting cuts forecast error (WAPE) by {pct(fc_cut)} against the seasonal baseline; its {int(round(100 * s4['interval_level']))}% intervals are
  {wide}.
- Pre-loan liquidity (minimum balance, negative-balance days, inflow volatility) carries most of the
  default signal, as a credit officer would expect.
- Band {last_ok['band']} is the thin one: it earned {last_ok['realized_profit_per_100']:.1f} per 100 lent against {last_ok['expected_profit_per_100']:.1f} expected. With hindsight the best cutoff was
  {pct(s6['hindsight_best']['cutoff'])}, worth {mil(s6['hindsight_best']['profit'])} instead of {mil(mod['profit'])}. The break-even cutoff is kept because picking the best one on the same
  loans would be fitting to noise.

## Limitations
- Small n: {s5['loans']} loans and {round(s5['loans'] * s5['bad_rate'])} defaults; AUC moves by about {gm['auc_std']:.2f} across folds.
- 1990s Czech retail accounts, not modern small-business accounts: no merchant or storefront data,
  personal inflows (salary, pension) stand in for revenue.
- Loan status for running loans (C/D) is observed at the data end date ({s1['date_max']}), so some "good" loans may still go bad.
  On the {fin['loans']} loans whose term is over, the bad rate is {pct(fin['bad_rate'])}, and {pct(fin['bad_rate_approved'])} among those the cutoff approves.
- The decision step has no real prices or recoveries behind it; the cutoff is only as good as the margin and loss assumptions.
- The {s2['hand_checked_rows']} hand-checked labels were reviewed against the data dictionary, then checked by a person
  ({n_human} of {n_human_total} agreed with; {n_flagged} flagged as ambiguous). The labels are the bank's own purpose codes and the
  checker is not a bank analyst; see `data/labels/hand_labels_200.csv`.
- The transformer's numbers shift by a fraction of a point between machines; the rest of the build is stable to rounding.
- District statistics are left out of the default model because they were measured after many loan dates.

## Layout
`src/s1_clean.py` ... `src/s6_decision.py` (one per step), `src/features.py` (pre-loan features),
`tests/test_no_leakage.py` (fails if any feature reads data on or after the loan date), `tests/test_decision.py` (cutoff, bands, swap set and limits), `results/` (all metrics).
"""
(ROOT / "README.md").write_text(md)
print("wrote README.md")
