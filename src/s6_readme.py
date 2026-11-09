"""Step 6: render README.md. Every number in the output is read from results/*.json or the labels file;
the only digits typed here are names (PKDD'99, the 1990s, 1998 status date, step numbers)."""
import pandas as pd
from common import LABELS, ROOT, load_json
from features import FEATURES

s1, s2, s3, s4, s5 = (load_json(f) for f in ["s1_clean.json", "s2_classify.json", "s3_recurring.json",
                                              "s4_forecast.json", "s5_default.json"])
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

md = f"""# Cash-flow underwriting on bank transactions (Berka, PKDD'99)

A small, reproducible version of a cash-flow underwriting pipeline: turn raw bank transactions into a
view of an account's health, then use it to predict loan default. Built as a learning project to work
on the problems a small-business lender faces (transaction classification, recurring flows, revenue
forecasting, default risk) on the only public dataset with real transactions and loan outcomes.

`make all` downloads the data (checksummed), runs every step and regenerates this file. `make test`
runs the leakage guard.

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

## Limitations
- Small n: {s5['loans']} loans and {round(s5['loans'] * s5['bad_rate'])} defaults; AUC moves by about {gm['auc_std']:.2f} across folds.
- 1990s Czech retail accounts, not modern small-business accounts: no merchant or storefront data,
  personal inflows (salary, pension) stand in for revenue.
- Loan status for running loans (C/D) is observed at the data end date ({s1['date_max']}), so some "good" loans may still go bad.
- The {s2['hand_checked_rows']} hand-checked labels were reviewed against the data dictionary, then checked by a person
  ({n_human} of {n_human_total} agreed with; {n_flagged} flagged as ambiguous). The labels are the bank's own purpose codes and the
  checker is not a bank analyst; see `data/labels/hand_labels_200.csv`.
- District statistics are left out of the default model because they were measured after many loan dates.

## Layout
`src/s1_clean.py` ... `src/s5_default.py` (one per step), `src/features.py` (pre-loan features),
`tests/test_no_leakage.py` (fails if any feature reads data on or after the loan date), `results/` (all metrics).
"""
(ROOT / "README.md").write_text(md)
print("wrote README.md")
