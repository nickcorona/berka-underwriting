# Cash-flow underwriting on bank transactions (Berka, PKDD'99)

A small, reproducible version of a cash-flow underwriting pipeline: turn raw bank transactions into a
view of an account's health, then use it to predict loan default. Built as a learning project to work
on the problems a small-business lender faces (transaction classification, recurring flows, revenue
forecasting, default risk) on the only public dataset with real transactions and loan outcomes.

`make all` downloads the data (checksummed), runs every step and regenerates this file. `make test`
runs the leakage guard.

## Data
1,056,320 transactions on 4,500 accounts, 1993-01-01 to 1998-12-31, plus
682 loans with outcomes. The bank's purpose code is present on 49.3% of
transactions. Same-day ordering in the raw file is unreliable and amounts are rounded to 0.1, so day-end
balances are rebuilt by chaining: 100.0% of account-days reconcile within rounding.

## Results

| Step | Method | Result |
|---|---|---|
| 1. Clean + monthly cash flow | English codes, day-end balances, contiguous monthly series | 185,326 account-months |
| 2. Transaction category (8 classes) | Rules baseline | accuracy 91.0%, macro F1 0.76; hand-checked 200: 83.5% |
| | Small transformer (field tokens, 2 layers) | accuracy 93.1%, macro F1 0.79; hand-checked 200: 78.5% |
| 3. Recurring flows | Counterparty series: cadence, amount and day stability | outflows: precision 1.000, recall 0.991 vs standing orders (base rate 0.858); pension inflows recall 1.000 |
| 4. Next-month inflow forecast | Seasonal naive (same month last year) | WAPE 0.424; 80% interval coverage 79.9% |
| | Gradient boosting, quantile intervals | WAPE 0.292; 80% interval coverage 84.4% |
| 5. Loan default (682 loans, bad rate 11.1%) | Logistic on 2 ratios | AUC 0.822 (sd 0.041), Brier 0.082 |
| | Gradient boosting, 15 pre-loan features | AUC 0.894 (sd 0.038), Brier 0.056 (base-rate Brier 0.099) |

Forecasts: 12 rolling origins (1998-01-01 to 1998-12-01), 48,878 account-month forecasts,
each model refit on data before its origin. Default model: 10x repeated stratified 5-fold CV, out-of-fold predictions for
calibration (table in `results/s5_default.json`); top SHAP drivers: min_balance_12m, cv_inflow_12m, avg_net_12m, share_days_negative.

## What the results say
- The transformer beats the rules on the full test set and does not beat them on the balanced hand-checked sample:
  insurance and loan payments look like household bills on every field a single transaction carries
  (insurance F1 0.06). Telling them apart needs counterparty history, which is what step 3 provides.
- Recurring outflows are almost all standing orders here, so the detector's job is mostly to reject the
  irregular remainder; the base rate is the bar to beat, not zero.
- Gradient boosting cuts forecast error (WAPE) by 31.1% against the seasonal baseline; its 80% intervals are
  slightly conservative (wider than nominal).
- Pre-loan liquidity (minimum balance, negative-balance days, inflow volatility) carries most of the
  default signal, as a credit officer would expect.

## Limitations
- Small n: 682 loans and 76 defaults; AUC moves by about 0.04 across folds.
- 1990s Czech retail accounts, not modern small-business accounts: no merchant or storefront data,
  personal inflows (salary, pension) stand in for revenue.
- Loan status for running loans (C/D) is observed at the data end date (1998-12-31), so some "good" loans may still go bad.
- The 200 hand-checked labels were reviewed against the data dictionary, then checked by a person
  (200 of 200 agreed with; 5 flagged as ambiguous). The labels are the bank's own purpose codes and the
  checker is not a bank analyst; see `data/labels/hand_labels_200.csv`.
- District statistics are left out of the default model because they were measured after many loan dates.

## Layout
`src/s1_clean.py` ... `src/s5_default.py` (one per step), `src/features.py` (pre-loan features),
`tests/test_no_leakage.py` (fails if any feature reads data on or after the loan date), `results/` (all metrics).
