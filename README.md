# Cash-flow underwriting on bank transactions (Berka, PKDD'99)

A small, reproducible version of a cash-flow underwriting pipeline: turn raw bank transactions into a
view of an account's health, then use it to predict loan default. Built as a learning project to work
on the problems a small-business lender faces (transaction classification, recurring flows, revenue
forecasting, default risk, and what to do with the score) on the only public dataset with real transactions and loan outcomes.

`make all` downloads the data (checksummed), runs every step and regenerates this file. `make test`
runs the leakage guard and the decision checks.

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
| | Gradient boosting, 15 pre-loan features | AUC 0.895 (sd 0.038), Brier 0.056 (base-rate Brier 0.099) |

Forecasts: 12 rolling origins (1998-01-01 to 1998-12-01), 48,878 account-month forecasts,
each model refit on data before its origin. Default model: 10x repeated stratified 5-fold CV, out-of-fold predictions for
calibration (table in `results/s5_default.json`); top SHAP drivers: min_balance_12m, cv_inflow_12m, avg_net_12m, share_days_negative.

## From score to decision
A score is not a decision. This step turns it into a cutoff and a limit, using only out-of-fold scores
(no loan is judged by a model that saw its outcome). The data has no interest rate, recovery or cost on it,
so these are assumptions, set in one block at the top of `src/s6_decision.py`:

- Loss given default: 60.0% of the amount lent. Exposure is the full amount, the cautious choice.
- Margin: a good loan earns 10.0% of the amount lent over its life, after funding and servicing.

**Cutoff.** Lending pays while (1 - p) x margin > p x loss given default, so the break-even chance of default is
margin / (margin + loss given default) = **14.3%**. Approve below it, decline above it.

| Band | Score (chance of default) | Loans | Predicted | Observed (95% interval) | Expected profit per 100 lent | Realized | Decision |
|---|---|---|---|---|---|---|---|
| A | 0.7% to 2.0% | 239 | 1.3% | 0.8% (0.2% to 3.0%) | +9.0 | +9.4 | approve |
| B | 2.0% to 5.0% | 198 | 3.3% | 3.5% (1.7% to 7.1%) | +7.8 | +7.1 | approve |
| C | 5.0% to 14.2% | 137 | 8.2% | 10.9% (6.8% to 17.3%) | +4.1 | +1.7 | approve |
| D | 14.3% to 29.3% | 43 | 19.5% | 27.9% (16.8% to 42.7%) | -3.4 | -12.0 | decline |
| E | 31.1% to 98.5% | 65 | 66.0% | 61.5% (49.4% to 72.4%) | -35.6 | -31.3 | decline |

Calibration matters here because the cutoff uses the probability itself, not just the ranking. Predicted sits inside the
observed interval in 5 of 5 bands, and the scores add up to 72 defaults against 76 actual.

**Result against the two-ratio baseline**

| Policy | Approved | Bad rate among approved | Profit (CZK) |
|---|---|---|---|
| Model, 14.3% cutoff | 84.2% | 4.2% | 5.0M |
| Baseline, same number approved | 84.2% | 6.3% | 3.2M |
| Baseline, same 14.3% cutoff | 51.8% | 3.7% | 3.1M |
| Approve everyone | 100.0% | 11.1% | -0.6M |

**Swap set** (both policies approving 574 loans)

| | Loans | Defaults | Default rate |
|---|---|---|---|
| Model approves, baseline declines | 46 | 3 | 6.5% |
| Baseline approves, model declines | 46 | 15 | 32.6% |

The swap is worth 1.7M CZK (90% bootstrap interval 0.7M to 2.8M).

![Profit by share of loans approved](results/s6_profit_curve.png)

The baseline is ahead at low approval rates because the loans it ranks safest are larger, not because fewer of them default.

**How the cutoff moves with the assumptions**

| Loss given default | Margin 5.0% | Margin 10.0% | Margin 15.0% |
|---|---|---|---|
| 40.0% | 11.1% (approve 80.8%, bad 3.1%) | 20.0% (approve 87.5%, bad 5.0%) | 27.3% (approve 90.2%, bad 5.7%) |
| 60.0% | 7.7% (approve 73.9%, bad 2.6%) | 14.3% (approve 84.2%, bad 4.2%) | 20.0% (approve 87.5%, bad 5.0%) |
| 80.0% | 5.9% (approve 68.3%, bad 2.1%) | 11.1% (approve 80.8%, bad 3.1%) | 15.8% (approve 85.5%, bad 4.3%) |

**Limit.** Lend a number of months of average inflow, set so expected loss (default rate x loss given default x limit)
stays within 5.0% of one month's inflow, rounded down to half a month and never above 3 months. The default rate
used is the worse of predicted and observed in the band.

| Band | Default rate used | Limit, months of inflow | Average limit (CZK) | Expected loss per account (CZK) | Expected loss, share of a month's inflow |
|---|---|---|---|---|---|
| A | 1.3% | 3 months | 83,976 | 635 | 2.3% |
| B | 3.5% | 2 months | 43,973 | 933 | 4.2% |
| C | 10.9% | 0.5 months | 11,835 | 777 | 3.3% |

This is a starting limit for a card or credit line. The loans in the data are term loans with a median size of
6.2 months of inflow, so default rates at these smaller limits are assumed to be no worse, not observed.
Average inflow counts months before the account opened as zero, which keeps limits low for new accounts.

**What this data can't tell you.** Every loan here was approved by the bank, so there is no outcome for anyone it declined.
The swap set compares two policies inside that approved group; it says nothing about applicants the bank turned away. Live, I would:

1. Run in shadow mode first: score every application, let the current policy decide, and compare.
2. Move a share of applications to the new cutoff as the challenger, with the current policy as champion, and compare
   approval rate, bad rate and profit on the same months.
3. Approve a small random slice just below the bar at a low limit. Those outcomes are the only way to learn whether the
   cutoff is too tight, and the losses on that slice are the price of finding out.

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
- Band C is the thin one: it earned 1.7 per 100 lent against 4.1 expected. With hindsight the best cutoff was
  9.7%, worth 5.6M instead of 5.0M. The break-even cutoff is kept because picking the best one on the same
  loans would be fitting to noise.

## Limitations
- Small n: 682 loans and 76 defaults; AUC moves by about 0.04 across folds.
- 1990s Czech retail accounts, not modern small-business accounts: no merchant or storefront data,
  personal inflows (salary, pension) stand in for revenue.
- Loan status for running loans (C/D) is observed at the data end date (1998-12-31), so some "good" loans may still go bad.
  On the 234 loans whose term is over, the bad rate is 13.2%, and 5.2% among those the cutoff approves.
- The decision step has no real prices or recoveries behind it; the cutoff is only as good as the margin and loss assumptions.
- The 200 hand-checked labels were reviewed against the data dictionary, then checked by a person
  (200 of 200 agreed with; 5 flagged as ambiguous). The labels are the bank's own purpose codes and the
  checker is not a bank analyst; see `data/labels/hand_labels_200.csv`.
- The transformer's numbers shift by a fraction of a point between machines; the rest of the build is stable to rounding.
- District statistics are left out of the default model because they were measured after many loan dates.

## Layout
`src/s1_clean.py` ... `src/s6_decision.py` (one per step), `src/features.py` (pre-loan features),
`tests/test_no_leakage.py` (fails if any feature reads data on or after the loan date), `tests/test_decision.py` (cutoff, bands, swap set and limits), `results/` (all metrics).
