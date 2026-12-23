# Status (2026-12-23)
Steps 1 to 6 are done. Step 6 turns the default score into a cutoff, swap set and limits. 9 tests pass; a full build from nothing takes about 3 minutes.

## Open
- A rebuild on Windows moves the transformer by a rounding (93.0% / 79.0% against the published 93.1% / 78.5%). The committed step 2 and 4 results are kept so the published numbers stay put.
- Margin and loss given default are assumptions; the data has no pricing or recoveries.
- A time-based split (train on earlier years, test on the next) was only checked by hand: AUC 0.79 on 1996 loans, 0.95 on 1997.
- Checked by hand, not in the build: approved accounts spending more than they take in go bad 2% of the time (3 of 169) against 5% for the rest (21 of 405). A live test at a 10% model share needs about 900 applications on the model's side to show the profit gap (80% power, one-sided 5%).

## Next step
Add the time-based split to step 5 so that check is part of the build.

## Read first
README "From score to decision", then the assumptions block in `src/s6_decision.py`. On Windows, run `make all PY=<path to python>` from Git Bash.
