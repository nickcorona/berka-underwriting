"""One-off: draw the 200-row hand-check sample (25 per class) from the step-2 test accounts.
Run once; the checked file in data/labels/ is the frozen artifact. Re-running overwrites it."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
from common import LABELS, PROC, SEED

t = pd.read_parquet(PROC / "transactions.parquet")
t["label"] = t["category"].fillna("uncoded")
rng = np.random.default_rng(SEED)
accounts = t["account_id"].unique()
test_acc = set(rng.choice(accounts, size=len(accounts) // 5, replace=False))
test = t[t["account_id"].isin(test_acc)]
parts = [g.sample(25, random_state=SEED) for _, g in test.groupby("label")]
s = pd.concat(parts)[["trans_id", "account_id", "date", "type", "operation", "amount", "balance", "bank", "has_partner", "label"]]
s = s.rename(columns={"label": "bank_label"}).sort_values(["bank_label", "trans_id"])
LABELS.mkdir(parents=True, exist_ok=True)
s.to_csv(LABELS / "hand_labels_200_unchecked.csv (then reviewed into hand_labels_200.csv)", index=False)
print(len(s))
