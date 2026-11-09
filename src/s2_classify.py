"""Step 2: transaction category classifier.

Target: the bank's purpose code for each transaction (insurance, statement_fee, interest_credit,
penalty_interest, household, pension, loan_payment) or "uncoded" where the bank left it blank.
Split by account (no account in both train and test). Compares a hand-written rules baseline with a
small transformer that reads each transaction as a short sequence of field tokens.
Accuracy is reported on the full test split and on 200 hand-checked test rows (data/labels/).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from common import LABELS, PROC, SEED, save_json

CLASSES = ["uncoded", "household", "insurance", "loan_payment", "pension", "interest_credit",
           "penalty_interest", "statement_fee"]
FIELDS = ["type", "operation", "bank", "has_partner", "amt_bin", "day", "round100", "fee_amt", "has_cents"]
N_LAYERS = 2
torch.manual_seed(SEED)
np.random.seed(SEED)


def featurize(t, amt_edges):
    f = pd.DataFrame(index=t.index)
    f["type"] = t["type"]
    f["operation"] = t["operation"]
    f["bank"] = t["bank"].replace("", "none")
    f["has_partner"] = t["has_partner"].astype(str)
    f["amt_bin"] = np.searchsorted(amt_edges, t["amount"].values).astype(str)
    d = t["date"].dt.day
    f["day"] = np.where(t["date"].dt.is_month_end, "eom", d.astype(str))
    f["round100"] = (t["amount"] % 100 == 0).astype(str)
    f["fee_amt"] = t["amount"].isin([14.6, 30.0, 100.0]).astype(str)
    f["has_cents"] = (t["amount"] % 1 != 0).astype(str)
    return f


def rules(t):
    """Baseline written from the data dictionary and a look at training rows only."""
    out = np.full(len(t), "uncoded", dtype=object)
    credit, debit = t["type"].eq("credit").values, t["type"].eq("debit").values
    op, amt, eom = t["operation"].values, t["amount"].values, (t["date"].dt.day >= 28).values
    partner = t["has_partner"].eq(1).values
    out[credit & (op == "none")] = "interest_credit"
    out[credit & (op == "transfer_in") & (amt >= 4000) & (amt <= 7000)] = "pension"
    fee = debit & (op == "cash_withdrawal") & eom & ~partner
    out[fee & (amt <= 350)] = "penalty_interest"
    out[fee & np.isin(amt, [14.6, 30.0, 100.0])] = "statement_fee"
    out[debit & (op == "transfer_out") & partner] = "household"
    out[debit & (op == "transfer_out") & partner & (t["date"].dt.day.values == 12)] = "loan_payment"
    return out


class TinyTransformer(torch.nn.Module):
    def __init__(self, vocab_sizes, n_classes, d=32):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(v, d) for v in vocab_sizes])
        self.pos = torch.nn.Parameter(torch.randn(len(vocab_sizes) + 1, d) * 0.02)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d))
        layer = torch.nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.head = torch.nn.Linear(d, n_classes)

    def forward(self, x):
        tok = torch.stack([e(x[:, i]) for i, e in enumerate(self.emb)], dim=1)
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1) + self.pos
        return self.head(self.enc(tok)[:, 0])


def main():
    t = pd.read_parquet(PROC / "transactions.parquet", columns=["trans_id", "account_id", "date", "type", "operation",
                                                               "amount", "bank", "has_partner", "category"])
    t["label"] = t["category"].fillna("uncoded")
    accounts = t["account_id"].unique()
    rng = np.random.default_rng(SEED)
    test_acc = set(rng.choice(accounts, size=len(accounts) // 5, replace=False))
    is_test = t["account_id"].isin(test_acc).values
    train, test = t[~is_test], t[is_test]
    amt_edges = np.quantile(train["amount"], np.linspace(0, 1, 33)[1:-1])

    ftr, fte = featurize(train, amt_edges), featurize(test, amt_edges)
    vocabs = [{v: i + 1 for i, v in enumerate(sorted(ftr[c].unique()))} for c in FIELDS]  # 0 = unseen
    enc = lambda f: np.stack([f[c].map(vb).fillna(0).astype(int).values for c, vb in zip(FIELDS, vocabs)], axis=1)
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    Xtr, ytr = enc(ftr), train["label"].map(cls_idx).values
    Xte, yte = enc(fte), test["label"].map(cls_idx).values

    # Train on a stratified-ish sample to stay inside the time budget.
    sample = rng.choice(len(Xtr), size=min(200_000, len(Xtr)), replace=False)
    Xs, ys = torch.tensor(Xtr[sample]), torch.tensor(ytr[sample])
    model = TinyTransformer([len(v) + 1 for v in vocabs], len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for epoch in range(3):
        perm = torch.randperm(len(Xs))
        for i in range(0, len(Xs), 1024):
            idx = perm[i:i + 1024]
            loss = torch.nn.functional.cross_entropy(model(Xs[idx]), ys[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred_tf = np.concatenate([model(torch.tensor(Xte[i:i + 8192])).argmax(1).numpy() for i in range(0, len(Xte), 8192)])
    pred_rules = np.array([cls_idx[c] for c in rules(test)])

    hand = pd.read_csv(LABELS / "hand_labels_200.csv")
    hmask = test["trans_id"].isin(hand["trans_id"]).values
    hand_y = test.loc[hmask, "trans_id"].map(hand.set_index("trans_id")["checked_label"]).map(cls_idx).values

    def scores(pred):
        return {
            "accuracy_test": round(accuracy_score(yte, pred), 4),
            "macro_f1_test": round(f1_score(yte, pred, average="macro"), 4),
            "accuracy_hand_checked_200": round(accuracy_score(hand_y, pred[hmask]), 4),
            "per_class_f1": {c: round(v, 3) for c, v in zip(CLASSES, f1_score(yte, pred, average=None, labels=range(len(CLASSES))))},
        }

    save_json("s2_classify.json", {
        "test_rows": int(len(test)), "train_rows_used": int(len(Xs)), "test_accounts": len(test_acc),
        "hand_checked_rows": int(hmask.sum()), "transformer_layers": N_LAYERS, "n_classes": len(CLASSES),
        "rules": scores(pred_rules), "transformer": scores(pred_tf),
    })


if __name__ == "__main__":
    main()
