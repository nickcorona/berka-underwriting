"""Step 5: loan default model from pre-loan account activity.

Target: bad = status B (finished, not paid) or D (running, in debt); good = A or C.
Baseline: logistic regression on two underwriting ratios (payment / average inflow, minimum balance).
Model: gradient boosting on all pre-loan features. Evaluation: 10x repeated stratified 5-fold CV,
out-of-fold AUC, Brier score and a 5-bin calibration table; SHAP on a model fit to all loans.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import PROC, RAW, SEED, save_json
from features import FEATURES, build_features

BASELINE = ["payment_to_inflow", "min_balance_12m"]
SCORE_NAMES = {"baseline_logistic_2_ratios": "baseline", "gradient_boosting_all_features": "model"}


def load_loans():
    loans = pd.read_csv(RAW / "loan.asc", sep=";")
    loans["date"] = pd.to_datetime("19" + loans["date"].astype(str), format="%Y%m%d")
    loans["bad"] = loans["status"].isin(["B", "D"]).astype(int)
    return loans


def calib_table(y, p, bins=5):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return [{k: (round(float(v), 4) if k != "n" else int(v)) for k, v in r.items()} for r in d.to_dict("records")]


def out_of_fold(mdl, X, y, cv):
    """Average score per loan across repeats, using only models fit without that loan, plus each fold's AUC."""
    aucs, oof_sum, oof_n = [], np.zeros(len(y)), np.zeros(len(y))
    for tr, te in cv.split(X, y):
        mdl.fit(X.iloc[tr], y[tr])
        p = mdl.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
        oof_sum[te] += p; oof_n[te] += 1
    return oof_sum / oof_n, aucs


def main():
    trans = pd.read_parquet(PROC / "transactions.parquet", columns=["account_id", "date", "type", "amount", "category", "day_end_balance"])
    loans = load_loans()
    X = build_features(trans, loans.drop(columns=["status", "bad"]))
    assert (X["max_tx_date_used"] < X["loan_date"]).all(), "leakage: feature used a transaction on/after the loan date"
    X.to_parquet(PROC / "loan_features.parquet", index=False)
    y = loans.set_index("loan_id").loc[X["loan_id"], "bad"].values

    models = {
        "baseline_logistic_2_ratios": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()), BASELINE),
        "gradient_boosting_all_features": (make_pipeline(SimpleImputer(strategy="median"),
                                                         GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED)), FEATURES),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    out = {"loans": int(len(y)), "bad_rate": round(float(y.mean()), 4), "cv": "10x repeated stratified 5-fold"}
    scores = X[["loan_id", "amount", "avg_inflow_12m"]].assign(bad=y, status=loans.set_index("loan_id").loc[X["loan_id"], "status"].values)
    for name, (mdl, cols) in models.items():
        oof, aucs = out_of_fold(mdl, X[cols], y, cv)
        scores[SCORE_NAMES[name]] = oof
        out[name] = {"auc_mean": round(float(np.mean(aucs)), 4), "auc_std": round(float(np.std(aucs)), 4),
                     "brier": round(float(brier_score_loss(y, oof)), 4),
                     "brier_climatology": round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 4),
                     "calibration_5_bins": calib_table(y, oof)}

    scores.to_parquet(PROC / "loan_scores.parquet", index=False)  # out-of-fold scores for step 6

    gb, cols = models["gradient_boosting_all_features"]
    imp = SimpleImputer(strategy="median").fit(X[cols])
    Xi = pd.DataFrame(imp.transform(X[cols]), columns=cols)
    clf = gb.steps[-1][1].fit(Xi, y)
    sv = shap.TreeExplainer(clf).shap_values(Xi)
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    out["shap_mean_abs_top8"] = {k: round(float(v), 4) for k, v in mean_abs.head(8).items()}
    save_json("s5_default.json", out)


if __name__ == "__main__":
    main()
