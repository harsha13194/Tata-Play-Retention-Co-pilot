
from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "tataplay.db"
SCORES_PATH = ROOT / "data" / "test_scores.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
MISSED_CHURN_COST = 1200
FALSE_OFFER_COST = 300

NUMERIC_COLS = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURE_COLUMNS = NUMERIC_COLS + CATEGORICAL_COLS


def build_feature_table(subs_df, rech_df):
    """Add recharge counts and recency (as of 2026-03-31) to each subscriber row."""
    subs = subs_df.replace({None: np.nan}).copy()
    if len(rech_df) == 0:
        subs["n_success_6m"] = 0
        subs["n_failed_6m"] = 0
        subs["recency_days"] = np.nan
        return subs

    rech = rech_df.copy()
    rech["dt"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["dt"] <= SNAPSHOT_DATE]

    success_stats = rech[rech["status"] == "success"].groupby("subscriber_id").agg(n_success_6m=("recharge_id", "count"), last_success=("dt", "max"))
    failed_stats = rech[rech["status"] == "failed"].groupby("subscriber_id").agg(n_failed_6m=("recharge_id", "count"))

    merged = subs.merge(success_stats, on="subscriber_id", how="left")
    merged = merged.merge(failed_stats, on="subscriber_id", how="left")
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    merged["recency_days"] = (SNAPSHOT_DATE - merged["last_success"]).dt.days
    return merged.drop(columns=["last_success"])


def make_pipeline(classifier, num_cols=NUMERIC_COLS, cat_cols=CATEGORICAL_COLS):
    """Wrap preprocessing and a classifier into one leak-free scikit-learn pipeline."""
    num_steps = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_steps = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocessor = ColumnTransformer([("num", num_steps, num_cols), ("cat", cat_steps, cat_cols)])
    return Pipeline([("prep", preprocessor), ("clf", classifier)])


def compute_metrics(y_true, y_pred, probs=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    stats = {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cost": int(MISSED_CHURN_COST * fn + FALSE_OFFER_COST * fp),
    }
    if probs is not None:
        stats["auc"] = roc_auc_score(y_true, probs)
    return stats


def find_cheapest_threshold(y_true, probs):
    best_t, lowest_cost = 0.50, float("inf")
    for step in range(17):
        threshold = round(0.10 + 0.05 * step, 2)
        cost = compute_metrics(y_true, (probs >= threshold).astype(int))["cost"]
        if cost < lowest_cost:
            best_t, lowest_cost = threshold, cost
    return best_t, lowest_cost


def main():
    with sqlite3.connect(DB_PATH) as conn:
        subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
        rech = pd.read_sql_query("SELECT * FROM recharges", conn)

    df = build_feature_table(subs, rech)
    y = df["churned"].astype(int)
    print(f"== Class balance: {int(y.sum())} / {len(y)} ({y.mean()*100:.2f}%), missing recency_days={int(df['recency_days'].isna().sum())}")

    df_rest, df_test, y_rest, y_test = train_test_split(df, y, test_size=0.20, stratify=y, random_state=42)
    df_train, df_val, y_train, y_val = train_test_split(df_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    print(f"== Splits: train={len(df_train)} ({int(y_train.sum())}), val={len(df_val)} ({int(y_val.sum())}), test={len(df_test)} ({int(y_test.sum())})")

    X_train, X_val, X_test = df_train[FEATURE_COLUMNS], df_val[FEATURE_COLUMNS], df_test[FEATURE_COLUMNS]

    leaky_num = NUMERIC_COLS + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_COLS + ["closure_request_logged"]
    leaky_rf = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42), leaky_num, leaky_cat)
    leaky_rf.fit(df_train[leaky_num + leaky_cat], y_train)
    clean_rf = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)

    leaky_pred = leaky_rf.predict(df_val[leaky_num + leaky_cat])
    clean_pred = clean_rf.predict(X_val)
    print(f"\n== Leakage check: with={accuracy_score(y_val, leaky_pred):.3f}/{f1_score(y_val, leaky_pred):.3f} vs clean={accuracy_score(y_val, clean_pred):.3f}/{f1_score(y_val, clean_pred):.3f}")

    prep = make_pipeline(LogisticRegression()).named_steps["prep"]
    X_train_t = prep.fit_transform(X_train)
    assert np.isnan(X_train_t).sum() == 0 and np.isnan(prep.transform(X_val)).sum() == 0
    med_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[NUMERIC_COLS.index("age")]
    mean_tenure = prep.named_transformers_["num"].named_steps["scaler"].mean_[NUMERIC_COLS.index("tenure_months")]
    print(f"== Preprocessing: {X_train_t.shape[1]} cols, train median age={med_age:.1f}, train mean tenure={mean_tenure:.2f} (full={df['tenure_months'].mean():.2f})")

    print("\n== Validation baselines & overfitting sweep")
    majority_pred = np.zeros(len(y_val), dtype=int)
    print(f"Majority baseline: acc={accuracy_score(y_val, majority_pred):.3f}, F1={f1_score(y_val, majority_pred, zero_division=0):.3f}")

    lr_base = make_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    m_lr = compute_metrics(y_val, lr_base.predict(X_val), lr_base.predict_proba(X_val)[:, 1])
    print(f"LogisticRegression: acc={m_lr['acc']:.3f}, prec={m_lr['prec']:.3f}, rec={m_lr['rec']:.3f}, F1={m_lr['f1']:.3f}, AUC={m_lr['auc']:.3f}")

    dt_full = make_pipeline(DecisionTreeClassifier(random_state=42)).fit(X_train, y_train)
    print(f"Unrestricted DT: train_acc={accuracy_score(y_train, dt_full.predict(X_train)):.3f}, val_F1={f1_score(y_val, dt_full.predict(X_val)):.3f}")
    print(f"Default RF:      train_acc={accuracy_score(y_train, clean_rf.predict(X_train)):.3f}, val_F1={f1_score(y_val, clean_pred):.3f}")
    for depth in range(1, 11):
        dt = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)
        print(f"  depth={depth:2d} -> train_acc={accuracy_score(y_train, dt.predict(X_train)):.3f}, val_F1={f1_score(y_val, dt.predict(X_val)):.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_cv = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
    rf_cv = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=42)), {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]}, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
    print(f"\n== GridSearchCV (5-fold): LR {lr_cv.best_params_} F1={lr_cv.best_score_:.3f} (std={lr_cv.cv_results_['std_test_score'][lr_cv.best_index_]:.3f})")
    n_combos = len(rf_cv.cv_results_["params"])
    print(f"== GridSearchCV ({n_combos} combos / {n_combos*5} fits): RF {rf_cv.best_params_} F1={rf_cv.best_score_:.3f} (std={rf_cv.cv_results_['std_test_score'][rf_cv.best_index_]:.3f})")

    best_lr, best_rf = lr_cv.best_estimator_, rf_cv.best_estimator_
    lr_t, lr_val_cost = find_cheapest_threshold(y_val, best_lr.predict_proba(X_val)[:, 1])
    rf_t, rf_val_cost = find_cheapest_threshold(y_val, best_rf.predict_proba(X_val)[:, 1])
    print(f"\n== Validation cost: RF(t={rf_t:.2f})=INR {rf_val_cost:,} vs LR(t={lr_t:.2f})=INR {lr_val_cost:,}")

    selected, sel_name, sel_t = (best_rf, "RandomForest", rf_t) if rf_val_cost <= lr_val_cost else (best_lr, "LogisticRegression", lr_t)
    rf_probs, lr_probs = best_rf.predict_proba(X_test)[:, 1], best_lr.predict_proba(X_test)[:, 1]
    best_dt = make_pipeline(DecisionTreeClassifier(max_depth=6, random_state=42)).fit(X_train, y_train)

    rows = []
    for name, pred, pr in [("LogisticRegression", (lr_probs >= lr_t).astype(int), lr_probs), ("DecisionTree", best_dt.predict(X_test), best_dt.predict_proba(X_test)[:, 1]), ("RandomForest", (rf_probs >= rf_t).astype(int), rf_probs)]:
        m = compute_metrics(y_test, pred, pr)
        rows.append({"model": name, "accuracy": round(m["acc"], 3), "precision": round(m["prec"], 3), "recall": round(m["rec"], 3), "f1": round(m["f1"], 3), "roc_auc": round(m["auc"], 3), "tn_fp_fn_tp": f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}", "cost": m["cost"]})
    print("\n== Model comparison (test set)\n" + pd.DataFrame(rows).drop(columns=["cost"]).to_string(index=False))

    no_action_cost = MISSED_CHURN_COST * int(y_test.sum())
    sel_row = rows[2 if sel_name == "RandomForest" else 0]
    assert sel_row["cost"] <= 0.60 * no_action_cost and sel_row["recall"] >= 0.55 and sel_row["f1"] >= 0.50
    print(f"No-action cost=INR {no_action_cost:,}, Offer-all cost=INR {FALSE_OFFER_COST * int((1 - y_test).sum()):,}, Selected test cost=INR {sel_row['cost']:,}")

    rf_imp = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=best_rf.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    print("\n== Top 5 RF features:\n" + rf_imp.head(5).round(4).to_string())
    lr_coef = pd.Series(best_lr.named_steps["clf"].coef_[0], index=best_lr.named_steps["prep"].get_feature_names_out())
    print("== LR coefs:", {k: round(float(lr_coef[k]), 3) for k in ("num__support_calls_90d", "num__tenure_months", "num__n_failed_6m")})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, MODEL_PATH)
    sel_probs = selected.predict_proba(X_test)[:, 1]
    assert np.allclose(sel_probs, joblib.load(MODEL_PATH).predict_proba(X_test)[:, 1])
    pd.DataFrame({"subscriber_id": df_test["subscriber_id"].values, "churn_probability": np.round(sel_probs, 6), "churned": y_test.values}).to_csv(SCORES_PATH, index=False)
    print(f"\nbest threshold: {sel_t:.2f}   saved model -> models/{MODEL_PATH.name}")
    print(f"churn probabilities saved -> data/{SCORES_PATH.name} ({len(df_test)} rows)")


if __name__ == "__main__":
    main()
