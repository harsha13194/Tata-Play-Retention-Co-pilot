"""Part C: Customer segmentation, spend modelling under collinearity, and revenue at risk."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
CLEAN_SUBS = ROOT / "data" / "clean" / "subscribers.csv"
OUT_DIR = ROOT / "outputs"
SCORES_PATH = OUT_DIR / "test_scores.csv"
SEGMENTS_PATH = OUT_DIR / "segments.csv"
PRIORITY_PATH = OUT_DIR / "retention_priority.csv"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_COLS = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
VIEWING_COLS = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]


def assign_segment_names(profiles):
    """Name K=4 clusters by highest spend (Premium), highest churn (At-Risk), and tenure."""
    names = {
        int(profiles["monthly_recharge_inr"].idxmax()): "Premium",
        int(profiles["churned"].idxmax()): "At-Risk",
    }
    remaining = sorted(
        [cid for cid in profiles.index if cid not in names],
        key=lambda cid: profiles.loc[cid, "tenure_months"],
        reverse=True,
    )
    names[remaining[0]] = "Loyal Mainstream"
    names[remaining[1]] = "Low-Engagement Budget"
    return names


def cluster_subscribers(subs):
    """Run K-Means for K=2..8, profile K=4, verify hand assignment, and save segments.csv."""
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(subs[CLUSTER_COLS])

    print("== K-Means sweep (K=2..8)")
    kmeans_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(scaled_features)
        kmeans_models[k] = km
        print(f"  K={k}: inertia={km.inertia_:.1f}, silhouette={silhouette_score(scaled_features, labels):.3f}")

    km4 = kmeans_models[4]
    subs["segment_id"] = km4.labels_
    profiles = subs.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        tenure_months=("tenure_months", "mean"),
        hours_watched_per_week=("hours_watched_per_week", "mean"),
        monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churned=("churned", "mean"),
    )
    seg_names = assign_segment_names(profiles)
    profiles["segment_name"] = profiles.index.map(seg_names)
    subs["segment_name"] = subs["segment_id"].map(seg_names)
    print("\n== Segment profiles (K=4)\n" + profiles.round(3).to_string())

    sample_scaled = scaler.transform(pd.DataFrame([[4, 15.0, 520.0]], columns=CLUSTER_COLS))[0]
    dists = np.linalg.norm(km4.cluster_centers_ - sample_scaled, axis=1)
    nearest_id = int(np.argmin(dists))
    predicted_id = int(km4.predict([sample_scaled])[0])
    assert nearest_id == predicted_id
    print(f"\n== Hand assignment (4, 15, 520): nearest={seg_names[nearest_id]} (dist={dists[nearest_id]:.4f}), predict={seg_names[predicted_id]}")

    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(SEGMENTS_PATH, index=False)
    print(f"k chosen: 4  silhouette: {silhouette_score(scaled_features, km4.labels_):.3f}")


def fit_spend_models(subs):
    """Check viewing collinearity, fit Linear/Ridge/Lasso spend models, and run stability check."""
    corr = subs[VIEWING_COLS].corr()
    print("\n== Viewing correlation matrix\n" + corr.round(3).to_string())

    active = subs[subs["churned"] == 0]
    X_train, X_test, y_train, y_test = train_test_split(
        active[SPEND_COLS], active["next_cycle_recharge_inr"], test_size=0.2, random_state=42
    )
    print(f"\n== Spend split: train={len(X_train)}, test={len(X_test)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_train, y_train)
    ridge_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        {"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    ).fit(X_train, y_train)
    lasso_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        {"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    ).fit(X_train, y_train)

    for label, model, extra in [
        ("Linear", lr, ""),
        ("Ridge ", ridge_cv.best_estimator_, f"alpha={ridge_cv.best_params_['reg__alpha']} cv_R2={ridge_cv.best_score_:.5f} "),
        ("Lasso ", lasso_cv.best_estimator_, f"alpha={lasso_cv.best_params_['reg__alpha']} cv_R2={lasso_cv.best_score_:.5f} "),
    ]:
        preds = model.predict(X_test)
        print(
            f"  {label}: {extra}test_R2={r2_score(y_test, preds):.5f}, "
            f"MAE={mean_absolute_error(y_test, preds):.2f}, "
            f"RMSE={root_mean_squared_error(y_test, preds):.2f}"
        )

    lasso_coefs = pd.Series(lasso_cv.best_estimator_.named_steps["reg"].coef_, index=SPEND_COLS)
    print("Lasso zeroed features:", list(lasso_coefs[lasso_coefs == 0.0].index))

    hours_idx = SPEND_COLS.index("hours_watched_per_week")
    lr_coefs, ridge_coefs = [], []
    for seed in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=seed)
        y_sub = y_train.loc[X_sub.index]
        lr_fit = Pipeline([("s", StandardScaler()), ("r", LinearRegression())]).fit(X_sub, y_sub)
        rg_fit = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=30))]).fit(X_sub, y_sub)
        lr_coefs.append(lr_fit.named_steps["r"].coef_[hours_idx])
        ridge_coefs.append(rg_fit.named_steps["r"].coef_[hours_idx])
    print(f"Stability std (ddof=0): Linear={np.std(lr_coefs, ddof=0):.3f} vs Ridge(30)={np.std(ridge_coefs, ddof=0):.3f}")
    return ridge_cv.best_estimator_


def export_priority_list(subs, ridge_model):
    """Predict next-cycle revenue, compute revenue at risk, and export top 15 subscribers."""
    scores = pd.read_csv(SCORES_PATH)
    df = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_COLS], on="subscriber_id", how="left")
    df["predicted_next_recharge_inr"] = np.round(ridge_model.predict(df[SPEND_COLS]), 2)
    df["revenue_at_risk_inr"] = np.round(df["churn_probability"] * df["predicted_next_recharge_inr"], 2)

    seg_risk = df.groupby("segment_name")["revenue_at_risk_inr"].sum().round(2)
    summary = subs.groupby("segment_name").agg(
        subscribers=("subscriber_id", "count"),
        avg_spend=("monthly_recharge_inr", "mean"),
        avg_tickets=("support_calls_90d", "mean"),
    ).round(2)
    summary["revenue_at_risk_inr"] = summary.index.map(seg_risk).round(2)
    print("\n" + summary.reset_index().rename(columns={"segment_name": "segment"}).to_string(index=False))

    cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15 = df.sort_values("revenue_at_risk_inr", ascending=False).head(15)[cols]
    top15.to_csv(PRIORITY_PATH, index=False)
    print(f"top 15 retention priority customers -> outputs/{PRIORITY_PATH.name} (15 rows)")
    print(f"Total top-15 risk=INR {top15['revenue_at_risk_inr'].sum():,.2f}, actual churners={int(top15['churned'].sum())}/15")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subscribers = pd.read_csv(CLEAN_SUBS)
    cluster_subscribers(subscribers)
    best_ridge = fit_spend_models(subscribers)
    export_priority_list(subscribers, best_ridge)


if __name__ == "__main__":
    main()
