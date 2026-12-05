"""Shared feature engineering for Part B (churn model) and copilot.py."""

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_COLS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_COLS = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_COLS + CATEGORICAL_COLS


def build_feature_table(subs_df, rech_df):
    """Join recharge counts and recency (as of 2026-03-31) onto subscriber rows."""
    subs = subs_df.replace({None: np.nan}).copy()
    if len(rech_df) == 0:
        subs["n_success_6m"] = 0
        subs["n_failed_6m"] = 0
        subs["recency_days"] = np.nan
        return subs

    rech = rech_df.copy()
    rech["dt"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["dt"] <= SNAPSHOT_DATE]

    succ = rech[rech["status"] == "success"]
    fail = rech[rech["status"] == "failed"]

    success_stats = succ.groupby("subscriber_id").agg(
        n_success_6m=("recharge_id", "count"),
        last_success=("dt", "max"),
    )
    failed_stats = fail.groupby("subscriber_id").agg(
        n_failed_6m=("recharge_id", "count"),
    )

    merged = subs.merge(success_stats, on="subscriber_id", how="left")
    merged = merged.merge(failed_stats, on="subscriber_id", how="left")
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    merged["recency_days"] = (SNAPSHOT_DATE - merged["last_success"]).dt.days
    return merged.drop(columns=["last_success"])
