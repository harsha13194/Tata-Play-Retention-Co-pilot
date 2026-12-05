
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def load_raw():
    files = {"plans": "plans.csv", "subscribers": "subscribers.csv", "recharges": "recharges.csv"}
    tables = {}
    for name, fname in files.items():
        tables[name] = pd.read_csv(RAW_DIR / fname)
        print(f"loaded {fname} -> {name} {tables[name].shape}")
    return tables


def quality_report(name, df):
    print(f"\n== {name}: shape={df.shape}")
    print("columns:", list(df.columns))
    print("duplicate rows:", int(df.duplicated().sum()))
    missing = df.isna().sum()
    pct = (df.isna().mean() * 100).round(2)
    report = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": missing, "pct": pct})
    print(report.to_string())

    if name == "subscribers":
        bad_age = (pd.to_numeric(df["age"], errors="coerce") < 10) | (pd.to_numeric(df["age"], errors="coerce") > 100)
        print(f"distinct subscriber_id: {df['subscriber_id'].nunique()}, bad age (<10 or >100): {int(bad_age.sum())}")
        print(f"raw city spellings: {df['city'].nunique()}, raw auto_renew spellings: {df['auto_renew'].nunique()}")
    elif name == "recharges":
        bad_amt = pd.to_numeric(df["amount_inr"], errors="coerce").isna().sum()
        print(f"distinct recharge_id: {df['recharge_id'].nunique()}, non-numeric amount_inr: {int(bad_amt)}, raw status spellings: {df['status'].nunique()}")


def clean_subscribers(df):
    subs = df.drop_duplicates().copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_MAP)
    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = pd.NA

    print(f"\n== cleaned subscribers: {len(subs)} rows, churned={int(subs['churned'].sum())} ({subs['churned'].mean()*100:.2f}%)")
    print("cities:\n" + subs["city"].value_counts().to_string())
    print("auto_renew:\n" + subs["auto_renew"].value_counts().to_string())
    print(f"missing kept for Part B -> age={int(subs['age'].isna().sum())}, payment_mode={int(subs['payment_mode'].isna().sum())}")
    return subs


def clean_recharges(df, subs):
    rech = df.drop_duplicates().copy()
    orphans = int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt = int(amt.isna().sum())
    price_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    amt.loc[amt.isna()] = rech.loc[amt.isna(), "subscriber_id"].map(price_map)
    rech["amount_inr"] = amt.astype(int)
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    succ_total = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"\n== cleaned recharges: {len(rech)} rows (dropped {orphans} orphans, rebuilt {rebuilt} amounts)")
    print("status:\n" + rech["status"].value_counts().to_string())
    print(f"total successful recharge: INR {succ_total:,}")
    return rech


def save_to_sqlite(plans, subs, rech):
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)
    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)

    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE plans (plan_id TEXT PRIMARY KEY, plan_name TEXT, monthly_price_inr INTEGER, hd_included INTEGER, channel_count INTEGER)")
        conn.execute("""CREATE TABLE subscribers (
            subscriber_id TEXT PRIMARY KEY, city TEXT, plan_id TEXT, tenure_months INTEGER, age REAL,
            payment_mode TEXT, auto_renew TEXT, add_on_count INTEGER, monthly_recharge_inr INTEGER,
            hours_watched_per_week REAL, hd_hours_per_week REAL, sports_hours_per_week REAL,
            channels_watched INTEGER, support_calls_90d INTEGER, closure_request_logged TEXT,
            next_cycle_recharge_inr REAL, churned INTEGER)""")
        conn.execute("CREATE TABLE recharges (recharge_id TEXT PRIMARY KEY, subscriber_id TEXT, recharge_date TEXT, amount_inr INTEGER, status TEXT, channel TEXT)")

        plans.to_sql("plans", conn, if_exists="append", index=False)
        subs.to_sql("subscribers", conn, if_exists="append", index=False)
        rech.to_sql("recharges", conn, if_exists="append", index=False)
        print(f"\nsaved SQLite DB -> {DB_PATH.name} (plans={len(plans)}, subscribers={len(subs)}, recharges={len(rech)})")


def validate_and_query(conn, plans, subs, rech):
    checks = {
        "orphan recharges": "SELECT COUNT(*) FROM recharges r LEFT JOIN subscribers s ON r.subscriber_id = s.subscriber_id WHERE s.subscriber_id IS NULL",
        "duplicate subscriber keys": "SELECT COUNT(*) - COUNT(DISTINCT subscriber_id) FROM subscribers",
        "duplicate recharge keys": "SELECT COUNT(*) - COUNT(DISTINCT recharge_id) FROM recharges",
    }
    print("\n== SQL validation")
    for label, sql in checks.items():
        print(f"{label}: {conn.execute(sql).fetchone()[0]}")

    q1 = pd.read_sql_query("""
        SELECT p.plan_name, SUM(r.amount_inr) AS total_revenue_inr,
               ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
               COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
        FROM recharges r
        JOIN subscribers s ON r.subscriber_id = s.subscriber_id
        JOIN plans p ON s.plan_id = p.plan_id
        WHERE r.status = 'success'
        GROUP BY p.plan_id, p.plan_name
        ORDER BY total_revenue_inr DESC
    """, conn)
    print("\n== Q1: Revenue by plan\n" + q1.to_string(index=False))
    prem = (
        rech[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
        .merge(plans[["plan_id", "plan_name"]], on="plan_id")
        .groupby("plan_name")["amount_inr"]
        .agg(["sum", "mean", "count"])
    )
    prem_subs = rech[rech["status"] == "success"].merge(subs[subs["plan_id"] == "P05"][["subscriber_id"]], on="subscriber_id")["subscriber_id"].nunique()
    print(f"Pandas confirm (Premium): SUM={int(prem.loc['Premium', 'sum'])}, AVG={prem.loc['Premium', 'mean']:.2f}, DISTINCT={prem_subs}")

    q2 = pd.read_sql_query("""
        SELECT s.subscriber_id, s.tenure_months
        FROM subscribers s
        LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
        WHERE r.recharge_id IS NULL
    """, conn)
    print(f"\n== Q2: Never successfully recharged: {len(q2)} (tenure_months=0: {int((q2['tenure_months'] == 0).sum())})")

    q3 = pd.read_sql_query("""
        WITH totals AS (
            SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_spend
            FROM subscribers s
            JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
            GROUP BY s.subscriber_id, s.city
        )
        SELECT city, subscriber_id, total_spend,
               RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS rnk,
               DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS dense_rnk,
               ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spend DESC, subscriber_id ASC) AS row_num
        FROM totals
        ORDER BY city, row_num
    """, conn)
    print("\n== Q3: Rank=1 counts per city\n" + q3[q3["rnk"] == 1].groupby("city")["subscriber_id"].count().to_string())
    print("Kolkata top 4:\n" + q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    q4 = pd.read_sql_query("""
        SELECT recharge_id, recharge_date, amount_inr,
               SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
        FROM recharges
        WHERE subscriber_id = 'TP00010' AND status = 'success'
        ORDER BY recharge_date, recharge_id
    """, conn)
    print("\n== Q4: Running total for TP00010\n" + q4.to_string(index=False))


if __name__ == "__main__":
    raw = load_raw()
    for table_name in ("subscribers", "recharges"):
        quality_report(table_name, raw[table_name])
    print(f"raw recharges with unknown subscriber_id: {int((~raw['recharges']['subscriber_id'].isin(raw['subscribers']['subscriber_id'])).sum())}")

    subs_clean = clean_subscribers(raw["subscribers"])
    rech_clean = clean_recharges(raw["recharges"], subs_clean)
    save_to_sqlite(raw["plans"], subs_clean, rech_clean)

    with sqlite3.connect(DB_PATH) as conn:
        validate_and_query(conn, raw["plans"], subs_clean, rech_clean)
