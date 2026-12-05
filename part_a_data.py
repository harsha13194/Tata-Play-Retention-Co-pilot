"""Part A: Audit raw CSVs, clean them without imputation, store in SQLite, and run SQL queries."""

from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
QUERIES_PATH = ROOT / "sql" / "queries.sql"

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

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def load_raw_tables():
    """Load the raw plans, subscribers, and recharges CSVs."""
    files = {
        "plans": "plans.csv",
        "subscribers": "subscribers.csv",
        "recharges": "recharges.csv",
    }
    tables = {}
    for name, filename in files.items():
        df = pd.read_csv(RAW_DIR / filename)
        tables[name] = df
        print(f"Loaded {filename}: shape={df.shape}")
    return tables


def audit_raw_table(name, df, subs_df=None):
    """Print shape, column dtypes, missing counts/percentages, and raw anomalies."""
    print(f"\n== Raw Audit: {name} ==")
    print(f"Shape: {df.shape}")
    print(f"Exact duplicate rows: {int(df.duplicated().sum())}")

    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())

    if name == "subscribers":
        age_num = pd.to_numeric(df["age"], errors="coerce")
        bad_age = (age_num < 10) | (age_num > 100)
        print(f"Distinct subscriber_id: {df['subscriber_id'].nunique()}")
        print(f"Age outside 10-100: {int(bad_age.sum())}")
        print(f"Distinct raw city spellings: {df['city'].nunique()}")
        print(f"Distinct raw auto_renew spellings: {df['auto_renew'].nunique()}")
    elif name == "recharges":
        non_num = pd.to_numeric(df["amount_inr"], errors="coerce").isna().sum()
        print(f"Distinct recharge_id: {df['recharge_id'].nunique()}")
        print(f"Non-numeric amount_inr values: {int(non_num)}")
        print(f"Distinct raw status spellings: {df['status'].nunique()}")
        if subs_df is not None:
            orphans = (~df["subscriber_id"].isin(subs_df["subscriber_id"])).sum()
            print(f"Rows with unknown subscriber_id: {int(orphans)}")


def clean_subscribers(subs_raw):
    """Deduplicate and standardize subscribers without filling missing values."""
    subs = subs_raw.drop_duplicates().copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)

    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = pd.NA

    churn_count = int(subs["churned"].sum())
    print(f"\n== Cleaned Subscribers: {len(subs)} rows ==")
    print("City counts:\n" + subs["city"].value_counts().to_string())
    print("auto_renew counts:\n" + subs["auto_renew"].value_counts().to_string())
    print(f"Missing age kept: {int(subs['age'].isna().sum())}")
    print(f"Missing payment_mode kept: {int(subs['payment_mode'].isna().sum())}")
    print(f"Churned subscribers: {churn_count} ({churn_count / len(subs) * 100:.2f}%)")
    return subs


def clean_recharges(rech_raw, subs_clean):
    """Deduplicate recharges, drop orphan rows, normalize status/dates, and rebuild amounts."""
    rech = rech_raw.drop_duplicates().copy()
    valid_ids = set(subs_clean["subscriber_id"])
    rech = rech[rech["subscriber_id"].isin(valid_ids)].copy()

    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt_count = int(amount_num.isna().sum())
    price_map = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    amount_num.loc[amount_num.isna()] = rech.loc[amount_num.isna(), "subscriber_id"].map(price_map)
    rech["amount_inr"] = amount_num.astype(int)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    success_total = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"\n== Cleaned Recharges: {len(rech)} rows ==")
    print(f"Amounts rebuilt from monthly_recharge_inr: {rebuilt_count}")
    print("Status counts:\n" + rech["status"].value_counts().to_string())
    print(f"Total successful recharge amount: INR {success_total:,}")
    return rech


def save_clean_and_sqlite(plans, subs, rech):
    """Save cleaned CSVs and load them into SQLite with primary keys."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)
    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)

    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE plans (
                plan_id TEXT PRIMARY KEY,
                plan_name TEXT,
                monthly_price_inr INTEGER,
                hd_included INTEGER,
                channel_count INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE subscribers (
                subscriber_id TEXT PRIMARY KEY,
                city TEXT,
                plan_id TEXT,
                tenure_months INTEGER,
                age REAL,
                payment_mode TEXT,
                auto_renew TEXT,
                add_on_count INTEGER,
                monthly_recharge_inr INTEGER,
                hours_watched_per_week REAL,
                hd_hours_per_week REAL,
                sports_hours_per_week REAL,
                channels_watched INTEGER,
                support_calls_90d INTEGER,
                closure_request_logged TEXT,
                next_cycle_recharge_inr REAL,
                churned INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE recharges (
                recharge_id TEXT PRIMARY KEY,
                subscriber_id TEXT,
                recharge_date TEXT,
                amount_inr INTEGER,
                status TEXT,
                channel TEXT
            )
            """
        )
        plans.to_sql("plans", conn, if_exists="append", index=False)
        subs.to_sql("subscribers", conn, if_exists="append", index=False)
        rech.to_sql("recharges", conn, if_exists="append", index=False)

    print(f"\nSaved SQLite database -> {DB_PATH}")


def run_sql_queries(plans, subs, rech):
    """Run integrity checks and the four SQL queries from sql/queries.sql."""
    sql_text = QUERIES_PATH.read_text(encoding="utf-8")
    queries = [q.strip() for q in sql_text.split(";") if q.strip()]

    with sqlite3.connect(DB_PATH) as conn:
        orphan_count = conn.execute(
            """
            SELECT COUNT(*) FROM recharges r
            LEFT JOIN subscribers s ON r.subscriber_id = s.subscriber_id
            WHERE s.subscriber_id IS NULL
            """
        ).fetchone()[0]
        dup_subs = conn.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT subscriber_id) FROM subscribers"
        ).fetchone()[0]
        dup_rech = conn.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT recharge_id) FROM recharges"
        ).fetchone()[0]
        print(f"\n== SQL Integrity Checks: orphans={orphan_count}, dup_subs={dup_subs}, dup_rech={dup_rech}")

        q1 = pd.read_sql_query(queries[0], conn)
        print("\n== Q1: Revenue by Plan ==\n" + q1.to_string(index=False))

        succ = rech[rech["status"] == "success"]
        merged = succ.merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(
            plans[["plan_id", "plan_name"]], on="plan_id"
        )
        prem_grp = merged[merged["plan_name"] == "Premium"]
        print(
            f"Pandas check (Premium): SUM={int(prem_grp['amount_inr'].sum())}, "
            f"AVG={prem_grp['amount_inr'].mean():.2f}, "
            f"DISTINCT={prem_grp['subscriber_id'].nunique()}"
        )

        q2 = pd.read_sql_query(queries[1], conn)
        print(f"\n== Q2: Never Successfully Recharged ==\nTotal: {len(q2)}, tenure_months=0: {int((q2['tenure_months'] == 0).sum())}")

        q3 = pd.read_sql_query(queries[2], conn)
        print("\n== Q3: City Spend Rankings ==")
        print(q3[q3["spend_rank"] == 1].groupby("city")["subscriber_id"].count().to_string())
        print("Kolkata first 4 rows:\n" + q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

        q4 = pd.read_sql_query(queries[3], conn)
        print("\n== Q4: Running Total for TP00010 ==\n" + q4.to_string(index=False))


def main():
    raw = load_raw_tables()
    audit_raw_table("subscribers", raw["subscribers"])
    audit_raw_table("recharges", raw["recharges"], subs_df=raw["subscribers"])

    subs_clean = clean_subscribers(raw["subscribers"])
    rech_clean = clean_recharges(raw["recharges"], subs_clean)

    save_clean_and_sqlite(raw["plans"], subs_clean, rech_clean)
    run_sql_queries(raw["plans"], subs_clean, rech_clean)


if __name__ == "__main__":
    main()
