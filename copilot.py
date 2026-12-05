"""Part D (Task 5): Retention Copilot combining SQLite, churn model, segments, and RAG."""

import json
from pathlib import Path
import sqlite3
from typing import Literal

import joblib
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
import numpy as np
import pandas as pd
from pydantic import BaseModel

import mock_llm
from features import FEATURE_COLUMNS, build_feature_table
from llm_client import reset_stats
from part_d_llm import build_policy_collection, parse_with_retry, retrieve_policy

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "tataplay.db"
POL_DIR = ROOT / "data" / "policies"
OUT_DIR = ROOT / "outputs"
MODEL_PATH = OUT_DIR / "churn_model.joblib"
SCORES_PATH = OUT_DIR / "test_scores.csv"
SEGMENTS_PATH = OUT_DIR / "segments.csv"
PRIORITY_PATH = OUT_DIR / "retention_priority.csv"
BRIEFS_PATH = OUT_DIR / "retention_briefs.jsonl"


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the LLM."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob):
    """Assign High / Medium / Low risk band from churn probability."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(subscriber_id, conn=None, model=None, test_scores=None, segments=None, collection=None, valid_files=None):
    """Build and validate one retention brief using SQLite, Part B model, Part C segments, and RAG."""
    own_conn = conn is None
    if own_conn:
        conn = sqlite3.connect(DB_PATH)
    if model is None:
        model = joblib.load(MODEL_PATH)
    if test_scores is None:
        test_scores = pd.read_csv(SCORES_PATH).set_index("subscriber_id")
    if segments is None:
        segments = pd.read_csv(SEGMENTS_PATH).set_index("subscriber_id")
    if collection is None:
        collection, _, _ = build_policy_collection(400, 60, "copilot_policies")
    if valid_files is None:
        valid_files = {p.name for p in POL_DIR.glob("*.txt")}

    try:
        sql_summary = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(subscriber_id,),
        )
        tenure_months = int(sql_summary["tenure_months"].iloc[0])
        n_failed = int(sql_summary["n_failed_6m"].iloc[0])

        sub_df = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
        rech_df = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
        feats = build_feature_table(sub_df, rech_df).replace({None: np.nan})

        stored_prob = float(test_scores.loc[subscriber_id, "churn_probability"])
        rescored_prob = float(model.predict_proba(feats[FEATURE_COLUMNS])[:, 1][0])
        assert abs(stored_prob - rescored_prob) < 1e-4, (
            f"Probability mismatch for {subscriber_id}: test_scores={stored_prob}, model={rescored_prob}"
        )

        risk_band = derive_risk_band(stored_prob)
        segment_name = str(segments.loc[subscriber_id, "segment_name"])

        query = (
            f"retention offer for a {risk_band} risk subscriber with "
            f"{tenure_months} months tenure and {n_failed} failed recharges"
        )
        chunks = retrieve_policy(collection, query, k=3)
        policy_ctx = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)

        parser = PydanticOutputParser(pydantic_object=RetentionBrief)
        sys_msg = (
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
            f"{parser.get_format_instructions()}"
        )
        user_msg = (
            "FACTS:\n"
            f"subscriber_id: {subscriber_id}\n"
            f"risk_band: {risk_band}\n"
            f"tenure_months: {tenure_months}\n"
            f"failed_recharges_6m: {n_failed}\n"
            f"segment: {segment_name}\n\n"
            f"POLICY CONTEXT:\n{policy_ctx}"
        )

        def check_consistency(brief):
            if brief.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: {brief.subscriber_id}")
            if brief.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: {brief.risk_band}")
            if brief.policy_source not in valid_files:
                raise ValueError(f"Invalid policy_source: {brief.policy_source}")

        convo = [SystemMessage(content=sys_msg), HumanMessage(content=user_msg)]
        brief_obj, _, _ = parse_with_retry(convo, parser, validator=check_consistency)
        assert brief_obj is not None, f"Failed to generate valid brief for {subscriber_id}"

        return {
            "subscriber_id": subscriber_id,
            "churn_probability": round(stored_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
            "brief": json.loads(brief_obj.model_dump_json()),
        }
    finally:
        if own_conn:
            conn.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    priority_df = pd.read_csv(PRIORITY_PATH)
    test_scores = pd.read_csv(SCORES_PATH).set_index("subscriber_id")
    segments = pd.read_csv(SEGMENTS_PATH).set_index("subscriber_id")
    model = joblib.load(MODEL_PATH)
    valid_files = {p.name for p in POL_DIR.glob("*.txt")}
    collection, _, _ = build_policy_collection(400, 60, "copilot_policies")

    mock_llm.reset()
    reset_stats()

    results = []
    with sqlite3.connect(DB_PATH) as conn, open(BRIEFS_PATH, "w", encoding="utf-8") as fout:
        for _, row in priority_df.iterrows():
            item = build_brief(
                row["subscriber_id"],
                conn=conn,
                model=model,
                test_scores=test_scores,
                segments=segments,
                collection=collection,
                valid_files=valid_files,
            )
            results.append(item)
            fout.write(json.dumps(item) + "\n")

    print(f"== Retention Copilot Summary ({len(results)}/{len(priority_df)} valid briefs) ==")
    print("By risk_band:\n" + pd.Series([r["risk_band"] for r in results]).value_counts().to_string())
    print("\nBy recommended_action:\n" + pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts().to_string())
    print("\nBy policy_source:\n" + pd.Series([r["brief"]["policy_source"] for r in results]).value_counts().to_string())
    print(f"final: recommendations generated for {len(results)}/{len(priority_df)} customers -> outputs/{BRIEFS_PATH.name}")


if __name__ == "__main__":
    main()
