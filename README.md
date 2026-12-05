# Tata Play Subscriber Retention & Support Copilot

## Overview

This project is an end-to-end **Subscriber Retention & Support Copilot** built on synthetic Tata Play TV and broadband records (`generate_data.py`) and an offline deterministic LLM mock (`mock_llm.py`). All four scripts connect sequentially from raw CSV cleanup through churn scoring, segmentation, and policy-grounded retention briefs:

- **Part A (`part_a_data.py`)**: Audits the raw exports, fixes formatting and duplicates without leaking missing-value imputation, loads the clean tables into SQLite (`data/tataplay.db`), and validates integrity using SQL queries.
- **Part B (`part_b_churn.py`)**: Builds point-in-time recharge features as of `2026-03-31`, runs leakage and overfitting diagnostics, tunes Logistic Regression and Random Forest with 5-fold CV, selects the alert threshold by business cost (`INR 1,200` missed churner vs `INR 300` needless offer), and saves `models/churn_model.joblib` and `data/test_scores.csv`.
- **Part C (`part_c_segments.py`)**: Groups subscribers into `K = 4` behavioural segments, models next-cycle spend with Ridge and Lasso under collinear viewing metrics, and ranks the top 15 test subscribers by revenue at risk (`data/retention_priority.csv`).
- **Part D (`part_d_llm.py`)**: Implements `call_llm` with retry and error handling, evaluates ticket classification and Pydantic extraction pipelines, builds a ChromaDB (`ONNXMiniLM_L6_V2`) policy RAG assistant, and generates validated retention briefs (`data/retention_briefs.jsonl`).

### Project Structure

```text
Tata Play Retention Co-pilot/
├── generate_data.py      # provided (unmodified)
├── mock_llm.py           # provided (unmodified)
├── part_a_data.py
├── part_b_churn.py
├── part_c_segments.py
├── part_d_llm.py
├── README.md
├── requirements.txt
├── checklist.md
├── data/                 # raw/clean CSVs, SQLite DB, and pipeline outputs
└── models/               # saved churn model (churn_model.joblib)
```
