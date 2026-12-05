

## 1. Repository & Environment Setup
| Status | Requirement | Verified Evidence / Artifact |
| :---: | :--- | :--- |
| [x] | Python 3.11 or 3.12 virtual environment created and activated | Python `3.12.12` in `venv/` |
| [x] | Allowed libraries installed and pinned in `requirements.txt` | `pip freeze > requirements.txt` (`pandas 3.1.2`, `scikit-learn 1.9.1`, `chromadb 1.5.9`, etc.) |
| [x] | `.gitignore` excludes local environment, secrets, cache, and generated data | Excludes `venv/`, `.env`, `__pycache__/`, `data/` |
| [x] | Supplied scripts committed unmodified | `generate_data.py` & `mock_llm.py` untouched |
| [x] | `generate_data.py` runs cleanly with exact summary line | `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5` |


## 2. Part A — Data Foundation: Audit, Clean, Store, Query (16 marks)
| Status | Task | Verified Checkpoint |
| :---: | :--- | :--- |
| [x] | Audit raw `subscribers.csv` and `recharges.csv` | `2,415` sub rows (`15` dups, `99` blank age, `6` bad age, `116` blank payment, `22` city spellings, `6` auto-renew spellings); `13,055` rech rows (`60` dups, `366` non-numeric amounts, `10` orphans) |
| [x] | Clean `subscribers` without missing-value imputation | `2,400` rows, `7` standard cities, `Yes/No` (`1,045/1,355`), `104` missing age & `114` missing payment kept for Part B, `514` churned (`21.42%`) |
| [x] | Clean `recharges` and save clean CSVs (`data/clean/*.csv`) | `12,985` rows (`364` rebuilt amounts, `11,442` success, total **INR 6,457,573**), `plans.csv` copied unchanged |
| [x] | Store tables in SQLite with primary keys (`data/tataplay.db`) | `plans` (`6`), `subscribers` (`2,400`), `recharges` (`12,985`); `0` orphans and `0` duplicate keys |
| [x] | Run SQL queries Q1–Q4 and confirm Q1 with pandas | Q1 revenue by plan (`Premium` `1,471,199`), Q2 `76` non-rechargers (`68` tenure 0), Q3 city `RANK()` / `DENSE_RANK()` / `ROW_NUMBER()`, Q4 `TP00010` running total `2,490` |



## 3. Part B — Churn Prediction You Can Trust (28 marks)
| Status | Task | Verified Checkpoint |
| :---: | :--- | :--- |
| [x] | Frame prediction problem and error costs in `README.md` | Target `churned` (`21.42%`), FN = **INR 1,200**, FP = **INR 300** |
| [x] | Engineer recharge features as of `2026-03-31` & split 60/20/20 | `n_success_6m`, `n_failed_6m`, `recency_days` (`76` missing); stratified `1,440 / 480 / 480` (`308 / 103 / 103` churners) |
| [x] | Prove target leakage and keep preprocessing leak-free | With leakage val F1 `0.961` vs clean `0.514`; `ColumnTransformer` fit on train only (`31` cols, `0` NaNs, median age `38.0`) |
| [x] | Compare baselines, `DecisionTree` depth sweep (1–10), and 5-fold CV | Majority F1 `0.000`, LR `C=100` CV F1 `0.507 ± 0.035`, RF (`45` combos / `225` fits) CV F1 `0.439 ± 0.061` |
| [x] | Select threshold on validation cost & evaluate once on test set | RF (`t=0.30`, val cost `INR 53,100`) selected over LR (`t=0.20`, `INR 56,400`); test cost **INR 54,900** (`44.4%` of no-action), recall `0.718`, F1 `0.607` |
| [x] | Persist model, verify reload, and export test probabilities | `models/churn_model.joblib` reload-verified; `data/test_scores.csv` (`480` rows) |


## 4. Part C — Segments, Spend Model & Revenue at Risk (18 marks)
| Status | Task | Verified Checkpoint |
| :---: | :--- | :--- |
| [x] | Run K-Means sweep (`K=2..8`), select `K=4`, and profile segments | Silhouette `0.340`; `Premium` (`480`, `INR 942.32`), `At-Risk` (`784`, `32.78%` churn), `Loyal Mainstream` (`543`), `Low-Engagement Budget` (`593`) → `data/segments.csv` |
| [x] | Verify hand distance assignment against `kmeans.predict` | `(4, 15, 520)` → `At-Risk` (`distance = 0.1529`) |
| [x] | Analyze viewing collinearity, Ridge/Lasso spend models, and stability | `5` pairs `|r| > 0.90`; Ridge (`alpha=0.01`) & Lasso (`alpha=0.1`) test `R² = 0.993`; Lasso zeroes `3` features; stability std `1.945` vs `0.896` |
| [x] | Compute revenue at risk and export top-15 priority list | `data/retention_priority.csv` (`15` rows, total risk **INR 8,716.53**, **12 / 15** actual churners ≥ 9 bar) |


## 5. Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs (38 marks)
| Status | Task | Verified Checkpoint |
| :---: | :--- | :--- |
| [x] | Build `call_llm` wrapper with error handling, retries, and `LLM_MODE=live` | Raises on `400`/`401`/`404`, recovers `3` `429`s in `30` calls (`33` posts), flags `finish_reason="length"`, verifies stateless memory |
| [x] | Compare weak, zero-shot, and few-shot ticket classification | Weak `0/146`, zero-shot `123/146` (`84.25%`), few-shot `142/146` (`97.26%`), `18` recovered `429`s → `data/ticket_classification.csv` |
| [x] | Run Pydantic extraction with retry loop & `manual_review` fallback | `118` attempt-1 valid, `28` retry valid, `4` `manual_review` (`16` JSON / `16` schema first-try fails) → `data/ticket_extractions.jsonl` |
| [x] | Evaluate Chroma `ONNXMiniLM_L6_V2` RAG (`400/60` vs `200/30`) | `13` chunks (`400/60`), `12/12` top-1 & top-3 hits (`9/12` kw), threshold `0.319`, `12/12` grounded, `4/4` fallbacks → `data/rag_eval.csv` |
| [x] | Generate validated retention briefs for all 15 priority subscribers | `15/15` briefs pass Pydantic, `joblib` re-score (`< 1e-4`), and policy rules (`14` High, `1` Medium) → `data/retention_briefs.jsonl` |



## 6. Cross-Part Integration & Final Submission Gate
| Status | Integration / Submission Check | Verified |
| :---: | :--- | :---: |
| [x] | **Part A → Part B**: `part_b_churn.py` reads cleaned tables from `data/tataplay.db` | Yes |
| [x] | **Part B → Part C**: `part_c_segments.py` reads `data/test_scores.csv` and ranks revenue at risk | Yes |
| [x] | **Parts A + B + C → Part D**: `part_d_llm.py` reads `tataplay.db`, `models/churn_model.joblib`, `segments.csv`, and `retention_priority.csv` | Yes |
| [x] | All four scripts stay concise (`< 200` lines each) and run end to end cleanly | Yes |
| [x] | `README.md` has required sections in order with all tables, numbers, and 4 honest limitations | Yes |
| [ ] | Repository committed and pushed to public GitHub on branch `main` (no extra external links or media) | Pending |
