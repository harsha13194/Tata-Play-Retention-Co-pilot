# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements an end-to-end **Subscriber Retention & Support Copilot** on synthetic Tata Play TV and broadband data (`generate_data.py`) and an offline deterministic LLM stand-in (`mock_llm.py`). Each stage builds on the previous one:

- **Part A (`part_a_data.py`, `sql/queries.sql`)**: Audits raw CSV exports, cleans and standardizes them without leaking imputation, saves `data/clean/*.csv` and `data/tataplay.db`, and runs SQL validation queries.
- **Part B (`part_b_churn.py`, `features.py`)**: Computes recharge features as of `2026-03-31`, demonstrates target leakage, tunes Logistic Regression and Random Forest with 5-fold CV, selects the alert threshold by expected business cost (`INR 1,200` missed churner vs `INR 300` needless offer), and writes `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C (`part_c_segments.py`)**: Clusters subscribers into `K = 4` behavioural segments (`outputs/segments.csv`), models next-cycle spend under collinearity using Ridge and Lasso, and exports the top 15 revenue-at-risk subscribers (`outputs/retention_priority.csv`).
- **Part D (`llm_client.py`, `part_d_llm.py`, `copilot.py`)**: Wraps `mock_llm.py` (with an optional `LLM_MODE=live` switch), compares zero-shot vs few-shot ticket classification (`outputs/ticket_classification.csv`), validates structured extraction with Pydantic (`outputs/ticket_extractions.jsonl`), evaluates a ChromaDB (`ONNXMiniLM_L6_V2`) policy RAG pipeline (`outputs/rag_eval.csv`), and generates retention briefs (`outputs/retention_briefs.jsonl`).

### Project Structure

```text
Tata-Play-Retention-Co-pilot/
├── generate_data.py        # supplied unmodified
├── mock_llm.py             # supplied unmodified
├── features.py             # shared recharge feature builder (Part B & copilot.py)
├── part_a_data.py          # Part A: audit, clean, SQLite load, SQL queries
├── part_b_churn.py         # Part B: churn modelling & threshold selection
├── part_c_segments.py      # Part C: K-means segments, spend model, priority list
├── llm_client.py           # Part D: API client with retry & error handling
├── part_d_llm.py           # Part D: classification, Pydantic extraction, policy RAG
├── copilot.py              # Part D: end-to-end retention brief generator
├── sql/
│   └── queries.sql         # Q1-Q4 SQL queries
├── data/
│   ├── raw/                # generated raw CSVs
│   ├── policies/           # 5 policy text files
│   ├── clean/              # cleaned plans.csv, subscribers.csv, recharges.csv
│   └── tataplay.db         # SQLite database (plans, subscribers, recharges)
├── outputs/                # model, scores, segments, priority list, LLM outputs
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Reproduce

Run these commands in order from the repository root in PowerShell (or `source venv/bin/activate` on macOS/Linux). Verified with Python `3.12.12`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `pydantic 2.14.4`, `langchain-core 1.9.1`, `chromadb 1.5.9` (`ONNXMiniLM_L6_V2`), and `requests 2.34.2`.

1. **Create and activate the virtual environment**:
   ```powershell
   py -3.12 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Generate synthetic data and policy documents**:
   ```powershell
   python generate_data.py
   ```
   Expected final line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
4. **Run Part A (audit, clean, SQLite store, SQL queries)**:
   ```powershell
   python part_a_data.py
   ```
5. **Run Part B (churn modelling, CV tuning, threshold selection)**:
   ```powershell
   python part_b_churn.py
   ```
6. **Run Part C (K-means clustering, spend models, revenue at risk)**:
   ```powershell
   python part_c_segments.py
   ```
7. **Run Part D Tasks 1–4 (LLM client, classification, extraction, RAG)**:
   ```powershell
   python part_d_llm.py
   ```
8. **Run Part D Task 5 (Retention Copilot briefs)**:
   ```powershell
   python copilot.py
   ```

*(Optional live endpoint mode)*: Set `LLM_MODE=live` and `OPENROUTER_API_KEY=<your-key>` (keep keys in `.env`, which is listed in `.gitignore`) so `call_llm` in `llm_client.py` calls `requests.post` instead of `mock_llm.post`.

---

## Part A — Data Foundation: Audit, Clean, Store, Query

### Raw Audit

| Table | Shape | Exact Duplicates | Distinct Keys | Quality Issues Found |
| :--- | :--- | ---: | ---: | :--- |
| `subscribers.csv` | `(2415, 17)` | 15 | 2,400 | 99 blank `age`, 6 `age` outside `10–100`, 116 blank `payment_mode`, 22 raw `city` spellings, 6 raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr` |
| `recharges.csv` | `(13055, 6)` | 60 | 12,995 | 366 non-numeric `amount_inr` strings (such as `INR 498`), 6 raw `status` spellings, 10 orphan `subscriber_id` rows |

Missing counts in raw `subscribers.csv` (`2,415` rows): `age` (`99`, `4.10%`), `payment_mode` (`116`, `4.80%`), `next_cycle_recharge_inr` (`516`, `21.37%`); all other columns have `0` (`0.00%`). Raw `recharges.csv` (`13,055` rows) has `0` (`0.00%`) missing cells.

### Cleaning Rules & Why Missing Values Stay Unfilled

We intentionally leave `104` missing `age` values and `114` missing `payment_mode` values as `NaN` in `data/clean/subscribers.csv` (and keep `next_cycle_recharge_inr` blank for churners). Filling missing values here would let validation and test rows influence medians or modes before the Part B split.

1. **Deduplicate `subscribers`**: Dropped `15` exact duplicate rows (`2,400` remain; `514` churned = `21.42%`).
2. **Standardize `city`**: Trimmed spaces, lowercased, and mapped `bangalore → Bengaluru`, `bombay → Mumbai`, `madras → Chennai`, `calcutta → Kolkata`, `new delhi → Delhi`, `hyd → Hyderabad`. Counts: `Mumbai 524`, `Delhi 436`, `Chennai 391`, `Bengaluru 386`, `Hyderabad 262`, `Pune 245`, `Kolkata 156`.
3. **Standardize `auto_renew`**: Mapped `y/yes → Yes`, `n/no → No`. Counts: `No 1,355`, `Yes 1,045`.
4. **Replace impossible `age` values**: Converted the `6` values outside `10–100` to `NaN`, leaving `104` missing `age` entries (`98` blank after deduplication + `6` out-of-range).
5. **Deduplicate and filter `recharges`**: Dropped `60` exact duplicate rows and `10` orphan rows (`12,985` remain).
6. **Clean `status`, `amount_inr`, and `recharge_date`**: Lowercased `status` (`success: 11,442`, `failed: 1,422`, `pending: 121`), rebuilt `364` text amounts from each subscriber's `monthly_recharge_inr`, and parsed `recharge_date` as `YYYY-MM-DD`. Total successful recharge amount: **INR 6,457,573**.

### SQLite Storage & Queries (`data/tataplay.db`, `sql/queries.sql`)

SQL checks confirmed `0` orphan recharges, `0` duplicate `subscriber_id` keys, and `0` duplicate `recharge_id` keys.

- **Q1 — Revenue by Plan (successful recharges)**:

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` check on `Premium`: `SUM = 1,471,199`, `AVG = 860.35`, `DISTINCT = 339`.

- **Q2 — Subscribers with no successful recharge**: `76` subscribers (`68` have `tenure_months = 0`). An `INNER JOIN` drops rows without a matching `status = 'success'` recharge, so it would silently hide both new joiners and failed-only accounts from retention reporting.
- **Q3 — City spend ranking**: Subscribers with `RANK() = 1`: `Bengaluru 10`, `Chennai 10`, `Delhi 5`, `Hyderabad 5`, `Kolkata 2`, `Mumbai 6`, `Pune 4` (while `ROW_NUMBER() = 1` is always `1` per city). Kolkata's first four rows: `TP00074` (`6,876`, `1 / 1 / 1`), `TP00917` (`6,876`, `1 / 1 / 2`), `TP00143` (`6,582`, `3 / 2 / 3`), `TP01355` (`6,582`, `3 / 2 / 4`). For "the top spender per city", `RANK()` (or `DENSE_RANK()`) is preferred over `ROW_NUMBER()` because tied top spenders should not be dropped arbitrarily by `subscriber_id` order.
- **Q4 — Running total for `TP00010`**: `5` successful recharges (`498` each on `2025-10-15`, `2025-12-15`, `2026-01-15`, `2026-02-15`, `2026-03-13`), ending at **INR 2,490**.

---

## Part B — Churn Prediction You Can Trust

### Problem Framing

| Question | Answer |
| :--- | :--- |
| Decision driven by prediction | Which subscribers to contact with retention offers before April 2026 |
| Who acts & what changes | Retention team contacts flagged subscribers instead of doing nothing or emailing everyone |
| Exact target column | `churned` (`1` if cancelled in April 2026, `0` otherwise) |
| Target type | Binary category (`514` of `2,400` = `21.42%` churners) |
| Cost of errors | Missed churner (FN) = **INR 1,200** lost revenue; needless offer (FP) = **INR 300** offer cost |

### Split Order, Leakage Check, and Preprocessing

The data was split strictly before any fitting:
1. **Test set (20%)**: `480` rows (`103` churners) locked away until final single-pass evaluation.
2. **Train (60%) / Validation (20%)**: `1,440` training rows (`308` churners) for fitting transformers and cross-validation; `480` validation rows (`103` churners) for diagnostics and threshold selection.
3. **Final test run**: Executed once after model and threshold choices were finalized. No imputer, scaler, encoder, or threshold search ever touched test rows.

- **Target leakage**: `closure_request_logged` and `next_cycle_recharge_inr` are recorded during or after cancellation, so neither exists on `2026-03-31`. Adding them pushed validation Random Forest accuracy to `0.983` and F1 to `0.961` (versus `0.823` and `0.514` without them), which would fail completely in production because those fields are unavailable ahead of time.
- **Preprocessing (`ColumnTransformer` fit on train only)**: Produced `31` encoded columns with `0` remaining NaNs, learned median `age = 38.0`, and learned `tenure_months` scaler mean `22.65` (versus `22.46` across all `2,400` rows, since training rows exclude validation and test subsets).

### Baselines, Overfitting Sweep, and Cross-Validation

- **Validation baselines**: Majority class (`always stays`): accuracy `0.785`, F1 `0.000`. Default `LogisticRegression(max_iter=1000)`: accuracy `0.833`, precision `0.646`, recall `0.495`, F1 `0.560`. Unrestricted `DecisionTreeClassifier`: train accuracy `1.000`, val F1 `0.459`. Default `RandomForestClassifier(100)`: train accuracy `1.000`, val F1 `0.514`.
- **`DecisionTree` depth sweep (`1..10`)**: Training accuracy rises steadily from `0.815` to `0.957`, while validation F1 peaks at depth `6` (`0.545`) and drops back to `0.440` at depth `10`. The widening gap shows greedy trees memorizing training noise past depth 6 rather than learning general churn patterns.

| `max_depth` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train Accuracy** | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| **Validation F1** | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

- **5-fold `StratifiedKFold` `GridSearchCV` (training rows only)**:
  - `LogisticRegression`: best `C=100`, CV F1 = `0.507` (std `0.035`).
  - `RandomForest`: `45` combinations (`225` fits), best `max_depth=8, max_features=5, n_estimators=100`, CV F1 = `0.439` (std `0.061`).
  - `LogisticRegression` has lower fold-to-fold standard deviation (`0.035` vs `0.061`), meaning its performance varies less when the training split changes.

### Cost-Optimal Thresholds & Test Results

Based on validation cost (`1200*FN + 300*FP`), `RandomForest` (`t=0.30`, **INR 53,100**) beat `LogisticRegression` (`t=0.20`, **INR 56,400**), so `RandomForest` was saved to `outputs/churn_model.joblib` (verified exact reload) and its test probabilities written to `outputs/test_scores.csv`.

| Policy / Model (Test Set, 480 rows) | Threshold | TN / FP / FN / TP | Precision | Recall | F1 | Total Cost (INR) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| No Action | — | 377 / 0 / 103 / 0 | — | 0.000 | 0.000 | 123,600 |
| Offer Everybody | — | 0 / 377 / 0 / 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| **Selected: RandomForest** | **0.30** | **310 / 67 / 29 / 74** | **0.525** | **0.718** | **0.607** | **54,900** |
| Tuned LogisticRegression | 0.20 | 275 / 102 / 17 / 86 | 0.457 | 0.835 | 0.591 | 51,000 |

*Selection note*: Random Forest won on validation cost (`INR 53,100` vs `INR 56,400`), which is the rule used before looking at the test set, and on test it hits recall `0.718`, F1 `0.607`, and `44.4%` of no-action cost (well below the `INR 74,160` cap). Logistic Regression is slightly easier to explain through linear weights, whereas Random Forest handles non-linear combinations (like high support calls paired with no auto-renew) while still giving clear top drivers for the retention desk.

**Model explanations**:
- Top 5 Random Forest features: `num__support_calls_90d` (`0.1961`, repeated complaints precede churn), `num__recency_days` (`0.0906`, stale recharges signal drop-off), `num__tenure_months` (`0.0818`, newer customers leave more often), `num__n_success_6m` (`0.0786`, consistent payments indicate habit), `num__hd_hours_per_week` (`0.0668`, higher HD usage signals engagement).
- Logistic Regression coefficient signs: `support_calls_90d` (`+1.075`, more calls increase churn risk), `tenure_months` (`-0.511`, longer tenure reduces churn risk), `n_failed_6m` (`+0.211`, payment failures raise churn risk).

---

## Part C — Segments, Spend Model and Revenue at Risk

### K-Means Clustering (`K = 2..8`)

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

`K=8` always has lower inertia than `K=2` because more centroids shrink average squared distance to the nearest centre. `K=2` scores highest on silhouette by making a simple high-vs-low usage split, but neither metric alone chooses `K` because `K=2` merges vulnerable newer accounts with steady budget users. Selecting **`K = 4`** at the elbow yields four distinct operational groups (`segment_id` values are unordered cluster labels).

### Segment Profiles (`K = 4`, `outputs/segments.csv`)

| Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Retention Strategy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.62% | Dedicated concierge & 24-hr technician SLA |
| **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Onboarding check-in, auto-renew setup & retention offer |
| **Loyal Mainstream** | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Annual renewal perks & HD/sports pack upsell |
| **Low-Engagement Budget** | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Affordable regional pack nudges & payment reminders |

**Hand assignment check**: Subscriber `(tenure=4, hours=15, monthly=520)` standardizes to `[-1.2063, -0.3226, -0.1429]`. Distances to centroids are `0.1529` (`At-Risk`), `1.7083` (`Low-Engagement Budget`), `2.0937` (`Loyal Mainstream`), and `3.1170` (`Premium`), matching `kmeans.predict` (`At-Risk`).

### Collinearity, Spend Regression & Revenue at Risk

- **Collinear pairs (`|r| > 0.90`)**: `hours–hd` (`0.979`), `hours–sports` (`0.947`), `hours–channels` (`0.938`), `hd–sports` (`0.927`), `hd–channels` (`0.921`).
- **Spend models (`1,508` train / `378` test active accounts)**:
  - `LinearRegression`: test `R² = 0.99300`, `MAE = 20.16`, `RMSE = 24.70`
  - `Ridge` (`alpha = 0.01`, CV `R² = 0.99411`): test `R² = 0.99300`, `MAE = 20.16`, `RMSE = 24.70`
  - `Lasso` (`alpha = 0.1`, CV `R² = 0.99412`): test `R² = 0.99303`, `MAE = 20.11`, `RMSE = 24.65`
- **Lasso zeroed features**: `tenure_months`, `hours_watched_per_week`, `channels_watched`. Because `hours_watched_per_week` and `channels_watched` share over `0.92` correlation with `hd_hours_per_week` and `sports_hours_per_week`, Lasso's L1 penalty sets those redundant predictors to zero and keeps the variables directly driving the next bill.
- **Subsample stability (`hours_watched_per_week` standardized coef)**: `LinearRegression` std `1.945` (`ddof=0`) / `2.175` (`ddof=1`) vs `Ridge(alpha=30)` std `0.896` (`ddof=0`) / `1.001` (`ddof=1`). Individual unregularized OLS weights fluctuate heavily across subsamples when predictors are correlated, so single coefficients should not be treated as standalone causal effects.
- **Top 15 revenue at risk (`outputs/retention_priority.csv`)**: Total revenue at risk for the top 15 test subscribers is **INR 8,716.53**, and **12 of the 15** actually churned (`80%` vs `21.4%` overall). Because this list uses held-out test subscribers whose outcomes are already known, it illustrates the ranking workflow rather than acting as a live forward-looking evaluation.

---

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. LLM Client (`llm_client.py`)

Verified after `mock_llm.reset()`:
- Empty `messages` returns `400`, missing `Authorization` header returns `401`, and a wrong URL returns `404` without retrying.
- `max_tokens=3` sets `finish_reason="length"` and prints a truncation note.
- `"What is my name?"` alone gets `"I do not know your name."`, while including `"My name is Asha."` in message history gets `"Your name is Asha."`.
- A 30-call loop hits `3` `429` rate limits that exponential backoff (`0.05 * 2**n`) recovers from, making `33` total calls to `mock_llm.post`.

### 2. Ticket Classification (`outputs/ticket_classification.csv`, 146 readable tickets)

| Prompt | Valid Outputs | Correct | Accuracy | Recovered 429s |
| :--- | ---: | ---: | ---: | ---: |
| Weak | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-shot (13 examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

The four tickets missed by few-shot (`T0041`, `T0094`, `T0110`, `T0136`) all mention **two intents** (for example, `"I do not want to cancel, but there is no signal"`). Adding mixed-intent contrast examples and explicit negation rules to the system prompt would fix them. Chain-of-thought prompting pays off on multi-step math or logic puzzles, whereas single-turn label assignment does not need the extra token overhead.

### 3. Structured Extraction (`outputs/ticket_extractions.jsonl`, 150 tickets)

- Hand-made `TicketRecord` checks: `urgency="3"` coerces to `int(3)`; `urgency=9` raises `ValidationError` (`less_than_equal`); `category="refund"` raises `ValidationError` (`literal_error`).
- Batch outcomes: **`118`** valid on first try, **`28`** valid after 1 retry, **`4`** flagged `manual_review` (the four `...` tickets); `23` rate limits recovered.
- First-attempt failures (`32` total): `16` invalid JSON (`12` prose-wrapped + `4` unreadable) and `16` schema errors (`6` `urgency=7`, `10` invalid `category`). Among the `146` valid records, `31` have `wants_refund=true` and `75` have `subscriber_id=null`. In production, `manual_review` items go to a human support queue with the raw text intact instead of halting batch processing.

### 4. Policy RAG (`outputs/rag_eval.csv`)

- **Embeddings**: ChromaDB `ONNXMiniLM_L6_V2()` (`all-MiniLM-L6-v2` without PyTorch) with cosine distance (`similarity = 1 - distance`).
- **Chunking (`400 / 60`)**: `13` chunks (`cancellation 2`, `plan_change 3`, `recharge_and_refund 3`, `retention_offers 3`, `technical_support 2`).
- **Retrieval (`16` eval questions)**: `12 / 12` top-3 and `12 / 12` top-1 file hits (keyword baseline: `9 / 12`). Dense embeddings beat keyword overlap because they match paraphrases such as `"breaking up"` ↔ `"pixelation"` and `"cheaper"` ↔ `"downgrade"`.
- **Threshold calibration**: Answerable top-1 similarities range from `0.334` to `0.637` (mean `0.514`); unanswerable ones are `0.069`, `-0.047`, `0.295`, and `0.304` (*"Is international roaming available on the mobile app?"* scores `0.304` due to `"mobile app"` word overlap). The midpoint threshold **`0.319`** leaves a narrow **`0.030`** margin.
- **Grounded vs ungrounded**: Grounded prompt + threshold hits **`12 / 12`** expected facts and **`4 / 4`** exact fallback sentences (`"I don't have enough information to answer that."`), while the ungrounded prompt invents the same answer (`INR 500` / `3 working days`) for all 16 questions.
- **Chunk size (`200 / 30`)**: Creates `25` chunks, lowers top-3 fact presence to **`11 / 12`**, and cuts grounded accuracy to **`8 / 12`** because short chunks split policy rules away from their conditions.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`, 15 priority subscribers)

All **`15 / 15`** briefs passed Pydantic validation (`RetentionBrief`), `joblib` re-score assertions against `outputs/test_scores.csv` (`< 1e-4`), and policy-source consistency checks (`retention_offers_policy.txt` on all 15):

- **Risk band counts**: `High: 14`, `Medium: 1` (`TP01015` scores `0.4021` ≥ `0.40`).

| Risk Band & Condition | Policy Rule (`retention_offers_policy.txt`) | Priority Count |
| :--- | :--- | ---: |
| `High` + `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension | 4 |
| `High` + `tenure_months >= 12` (else) | 15% loyalty discount on next 3 recharges | 4 |
| `High` + `tenure_months < 12` (else) | Free add-on pack for 2 months | 6 |
| `Medium` / `Low` | No retention offer applies; keep monitoring | 1 |

---

## Limitations and Next Steps

1. **Synthetic single-window data**: Data covers one 6-month window ending `2026-03-31` and misses real seasonal shifts (such as sports-season spikes). Next step: backtest on multi-quarter historical snapshots.
2. **Offline mock LLM**: `mock_llm.py` uses deterministic keyword and regex rules rather than real language understanding. Next step: run regression checks against a live model (`LLM_MODE=live`) using human-reviewed tickets.
3. **Test-set priority list**: `outputs/retention_priority.csv` scores held-out test rows whose churn outcome is already known to demonstrate the method. Production use requires scoring active, unlabelled subscribers weekly.
4. **Narrow retrieval margin (`0.030`)**: Only `0.030` cosine similarity separates the weakest answerable question (`0.334`) from the closest out-of-scope question (`0.304`). Next step: add a cross-encoder reranker or an explicit out-of-scope gate before generation.
