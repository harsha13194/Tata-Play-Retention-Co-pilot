
import json, os, re, sqlite3, time
from pathlib import Path
from typing import Literal, Optional
import chromadb, joblib, mock_llm, numpy as np, pandas as pd, requests
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from part_b_churn import FEATURE_COLUMNS, build_feature_table

ROOT = Path(__file__).resolve().parent
DATA_DIR, RAW_DIR, POL_DIR = ROOT / "data", ROOT / "data" / "raw", ROOT / "data" / "policies"
DB_PATH, MODEL_PATH = DATA_DIR / "tataplay.db", ROOT / "models" / "churn_model.joblib"
VALID_LABELS, _stats = {"billing", "signal", "plan_change", "cancellation"}, {"rate_limits": 0, "last_finish_reason": None}
def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Call mock_llm (or OpenRouter when LLM_MODE=live) with exponential backoff on 429."""
    live = os.environ.get("LLM_MODE", "mock").strip().lower() == "live"
    post_fn = requests.post if live else mock_llm.post
    target_url = url or os.environ.get("LLM_URL", mock_llm.URL)
    token = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "" if live else "mock-key")
    headers = {"Authorization": f"Bearer {token}" if token else "", "Content-Type": "application/json"}
    payload = {"model": "openai/gpt-4o-mini", "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(4):
        resp = post_fn(target_url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            _stats["last_finish_reason"] = choice.get("finish_reason")
            if _stats["last_finish_reason"] == "length":
                print("  [note] response truncated (finish_reason='length')")
            return choice["message"]["content"]
        if resp.status_code == 429:
            _stats["rate_limits"] += 1
            if attempt < 3:
                time.sleep(0.05 * (2 ** attempt))
                continue
        raise RuntimeError(f"{resp.status_code}: {resp.json()['error']['message']}")
def call_langchain(prompt_value, temperature=0.0, max_tokens=300):
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
    return call_llm([{"role": roles.get(m.type, m.type), "content": m.content} for m in msgs], temperature, max_tokens)
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str
def parse_with_retry(convo, parser, validator=None):
    first_err = None
    for attempt in range(1, 4):
        raw = call_langchain(convo)
        try:
            parsed = parser.parse(raw)
            if validator: validator(parsed)
            return parsed, attempt, first_err
        except (OutputParserException, ValidationError, ValueError) as exc:
            if attempt == 1: first_err = "schema" if raw.lstrip().startswith("{") else "json"
            convo.extend([AIMessage(content=raw), HumanMessage(content=f"VALIDATION ERROR: {exc}")])
    return None, 3, first_err

def build_policy_collection(size=400, overlap=60, name="policies"):
    client = chromadb.Client()
    if name in [c.name for c in client.list_collections()]: client.delete_collection(name)
    col = client.create_collection(name=name, embedding_function=embedding_functions.ONNXMiniLM_L6_V2(), metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for path in sorted(POL_DIR.glob("*.txt")):
        text, start, idx = path.read_text(encoding="utf-8").strip(), 0, 0
        while start + overlap < len(text):
            ids.append(f"{path.name}::{idx}")
            docs.append(text[start : start + size])
            metas.append({"source": path.name, "chunk": idx})
            start += size - overlap
            idx += 1
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, len(docs)
def retrieve_policy(col, query, k=3):
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": float(1.0 - d), "text": t} for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
def demo_client():
    def catch(msgs, **kw):
        mock_llm.reset()
        try: call_llm(msgs, **kw)
        except RuntimeError as exc: return str(exc)
    print(f"LLM error handling: 400 -> {catch([])}, 401 -> {catch([{'role': 'user', 'content': 'Hi'}], api_key='')}, 404 -> {catch([{'role': 'user', 'content': 'Hi'}], url='https://example.com/bad')}")
    mock_llm.reset()
    call_llm([{"role": "user", "content": "Tell me what you can do."}], max_tokens=3)
    assert _stats["last_finish_reason"] == "length"
    mock_llm.reset()
    assert call_llm([{"role": "user", "content": "What is my name?"}]) == "I do not know your name."
    assert "Asha" in call_llm([{"role": "user", "content": "My name is Asha."}, {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    _stats["rate_limits"] = 0
    for i in range(30): call_llm([{"role": "user", "content": f"ping {i}"}])
    assert _stats["rate_limits"] == 3 and mock_llm._state["calls"] == 33
def classify_tickets():
    readable = pd.read_csv(RAW_DIR / "tickets.csv")
    readable = readable[readable["text"].str.strip() != "..."].copy()
    ex = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    weak = "TICKET CLASSIFIER. Classify the ticket."
    zero = "TICKET CLASSIFIER. Classify into one of: billing, signal, plan_change, cancellation. Respond with only the label and do not create new labels."
    few = zero + "\n\n" + "\n".join(f"Ticket: {r['text']}\nLabel: {r['label']}" for _, r in ex.iterrows())
    preds = {}
    for name, sys_prompt in [("weak", weak), ("zero_shot", zero), ("few_shot", few)]:
        mock_llm.reset()
        _stats["rate_limits"] = 0
        chain = ChatPromptTemplate.from_messages([SystemMessage(content=sys_prompt), ("human", "{ticket_text}")]) | call_langchain | StrOutputParser()
        preds[name] = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        acc = sum(p == t for p, t in zip(preds[name], readable["true_category"])) / len(readable) * 100
        print(f"  classify[{name:9s}]: valid={sum(p in VALID_LABELS for p in preds[name])}/146, acc={acc:.2f}%, 429s={_stats['rate_limits']}")
    pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"], "zero_shot": preds["zero_shot"], "few_shot": preds["few_shot"]}).to_csv(DATA_DIR / "ticket_classification.csv", index=False)
    print(f"ticket {readable.iloc[0]['ticket_id']} -> category: {preds['few_shot'][0]}")
def extract_tickets():
    print("  pydantic coercion urgency='3' ->", TicketRecord(category="billing", urgency="3", wants_refund=True).urgency)
    for bad in [{"category": "billing", "urgency": 9, "wants_refund": False}, {"category": "refund", "urgency": 2, "wants_refund": True}]:
        try: TicketRecord(**bad)
        except ValidationError as exc: print("  pydantic error:", exc.errors()[0]["loc"], exc.errors()[0]["type"])
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([("system", "TICKET EXTRACTOR. Extract fields.\n{format_instructions}"), ("human", "{ticket_text}")]).partial(format_instructions=parser.get_format_instructions())
    mock_llm.reset()
    _stats["rate_limits"] = 0
    c, sample = {"a1": 0, "retry": 0, "manual": 0, "json": 0, "schema": 0, "refund": 0, "null": 0}, None
    with open(DATA_DIR / "ticket_extractions.jsonl", "w", encoding="utf-8") as fout:
        for _, row in pd.read_csv(RAW_DIR / "tickets.csv").iterrows():
            rec, attempts, ferr = parse_with_retry(list(prompt.invoke({"ticket_text": row["text"]}).to_messages()), parser)
            if ferr: c[ferr] += 1
            c["a1" if rec and attempts == 1 else ("retry" if rec else "manual")] += 1
            if rec:
                c["refund"] += int(rec.wants_refund)
                c["null"] += int(rec.subscriber_id is None)
                sample = sample or rec.model_dump_json()
            status, rec_json = ("valid", rec.model_dump_json()) if rec else ("manual_review", "null")
            fout.write(f'{{"ticket_id": {json.dumps(row["ticket_id"])}, "status": {json.dumps(status)}, "attempts": {attempts}, "record": {rec_json}}}\n')
    print(f"extraction -> {sample}  (valid={c['a1']}+{c['retry']}, manual={c['manual']}, fail=json:{c['json']}/schema:{c['schema']}, refund={c['refund']}, null_id={c['null']}, 429s={_stats['rate_limits']})")
def rag_assistant():
    eval_df = pd.read_csv(RAW_DIR / "policy_eval.csv").fillna("")
    pol_words = {p.name: set(re.findall(r"[a-z]+", p.read_text(encoding="utf-8").lower())) - mock_llm.STOP for p in sorted(POL_DIR.glob("*.txt"))}
    col, n400 = build_policy_collection(400, 60, "policies_400_60")
    cache = [(retrieve_policy(col, r["question"], 3), r["expected_file"]) for _, r in eval_df.iterrows()]
    ans_sims = [ch[0]["similarity"] for ch, exp in cache if exp]
    unans_sims = [ch[0]["similarity"] for ch, exp in cache if not exp]
    kw_hits = sum(max(pol_words, key=lambda f: len((set(re.findall(r"[a-z]+", r["question"].lower())) - mock_llm.STOP) & pol_words[f])) == r["expected_file"] for _, r in eval_df[eval_df["expected_file"] != ""].iterrows())
    thresh = round((min(ans_sims) + max(unans_sims)) / 2, 3)

    def ask(collection, question, cutoff, grounded=True):
        chunks = retrieve_policy(collection, question, 3)
        if grounded and chunks[0]["similarity"] < cutoff:
            return "I don't have enough information to answer that."
        ctx = "\n\n".join(f"[{ch['source']}]\n{ch['text']}" for ch in chunks)
        sys_msg = "POLICY ASSISTANT. Answer using only the context below." if grounded else "POLICY ASSISTANT. Answer the question."
        return call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION:\n{question}"}])

    mock_llm.reset()
    rows = [{"question": r["question"], "expected_file": r["expected_file"], "top1_source": cache[i][0][0]["source"], "top1_similarity": round(cache[i][0][0]["similarity"], 4), "hit_at_3": (r["expected_file"] in [ch["source"] for ch in cache[i][0]]) if r["expected_file"] else False, "grounded_answer": ask(col, r["question"], thresh, True), "ungrounded_answer": ask(col, r["question"], thresh, False)} for i, r in eval_df.iterrows()]
    pd.DataFrame(rows).to_csv(DATA_DIR / "rag_eval.csv", index=False)
    print(f"policy matched: {rows[0]['top1_source']}  answer: {rows[0]['grounded_answer']}")
    col200, n200 = build_policy_collection(200, 30, "policies_200_30")
    mock_llm.reset()
    ans_eval = eval_df[eval_df["expected_file"] != ""]
    top3_200 = sum(any(r["expected_fact"].lower() in ch["text"].lower() for ch in retrieve_policy(col200, r["question"], 3)) for _, r in ans_eval.iterrows())
    g200 = sum(r["expected_fact"].lower() in ask(col200, r["question"], 0.0, True).lower() for _, r in ans_eval.iterrows())
    print(f"  rag summary: kw={kw_hits}/12, chunks(400/60)={n400}, thresh={thresh:.3f}, chunks(200/30)={n200}, top3_200={top3_200}/12, grounded_200={g200}/12")
    return col
def retention_copilot(col):
    priority, segments = pd.read_csv(DATA_DIR / "retention_priority.csv"), pd.read_csv(DATA_DIR / "segments.csv").set_index("subscriber_id")
    model, valid_files, parser = joblib.load(MODEL_PATH), {p.name for p in POL_DIR.glob("*.txt")}, PydanticOutputParser(pydantic_object=RetentionBrief)
    mock_llm.reset()
    count = 0
    with sqlite3.connect(DB_PATH) as conn, open(DATA_DIR / "retention_briefs.jsonl", "w", encoding="utf-8") as fout:
        for _, row in priority.iterrows():
            sid, csv_prob = row["subscriber_id"], float(row["churn_probability"])
            feats = build_feature_table(pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(sid,)), pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(sid,))).replace({None: np.nan})
            assert abs(csv_prob - float(model.predict_proba(feats[FEATURE_COLUMNS])[:, 1][0])) < 1e-4
            band = "High" if csv_prob >= 0.40 else ("Medium" if csv_prob >= 0.20 else "Low")
            ten, nf, seg = int(feats["tenure_months"].iloc[0]), int(feats["n_failed_6m"].iloc[0]), str(segments.loc[sid, "segment_name"])
            ctx = "\n\n".join(f"[{ch['source']}]\n{ch['text']}" for ch in retrieve_policy(col, f"retention offer for a {band} risk subscriber with {ten} months tenure and {nf} failed recharges", 3))
            convo = [SystemMessage(content=f"RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n{parser.get_format_instructions()}"), HumanMessage(content=f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {ten}\nfailed_recharges_6m: {nf}\nsegment: {seg}\n\nPOLICY CONTEXT:\n{ctx}")]
            def check_brief(b):
                if b.subscriber_id != sid or b.risk_band != band or b.policy_source not in valid_files: raise ValueError("Mismatch")
            obj, _, _ = parse_with_retry(convo, parser, check_brief)
            assert obj is not None
            fout.write(json.dumps({"subscriber_id": sid, "churn_probability": round(csv_prob, 6), "risk_band": band, "tenure_months": ten, "failed_recharges_6m": nf, "segment": seg, "brief": json.loads(obj.model_dump_json())}) + "\n")
            count += 1
    print(f"final: recommendations generated for {count}/{len(priority)} customers")
if __name__ == "__main__":
    demo_client()
    classify_tickets()
    extract_tickets()
    retention_copilot(rag_assistant())
