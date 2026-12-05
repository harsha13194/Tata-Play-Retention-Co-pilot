"""Part D (Tasks 1-4): LLM client demos, ticket classification, Pydantic extraction, and Policy RAG."""

import json
from pathlib import Path
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_langchain, call_llm, get_stats, reset_stats

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
POL_DIR = ROOT / "data" / "policies"
OUT_DIR = ROOT / "outputs"
VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


class TicketRecord(BaseModel):
    """Validated schema for extracted support ticket fields."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def parse_with_retry(convo, parser, validator=None):
    """Call the LLM and parse output with Pydantic, retrying up to 2 times on error."""
    first_err = None
    for attempt in range(1, 4):
        raw = call_langchain(convo)
        try:
            parsed = parser.parse(raw)
            if validator is not None:
                validator(parsed)
            return parsed, attempt, first_err
        except (OutputParserException, ValidationError, ValueError) as exc:
            if attempt == 1:
                try:
                    json.loads(raw)
                    first_err = "schema"
                except json.JSONDecodeError:
                    first_err = "json"
            convo.append(AIMessage(content=raw))
            convo.append(HumanMessage(content=f"VALIDATION ERROR: {exc}"))
    return None, 3, first_err


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(size=400, overlap=60, name="policies"):
    """Load policy text files, chunk them, and store embeddings in Chroma with cosine distance."""
    client = chromadb.Client()
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    ef = embedding_functions.ONNXMiniLM_L6_V2()
    collection = client.create_collection(
        name=name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids, docs, metas = [], [], []
    per_file = {}
    for path in sorted(POL_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        per_file[path.name] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{path.name}::{idx}")
            docs.append(chunk)
            metas.append({"source": path.name, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, len(docs), per_file


def retrieve_policy(collection, query, k=3):
    """Retrieve the top-k matching policy chunks with cosine similarity (1 - distance)."""
    res = collection.query(query_texts=[query], n_results=k)
    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return results


def demo_client():
    """Task 1: Verify 400/401/404 handling, max_tokens truncation, memory, and 429 retries."""
    errors = {}
    for code, msgs, kw in [
        ("400", [], {}),
        ("401", [{"role": "user", "content": "Hi"}], {"api_key": ""}),
        ("404", [{"role": "user", "content": "Hi"}], {"url": "https://example.com/bad"}),
    ]:
        mock_llm.reset()
        try:
            call_llm(msgs, **kw)
        except RuntimeError as exc:
            errors[code] = str(exc)
    print(f"LLM error handling: 400 -> {errors['400']}, 401 -> {errors['401']}, 404 -> {errors['404']}")

    mock_llm.reset()
    reset_stats()
    short_reply = call_llm([{"role": "user", "content": "Tell me what you can do."}], max_tokens=3)
    assert get_stats()["last_finish_reason"] == "length"
    print(f"Truncation check (max_tokens=3): {short_reply!r} (finish_reason='length')")

    mock_llm.reset()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    assert no_mem == "I do not know your name." and "Asha" in with_mem
    print(f"Memory check: alone={no_mem!r} | with_history={with_mem!r}")

    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"ping {i}"}])
    assert get_stats()["rate_limits"] == 3 and mock_llm._state["calls"] == 33
    print(f"Rate-limit loop: recovered=3, total_post_calls={mock_llm._state['calls']}")


def classify_tickets():
    """Task 2: Compare weak, strong zero-shot, and 13-shot classification prompts."""
    print("\n== Task 2: Ticket Classification ==")
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the ticket into exactly one of: billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create new labels."
    )
    example_block = "\n".join(f"Ticket: {r['text']}\nLabel: {r['label']}" for _, r in examples.iterrows())
    few_sys = f"{zero_sys}\n\n{example_block}"

    preds = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        reset_stats()
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=sys_prompt),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | call_langchain | StrOutputParser()
        preds[name] = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        valid_cnt = sum(p in VALID_LABELS for p in preds[name])
        correct_cnt = sum(p == t for p, t in zip(preds[name], readable["true_category"]))
        acc = correct_cnt / len(readable) * 100
        print(f"  {name:9s}: valid={valid_cnt}/146, correct={correct_cnt}/146 ({acc:.2f}%), 429s={get_stats()['rate_limits']}")

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": preds["zero_shot"],
        "few_shot": preds["few_shot"],
    })
    out_df.to_csv(OUT_DIR / "ticket_classification.csv", index=False)
    print(f"ticket {readable.iloc[0]['ticket_id']} -> category: {preds['few_shot'][0]}")

    missed = readable[out_df["few_shot"].values != readable["true_category"].values].copy()
    missed["pred"] = out_df.loc[out_df["few_shot"] != out_df["true_category"], "few_shot"].values
    for _, row in missed.iterrows():
        print(f"  missed {row['ticket_id']} ({row['true_category']} -> {row['pred']}): {row['text']}")


def extract_tickets():
    """Task 3: Run Pydantic extraction with retry and manual_review fallback."""
    print("\n== Task 3: Structured Pydantic Extraction ==")
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"  pydantic coercion urgency='3' -> {coerced.urgency!r} ({type(coerced.urgency).__name__})")
    for bad in [
        {"category": "billing", "urgency": 9, "wants_refund": False},
        {"category": "refund", "urgency": 2, "wants_refund": True},
    ]:
        try:
            TicketRecord(**bad)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"  pydantic error: field={err['loc']}, type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract ticket fields.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    mock_llm.reset()
    reset_stats()

    a1_valid = 0
    retry_valid = 0
    manual_review = 0
    json_fails = 0
    schema_fails = 0
    wants_refund_cnt = 0
    null_id_cnt = 0
    sample_json = None

    with open(OUT_DIR / "ticket_extractions.jsonl", "w", encoding="utf-8") as fout:
        for _, row in tickets.iterrows():
            convo = list(prompt.invoke({"ticket_text": row["text"]}).to_messages())
            rec, attempts, first_err = parse_with_retry(convo, parser)

            if first_err == "json":
                json_fails += 1
            elif first_err == "schema":
                schema_fails += 1

            if rec is not None:
                if attempts == 1:
                    a1_valid += 1
                else:
                    retry_valid += 1
                wants_refund_cnt += int(rec.wants_refund)
                null_id_cnt += int(rec.subscriber_id is None)
                status = "valid"
                rec_json = rec.model_dump_json()
                if sample_json is None:
                    sample_json = rec_json
            else:
                manual_review += 1
                status = "manual_review"
                rec_json = "null"

            line = (
                f'{{"ticket_id": {json.dumps(row["ticket_id"])}, "status": {json.dumps(status)}, '
                f'"attempts": {attempts}, "record": {rec_json}}}\n'
            )
            fout.write(line)

    print(
        f"extraction -> {sample_json}  (valid={a1_valid}+{retry_valid}, manual={manual_review}, "
        f"fail=json:{json_fails}/schema:{schema_fails}, refund={wants_refund_cnt}, "
        f"null_id={null_id_cnt}, 429s={get_stats()['rate_limits']})"
    )


def rag_assistant():
    """Task 4: Chunk policy docs, evaluate Chroma retrieval, calibrate threshold, and compare sizes."""
    print("\n== Task 4: Policy RAG Evaluation ==")
    eval_df = pd.read_csv(RAW_DIR / "policy_eval.csv").fillna("")
    pol_words = {
        p.name: set(re.findall(r"[a-z]+", p.read_text(encoding="utf-8").lower())) - mock_llm.STOP
        for p in sorted(POL_DIR.glob("*.txt"))
    }

    col, n400, per_file_400 = build_policy_collection(400, 60, "policies_400_60")
    print(f"Chunks (400/60): total={n400}, per_file={per_file_400}")

    ans_sims, unans_sims, cache = [], [], []
    top1_hits = 0
    top3_hits = 0
    kw_hits = 0

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp = row["expected_file"]
        chunks = retrieve_policy(col, q, k=3)
        hit3 = exp in [c["source"] for c in chunks] if exp else False
        cache.append((chunks[0]["source"], chunks[0]["similarity"], hit3))

        if exp:
            ans_sims.append(chunks[0]["similarity"])
            top1_hits += int(chunks[0]["source"] == exp)
            top3_hits += int(hit3)
            q_words = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
            best_kw = max(sorted(pol_words), key=lambda f: len(q_words & pol_words[f]))
            kw_hits += int(best_kw == exp)
        else:
            unans_sims.append(chunks[0]["similarity"])

    thresh = round((min(ans_sims) + max(unans_sims)) / 2, 3)
    print(f"Retrieval: top1={top1_hits}/12, top3={top3_hits}/12, kw_baseline={kw_hits}/12")
    print(f"Answerable sim: {min(ans_sims):.3f}..{max(ans_sims):.3f} (mean={sum(ans_sims)/len(ans_sims):.3f})")
    print(f"Unanswerable sims: {[round(s, 3) for s in unans_sims]} | threshold={thresh:.3f}")

    def answer_question(collection, question, cutoff, grounded=True):
        chunks = retrieve_policy(collection, question, k=3)
        if grounded and chunks[0]["similarity"] < cutoff:
            return "I don't have enough information to answer that.", []
        ctx = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
        user_msg = f"CONTEXT:\n{ctx}\n\nQUESTION:\n{question}"
        if grounded:
            sys_msg = (
                "POLICY ASSISTANT. Answer the question using only the context below. "
                "Say you do not have enough information otherwise."
            )
        else:
            sys_msg = "POLICY ASSISTANT. Answer the question."
        reply = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}])
        return reply, [c["source"] for c in chunks]

    mock_llm.reset()
    rows = []
    grounded_facts = 0
    fallbacks = 0
    for i, row in eval_df.iterrows():
        q = row["question"]
        exp = row["expected_file"]
        fact = row["expected_fact"]
        s1, sim1, h3 = cache[i]
        g_ans, _ = answer_question(col, q, thresh, grounded=True)
        u_ans, _ = answer_question(col, q, thresh, grounded=False)

        if exp and fact.lower() in g_ans.lower():
            grounded_facts += 1
        if not exp and g_ans == "I don't have enough information to answer that.":
            fallbacks += 1

        rows.append({
            "question": q,
            "expected_file": exp,
            "top1_source": s1,
            "top1_similarity": round(sim1, 4),
            "hit_at_3": h3,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(rows).to_csv(OUT_DIR / "rag_eval.csv", index=False)
    print(f"policy matched: {rows[0]['top1_source']}  answer: {rows[0]['grounded_answer']}")
    print(f"Grounded facts={grounded_facts}/12, unanswerable fallbacks={fallbacks}/4")

    col200, n200, _ = build_policy_collection(200, 30, "policies_200_30")
    mock_llm.reset()
    ans_eval = eval_df[eval_df["expected_file"] != ""]
    top3_200 = sum(
        any(r["expected_fact"].lower() in c["text"].lower() for c in retrieve_policy(col200, r["question"], 3))
        for _, r in ans_eval.iterrows()
    )
    g200 = sum(
        r["expected_fact"].lower() in answer_question(col200, r["question"], 0.0, True)[0].lower()
        for _, r in ans_eval.iterrows()
    )
    print(f"Chunk comparison 200/30: chunks={n200}, top3_fact_hits={top3_200}/12, grounded_hits={g200}/12")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_client()
    classify_tickets()
    extract_tickets()
    rag_assistant()


if __name__ == "__main__":
    main()
