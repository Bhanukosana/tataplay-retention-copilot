"""copilot.py -- the Retention Copilot (Part D, task 5).

build_brief(subscriber_id) reads the facts of one subscriber from the SQLite database (Part A), rebuilds the full
feature row with features.py (Part B), re-scores it with the saved model, reads the segment (Part C), retrieves policy
text (task 4), asks the model for a JSON brief, validates it with Pydantic (retry on failure) and runs consistency checks.
Run `python copilot.py` to produce outputs/retention_briefs.jsonl for the 15 subscribers of outputs/retention_priority.csv."""
import glob
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

import features
import llm_client
import mock_llm
import rag

DB_PATH = "data/tataplay.db"
MAX_RETRIES = 2
ROLE = {"system": "system", "human": "user", "ai": "assistant"}
LAST = {"reply": ""}                       # raw reply of the most recent model call, fed back to the model on a retry
_CACHE = {}                                # the model, segments, index and chain are loaded once


class RetentionBrief(BaseModel):
    """The validated brief the model must return for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(probability):
    """High if the churn probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    return "Medium" if probability >= 0.20 else "Low"


def llm_step(prompt_value):
    """Middle step of the chain: convert the prompt value to API messages, call the model, remember and return the reply."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    LAST["reply"] = llm_client.call_llm(messages)
    return LAST["reply"]


def _resources():
    """Load (once) the saved churn model, the segments, the policy index, the real policy file names and the chain."""
    if not _CACHE:
        parser = PydanticOutputParser(pydantic_object=RetentionBrief)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "RETENTION BRIEF. Reply with one JSON object only. Use only the policy context provided; "
                       "do not invent policy.\n{format_instructions}"),
            ("human", "{facts_message}"),
            MessagesPlaceholder("history", optional=True),
        ]).partial(format_instructions=parser.get_format_instructions())
        _CACHE.update(
            model=joblib.load("outputs/churn_model.joblib"),
            segments=pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"],
            priority=pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")["churn_probability"],
            index=rag.PolicyIndex(400, 60),
            policy_files={os.path.basename(p) for p in glob.glob(os.path.join(rag.POLICY_DIR, "*.txt"))},
            chain=prompt | llm_step | parser)
    return _CACHE


def _no_none(df):
    """SQLite hands back missing text as Python None; turn it into NaN so the pipeline treats it as MISSING and not as a category."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].where(df[col].notna(), np.nan)
    return df


def feature_row(subscriber_id, con):
    """Build the one-row feature table of a subscriber from the database with the SAME function used to train the model."""
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(subscriber_id,))
    return _no_none(features.add_recharge_features(subs, rech))


def facts_message(f, chunks):
    """The exact user message: FACTS, a blank line, then POLICY CONTEXT with each chunk preceded by [file name]."""
    return ("FACTS:\n"
            f"subscriber_id: {f['subscriber_id']}\n"
            f"risk_band: {f['risk_band']}\n"
            f"tenure_months: {int(f['tenure_months'])}\n"
            f"failed_recharges_6m: {int(f['failed_recharges_6m'])}\n"
            f"segment: {f['segment']}\n"
            "\n"
            "POLICY CONTEXT:\n" + rag.context_block(chunks))


def consistency_problems(brief, f, policy_files):
    """Our own checks on top of Pydantic: same subscriber, same risk band, and a policy_source that is a real file."""
    problems = []
    if brief.subscriber_id != f["subscriber_id"]:
        problems.append(f"subscriber_id must be {f['subscriber_id']}, not {brief.subscriber_id}")
    if brief.risk_band != f["risk_band"]:
        problems.append(f"risk_band must be {f['risk_band']}, not {brief.risk_band}")
    if brief.policy_source not in policy_files:
        problems.append(f"policy_source {brief.policy_source!r} is not the name of a policy file")
    return problems


def prepare_facts(subscriber_id):
    """Steps (i) to (iii): SQL facts, full feature row, re-scoring that must agree with the file, risk band, segment."""
    res = _resources()
    con = sqlite3.connect(DB_PATH)
    try:
        tenure = con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (subscriber_id,)).fetchone()[0]
        failed = con.execute("SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges "
                             "WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'", (subscriber_id,)).fetchone()[0]
        row = feature_row(subscriber_id, con)
    finally:
        con.close()
    assert int(row["n_failed_6m"].iloc[0]) == int(failed), "SQL failed count and feature n_failed_6m disagree"
    rescored = float(res["model"].predict_proba(row[features.FEATURES])[0, 1])
    from_file = float(res["priority"][subscriber_id])
    assert abs(rescored - from_file) < 1e-4, f"re-scored {rescored:.4f} does not match the file's {from_file:.4f}"
    return {"subscriber_id": subscriber_id, "churn_probability": from_file, "rescored_probability": rescored,
            "risk_band": risk_band(from_file), "tenure_months": int(tenure), "failed_recharges_6m": int(failed),
            "segment": res["segments"][subscriber_id]}


def build_brief(subscriber_id):
    """Return {facts, status, attempts, brief, sources} for one subscriber. status is 'valid' or 'manual_review'."""
    res = _resources()
    f = prepare_facts(subscriber_id)
    query = (f"retention offer for a {f['risk_band']} risk subscriber with {f['tenure_months']} months tenure "
             f"and {f['failed_recharges_6m']} failed recharges")
    chunks = res["index"].retrieve(query, k=3)
    message = facts_message(f, chunks)
    history, errors = [], []
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            brief = res["chain"].invoke({"facts_message": message, "history": history})
            problems = consistency_problems(brief, f, res["policy_files"])
            if not problems:
                return {"facts": f, "status": "valid", "attempts": attempt, "sources": [c["source"] for c in chunks],
                        "brief": json.loads(brief.model_dump_json())}
            err = "; ".join(problems)
        except OutputParserException as e:
            err = str(e)
        errors.append(err)
        history += [("ai", LAST["reply"]), ("human", f"VALIDATION ERROR: {err}")]
    return {"facts": f, "status": "manual_review", "attempts": MAX_RETRIES + 1, "errors": errors,
            "sources": [c["source"] for c in chunks], "brief": None}


# the rule that can be verified from retention_offers_policy.txt
RULES = [("High, 3 or more failed recharges", "auto-renew setup call and grace extension", "auto-renew setup call"),
         ("High, fewer than 3 failed, tenure 12 months or more", "loyalty discount of 15 percent", "loyalty discount of 15 percent"),
         ("High, fewer than 3 failed, tenure under 12 months", "free add-on pack for 2 months", "free add-on pack for 2 months"),
         ("Medium or Low", "no retention offer", "No retention offer applies")]


def expected_rule(f):
    """Index into RULES that the policy text prescribes for these facts."""
    if f["risk_band"] == "High" and f["failed_recharges_6m"] >= 3:
        return 0
    if f["risk_band"] == "High" and f["tenure_months"] >= 12:
        return 1
    return 2 if f["risk_band"] == "High" else 3


if __name__ == "__main__":
    mock_llm.reset()
    llm_client.reset_stats()
    ids = pd.read_csv("outputs/retention_priority.csv")["subscriber_id"].tolist()
    results = [build_brief(sid) for sid in ids]
    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps({"subscriber_id": r["facts"]["subscriber_id"], "facts": r["facts"], "status": r["status"],
                                 "attempts": r["attempts"], "brief": r["brief"]}) + "\n")
    print("wrote outputs/retention_briefs.jsonl:", len(results), "lines\n")

    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    table = pd.DataFrame([{"subscriber_id": r["facts"]["subscriber_id"], "prob": round(r["facts"]["churn_probability"], 4),
                           "band": r["facts"]["risk_band"], "tenure": r["facts"]["tenure_months"],
                           "failed": r["facts"]["failed_recharges_6m"], "segment": r["facts"]["segment"],
                           "action": (r["brief"] or {}).get("recommended_action", "MANUAL REVIEW"),
                           "source": (r["brief"] or {}).get("policy_source", "-")} for r in results])
    print(table.to_string(index=False))
    diffs = [abs(r["facts"]["churn_probability"] - r["facts"]["rescored_probability"]) for r in results]
    print(f"\nlargest difference between the file's probability and the re-scored one: {max(diffs):.6f} (all agree to 4 decimals)")

    valid = [r for r in results if r["status"] == "valid"]
    print(f"\nvalid and consistent briefs: {len(valid)} of {len(results)}")
    print("per risk band      :", table["band"].value_counts().to_dict())
    print("per recommended action:")
    for action, n in table["action"].value_counts().items():
        print(f"  {n:>2}  {action}")
    print("\nrule check (policy text) against the briefs")
    print(f"{'rule':<56}{'subscribers':>12}{'brief follows rule':>20}")
    for i, (label, _, phrase) in enumerate(RULES):
        mine = [r for r in valid if expected_rule(r["facts"]) == i]
        follows = sum(phrase in r["brief"]["recommended_action"] and r["brief"]["policy_source"] == "retention_offers_policy.txt" for r in mine)
        print(f"{label:<56}{len(mine):>12}{follows:>20}")
    print("\nrate-limited responses recovered:", llm_client.STATS["rate_limited_recovered"])
