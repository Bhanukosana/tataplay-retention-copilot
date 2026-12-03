"""Part D, task 3: validated structured extraction with retry and graceful failure.
Chain: ChatPromptTemplate | llm_step | PydanticOutputParser(TicketRecord)"""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm

os.makedirs("outputs", exist_ok=True)
CATEGORIES = ["billing", "signal", "plan_change", "cancellation", "other"]
MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """The structured record we want for every support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ------------------------------------------------------------------ what Pydantic does with three hand-made inputs
print("What Pydantic does with three hand-made inputs")
ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print(f"  urgency '3' (a string)  -> accepted and converted to {ok.urgency!r} ({type(ok.urgency).__name__})")
for label, bad in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                   ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(**bad)
    except ValidationError as err:
        e = err.errors()[0]
        print(f"  {label:<18} -> ValidationError: field = {e['loc'][0]}, error type = {e['type']}")

# ------------------------------------------------------------------ the chain
parser = PydanticOutputParser(pydantic_object=TicketRecord)
ROLE = {"system": "system", "human": "user", "ai": "assistant"}
LAST = {"reply": ""}                                  # the raw reply of the most recent call, kept so a bad one can be fed back


def llm_step(prompt_value):
    """Middle step of the chain: convert the prompt value to API messages, call the model, remember and return the reply."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    LAST["reply"] = llm_client.call_llm(messages)
    return LAST["reply"]


prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Read the support ticket and extract its fields.\n{format_instructions}"),
    ("human", "{ticket}"),                            # exactly the ticket text: no prefix, no suffix
    MessagesPlaceholder("history", optional=True),    # empty on the first attempt; bad reply + VALIDATION ERROR on a retry
]).partial(format_instructions=parser.get_format_instructions())
chain = prompt | llm_step | parser


def first_failure_kind(reply):
    """Describe why the first reply could not become a valid TicketRecord (used only for the report)."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "not valid JSON: chatty prose" if reply.startswith("Sure!") else "not valid JSON: unreadable ticket"
    if not (isinstance(data.get("urgency"), int) and 1 <= data["urgency"] <= 5):
        return "valid JSON, urgency out of range"
    if data.get("category") not in CATEGORIES:
        return "valid JSON, category outside the list"
    return "valid JSON, other schema error"


def extract(ticket_text):
    """Run the chain on one ticket, retrying up to MAX_RETRIES times with the model's own bad reply and the error.
    Returns (record or None, attempts, kind of first-attempt failure or None). Never raises for a bad reply."""
    history, first_failure = [], None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            record = chain.invoke({"ticket": ticket_text, "history": history})
            return record, attempt, first_failure
        except OutputParserException as err:
            if first_failure is None:
                first_failure = first_failure_kind(LAST["reply"])
            history += [("ai", LAST["reply"]), ("human", f"VALIDATION ERROR: {err}")]
    return None, MAX_RETRIES + 1, first_failure         # still failing: the caller marks it manual_review


# ------------------------------------------------------------------ run all 150 tickets in file order
tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
llm_client.reset_stats()
lines, outcome, failures, valid_records = [], Counter(), Counter(), []
for row in tickets.itertuples():
    record, attempts, failure = extract(row.text)
    if failure:
        failures[failure] += 1
    if record is not None:
        status = "valid"
        valid_records.append(record)
        outcome["valid on first attempt" if attempts == 1 else f"valid after {attempts - 1} retry"] += 1
    else:
        status = "manual_review"
        outcome["manual_review"] += 1
    lines.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                  "record": json.loads(record.model_dump_json()) if record is not None else None})

with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    for line in lines:
        f.write(json.dumps(line) + "\n")

print(f"\nprocessed {len(tickets)} tickets; wrote outputs/ticket_extractions.jsonl ({len(lines)} lines)")
print("\noutcomes:")
for k, v in outcome.items():
    print(f"  {k:<26} {v}")
print(f"\nfirst-attempt failures: {sum(failures.values())}")
for k, v in sorted(failures.items()):
    print(f"  {k:<40} {v}")
print("\nrate-limited responses recovered:", llm_client.STATS["rate_limited_recovered"])
print(f"valid records: {len(valid_records)} | wants_refund true: {sum(r.wants_refund for r in valid_records)}"
      f" | null subscriber_id: {sum(r.subscriber_id is None for r in valid_records)}")
