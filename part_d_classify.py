"""Part D, task 2: prompt design and few-shot classification.
Chain:  ChatPromptTemplate  |  llm_step (a plain function that calls call_llm)  |  StrOutputParser()"""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client
import mock_llm

os.makedirs("outputs", exist_ok=True)
LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}      # LangChain message types -> API roles


def llm_step(prompt_value):
    """Middle step of the chain: turn the prompt value into API messages, call the model, return the reply text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return llm_client.call_llm(messages)


def build_chain(system_prompt):
    """Build prompt | llm_step | StrOutputParser() for one system prompt; the human message is the ticket text."""
    safe = system_prompt.replace("{", "{{").replace("}", "}}")        # a literal brace must not be read as a template variable
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | llm_step | StrOutputParser()


# ------------------------------------------------------------------ data
tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)      # drop the four unreadable tickets
shots = pd.read_csv("data/raw/few_shot_examples.csv")
print("readable tickets:", len(tickets), "| few-shot examples:", len(shots))

# ------------------------------------------------------------------ the three system prompts
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV operator. "
          "Your task is to classify each support ticket into exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")
EXAMPLES = "\n\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in shots.itertuples())   # the exact format the mock reads
FEW_SHOT = STRONG + "\n\nExamples:\n" + EXAMPLES

# ------------------------------------------------------------------ run each prompt (reset before each run)
outputs, summary = {}, []
for name, system_prompt in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW_SHOT)]:
    mock_llm.reset()
    llm_client.reset_stats()
    chain = build_chain(system_prompt)
    replies = [chain.invoke({"ticket": text}).strip() for text in tickets["text"]]
    outputs[name] = replies
    valid = sum(r in LABELS for r in replies)
    correct = sum(r == t for r, t in zip(replies, tickets["true_category"]))
    summary.append({"prompt": name, "valid_labels": f"{valid} of {len(tickets)}", "correct": correct,
                    "accuracy_%": round(correct / len(tickets) * 100, 2),
                    "rate_limits_recovered": llm_client.STATS["rate_limited_recovered"]})

print()
print(pd.DataFrame(summary).to_string(index=False))

# ------------------------------------------------------------------ outputs/ticket_classification.csv
result = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                       "zero_shot": outputs["zero_shot"], "few_shot": outputs["few_shot"]})
result.to_csv("outputs/ticket_classification.csv", index=False)
print("\nwrote outputs/ticket_classification.csv:", result.shape)

# ------------------------------------------------------------------ the tickets few-shot still gets wrong
wrong = result[result["few_shot"] != result["true_category"]].merge(tickets[["ticket_id", "text"]], on="ticket_id")
pd.set_option("display.max_colwidth", 120, "display.width", 250)
print(f"\nfew-shot mistakes: {len(wrong)}")
print(wrong[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))
