"""Part D, task 4: retrieval-augmented policy assistant. Runs steps (a) to (e) and writes outputs/rag_eval.csv."""
import glob
import os
import re

import numpy as np
import pandas as pd

import llm_client
import mock_llm
import rag

os.makedirs("outputs", exist_ok=True)
ev = pd.read_csv("data/raw/policy_eval.csv")
answerable = ev[ev["expected_file"].notna()].reset_index(drop=True)
unanswerable = ev[ev["expected_file"].isna()].reset_index(drop=True)


def norm(s):
    """Lower-case and collapse whitespace, so a fact is found even if a line break splits it."""
    return " ".join(str(s).lower().split())


# ================================================================== (a) chunk
print("(a) chunking with size=400, overlap=60")
texts = {os.path.basename(p): open(p, encoding="utf-8").read() for p in sorted(glob.glob(rag.POLICY_DIR + "/*.txt"))}
counts = {name: len(rag.chunk_text(t)) for name, t in texts.items()}
for name, n in counts.items():
    print(f"  {name:<34} {len(texts[name]):>4} characters -> {n} chunks")
print("  total chunks:", sum(counts.values()))

# ================================================================== (b) embed and store
index = rag.PolicyIndex(400, 60)
print(f"\n(b) stored {sum(index.chunk_counts.values())} chunks in ChromaDB (cosine distance); embedding function: {index.embedder_name}")
demo = index.retrieve("When will my deducted top-up money be returned?")
print("  example retrieve():", [(c["source"], round(c["similarity"], 3)) for c in demo])

# ================================================================== (c) evaluate retrieval
print("\n(c) retrieval evaluation on the 16 questions of policy_eval.csv")
rows = []
for r in ev.itertuples():
    top = index.retrieve(r.question, k=3)
    rows.append({"question": r.question, "expected_file": r.expected_file if isinstance(r.expected_file, str) else "",
                 "expected_fact": r.expected_fact if isinstance(r.expected_fact, str) else "",
                 "top1_source": top[0]["source"], "top1_similarity": top[0]["similarity"],
                 "hit_at_3": (r.expected_file in [c["source"] for c in top]) if isinstance(r.expected_file, str) else None})
res = pd.DataFrame(rows)
ans_rows, un_rows = res[res["expected_file"] != ""], res[res["expected_file"] == ""]
print(f"  answerable: correct file in the top 3: {int(ans_rows['hit_at_3'].sum())} of {len(ans_rows)}")
print(f"  answerable: top-1 file correct       : {int((ans_rows['top1_source'] == ans_rows['expected_file']).sum())} of {len(ans_rows)}")
lo, hi = ans_rows["top1_similarity"].min(), ans_rows["top1_similarity"].max()
print(f"  answerable top-1 similarity: {lo:.3f} to {hi:.3f} (mean {ans_rows['top1_similarity'].mean():.3f})")
print("  unanswerable top-1 similarity:", [round(x, 3) for x in un_rows["top1_similarity"]])
print("  unanswerable questions closest to an answerable one:")
for r in un_rows.sort_values("top1_similarity", ascending=False).itertuples():
    print(f"    {r.top1_similarity:.3f}  {r.question}  (nearest file: {r.top1_source})")

# keyword baseline
words = {n: set(re.findall(r"[a-z]+", t.lower())) for n, t in texts.items()}
hits = 0
for r in answerable.itertuples():
    q = set(re.findall(r"[a-z]+", r.question.lower())) - mock_llm.STOP
    shared = {n: len(q & w) for n, w in words.items()}
    best = max(sorted(shared), key=lambda n: shared[n])           # ties go to the alphabetically first file
    hits += best == r.expected_file
print(f"  keyword baseline top-1 correct: {hits} of {len(answerable)}")

# ================================================================== (d) calibrate and ground
hi_un = un_rows["top1_similarity"].max()
threshold = round(float((lo + hi_un) / 2), 3)
rag.THRESHOLD = threshold
print(f"\n(d) rejection threshold = midpoint of {lo:.3f} (lowest answerable) and {hi_un:.3f} (highest unanswerable) = {threshold}")
print(f"  margin: lowest answerable is {lo - threshold:.3f} above it, highest unanswerable is {threshold - hi_un:.3f} below it;"
      f" the window between the two ranges is only {lo - hi_un:.3f} wide")

mock_llm.reset()
llm_client.reset_stats()
grounded = [index.answer(q) for q in ev["question"]]
mock_llm.reset()
ungrounded = [rag.ungrounded_answer(q) for q in ev["question"]]

res["grounded_answer"] = [a for a, _ in grounded]
res["ungrounded_answer"] = ungrounded
res["has_fact"] = [bool(f) and norm(f) in norm(a) for f, a in zip(res["expected_fact"], res["grounded_answer"])]
n_fact = int(res.loc[res["expected_file"] != "", "has_fact"].sum())
n_fallback = int((res.loc[res["expected_file"] == "", "grounded_answer"] == rag.FALLBACK).sum())
print(f"  grounded answers containing the expected fact (12 answerable): {n_fact} of 12")
print(f"  unanswerable questions answered with the fallback sentence   : {n_fallback} of 4")
print(f"  ungrounded prompt: {len(set(ungrounded))} distinct answer(s) for 16 questions -> {ungrounded[0]!r}")
res[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]] \
    .round({"top1_similarity": 3}).to_csv("outputs/rag_eval.csv", index=False)
print("  wrote outputs/rag_eval.csv:", len(res), "rows")
print("  grounded answers that did not contain the fact:" if n_fact < 12 else "  (all 12 grounded answers contain the fact)")
for r in res[(res["expected_file"] != "") & (~res["has_fact"])].itertuples():
    print("   -", r.question, "| expected:", r.expected_fact, "| got:", repr(r.grounded_answer))

# ================================================================== (e) chunk size matters
print("\n(e) rebuild with size=200, overlap=30")
small = rag.PolicyIndex(200, 30)
print("  chunk count:", sum(small.chunk_counts.values()))
in_top3 = 0
for r in answerable.itertuples():
    top = small.retrieve(r.question, k=3)
    in_top3 += any(norm(r.expected_fact) in norm(c["text"]) for c in top)
mock_llm.reset()
with_thr = sum(norm(r.expected_fact) in norm(small.answer(r.question)[0]) for r in answerable.itertuples())
mock_llm.reset()
no_thr = sum(norm(r.expected_fact) in norm(small.answer(r.question, bypass_threshold=True)[0]) for r in answerable.itertuples())
print(f"  expected fact present in the top-3 chunks : {in_top3} of 12   (400/60: 12 of 12)")
print(f"  grounded answers containing the fact      : {with_thr} of 12 with the threshold applied, {no_thr} of 12 with the threshold bypassed   (400/60: {n_fact} of 12)")
