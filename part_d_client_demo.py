"""Part D, task 1: the four demonstrations of llm_client.py (mock_llm.reset() is called before each)."""
import warnings

import llm_client
import mock_llm

HEADERS = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}
PAYLOAD = {"model": llm_client.MODEL, "messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0, "max_tokens": 300}

# ------------------------------------------------------------------ (a) 401 and 404
print("(a) error handling")
mock_llm.reset()
no_auth = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=PAYLOAD)
print("  request with no Authorization header ->", no_auth.status_code)
mock_llm.reset()
wrong_url = mock_llm.post("https://example.invalid/wrong", headers=HEADERS, json=PAYLOAD)
print("  request to a wrong URL               ->", wrong_url.status_code)

for label, url, headers in [("401 through the client", mock_llm.URL, {"Content-Type": "application/json"}),
                            ("404 through the client", "https://example.invalid/wrong", HEADERS)]:
    mock_llm.reset()
    try:
        llm_client.request_chat(mock_llm.post, url, headers, PAYLOAD)
    except llm_client.LLMClientError as err:
        print(f"  {label}: LLMClientError -> {err}  (calls to post: {mock_llm._state['calls']}, so no retry)")

# ------------------------------------------------------------------ (b) finish_reason "length"
print("\n(b) max_tokens=3")
mock_llm.reset()
body = llm_client.request_chat(mock_llm.post, mock_llm.URL, HEADERS, {**PAYLOAD, "max_tokens": 3})
print("  finish_reason:", body["choices"][0]["finish_reason"], "| reply:", repr(body["choices"][0]["message"]["content"]))
mock_llm.reset()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    llm_client.call_llm(PAYLOAD["messages"], max_tokens=3)
print("  call_llm noted it:", [str(w.message) for w in caught])

# ------------------------------------------------------------------ (c) no memory
print("\n(c) the model has no memory")
mock_llm.reset()
alone = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])
print("  question alone               ->", alone)
mock_llm.reset()
with_history = llm_client.call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}])
print("  with the earlier turn sent   ->", with_history)

# ------------------------------------------------------------------ (d) rate limits and retry
print("\n(d) 30 simple calls after a reset")
mock_llm.reset()
llm_client.reset_stats()
for _ in range(30):
    llm_client.call_llm([{"role": "user", "content": "Hello"}])
print("  rate-limited responses recovered by the retry:", llm_client.STATS["rate_limited_recovered"])
print("  total calls to post                          :", mock_llm._state["calls"])
