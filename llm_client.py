"""llm_client.py -- a small, reliable client for a chat-completion API.

By default every call goes to the offline mock in mock_llm.py (no key, no network, no cost).
To use a real endpoint, set environment variables only; the code never contains a key:
    LLM_MODE=live          switches from the mock to requests.post
    LLM_API_KEY=<your key> the key, read from the environment (required in live mode)
    LLM_URL=<endpoint>     optional; defaults to the same URL the mock imitates
"""
import os
import time
import warnings

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05          # seconds; the wait before retry number n is BASE_DELAY * 2**n
MAX_RETRIES = 3            # retries after the first attempt, and only for HTTP 429
MOCK_KEY = "mock-key"      # the mock accepts any non-empty text after "Bearer "; this is NOT a real key

# Simple counters so a run can report how many rate limits the client recovered from.
STATS = {"rate_limited_recovered": 0}
LAST_FINISH_REASON = {"value": None}


class LLMClientError(Exception):
    """Raised when the API cannot return a usable answer (bad request, bad key, wrong URL, or too many 429s)."""


def reset_stats():
    """Set the recovered-rate-limit counter back to zero (call before each independent run)."""
    STATS["rate_limited_recovered"] = 0
    LAST_FINISH_REASON["value"] = None


def _settings():
    """Return (post_function, url, api_key) for the current mode: the mock by default, requests when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests                                       # imported only when it is really needed
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            raise LLMClientError("LLM_MODE=live needs the API key in the environment variable LLM_API_KEY.")
        return requests.post, os.environ.get("LLM_URL", mock_llm.URL), key
    return mock_llm.post, mock_llm.URL, MOCK_KEY


def _error_text(resp):
    """Pull a short human-readable message out of an error response."""
    try:
        return resp.json()["error"]["message"]
    except Exception:
        return getattr(resp, "text", "") or "no details"


def request_chat(post, url, headers, payload):
    """Send one chat request with the retry policy and return the parsed JSON body.

    200            -> return the body.
    429            -> wait BASE_DELAY * 2**n and retry (n = 0, 1, 2), at most 3 retries, then give up.
    400/401/404    -> raise LLMClientError at once, no retry (retrying cannot fix a bad request, key or URL).
    anything else  -> raise LLMClientError, no retry.
    """
    rate_limited = 0
    for attempt in range(MAX_RETRIES + 1):
        resp = post(url, headers=headers, json=payload, timeout=30)
        code = resp.status_code
        if code == 200:
            STATS["rate_limited_recovered"] += rate_limited      # those 429s were recovered from
            return resp.json()
        if code == 429:
            rate_limited += 1
            if attempt == MAX_RETRIES:
                raise LLMClientError(f"HTTP 429 rate limited: still refused after {MAX_RETRIES} retries.")
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        meaning = {400: "bad request", 401: "missing or invalid API key", 404: "wrong URL"}.get(code, "unexpected status")
        raise LLMClientError(f"HTTP {code} ({meaning}): {_error_text(resp)}. Not retrying.")
    raise LLMClientError("unreachable")                          # the loop always returns or raises


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a list of chat messages to the model and return the reply text.

    messages     list of {"role": "system" | "user" | "assistant", "content": "..."} dictionaries.
    temperature  0.0 makes the reply as deterministic as the API allows.
    max_tokens   the longest reply allowed; if the reply is cut off, a warning is issued and
                 LAST_FINISH_REASON["value"] is "length".
    Returns the text only when the final status is 200; otherwise LLMClientError is raised.
    """
    post, url, key = _settings()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    body = request_chat(post, url, headers, payload)
    choice = body["choices"][0]
    LAST_FINISH_REASON["value"] = choice.get("finish_reason")
    if choice.get("finish_reason") == "length":
        warnings.warn("finish_reason is 'length': the reply was cut off at max_tokens.", stacklevel=2)
    return choice["message"]["content"]
