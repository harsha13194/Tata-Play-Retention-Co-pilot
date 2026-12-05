"""LLM client wrapper supporting offline mock_llm.py and optional live OpenRouter mode."""

import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
DEFAULT_MODEL = "openai/gpt-4o-mini"

_stats = {
    "rate_limits": 0,
    "calls": 0,
    "last_finish_reason": None,
}


def reset_stats():
    """Reset call, rate-limit, and finish-reason tracking counters."""
    _stats["rate_limits"] = 0
    _stats["calls"] = 0
    _stats["last_finish_reason"] = None


def get_stats():
    """Return a copy of the current LLM client statistics."""
    return dict(_stats)


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send chat messages to mock_llm (default) or live OpenRouter mode with 429 retries."""
    live_mode = os.environ.get("LLM_MODE", "mock").strip().lower() == "live"
    post_fn = requests.post if live_mode else mock_llm.post
    target_url = url if url is not None else os.environ.get("LLM_URL", mock_llm.URL)

    if api_key is not None:
        token = api_key
    elif live_mode:
        token = os.environ.get("OPENROUTER_API_KEY", "")
    else:
        token = os.environ.get("OPENROUTER_API_KEY", "mock-key")

    headers = {
        "Authorization": f"Bearer {token}" if token else "",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(4):
        _stats["calls"] += 1
        resp = post_fn(target_url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            finish_reason = choice.get("finish_reason")
            _stats["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                print("  [note] response truncated (finish_reason='length')")
            return choice["message"]["content"]

        if resp.status_code == 429:
            _stats["rate_limits"] += 1
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"429: {resp.json()['error']['message']}")

        raise RuntimeError(f"{resp.status_code}: {resp.json()['error']['message']}")


def call_langchain(prompt_value, temperature=0.0, max_tokens=300):
    """Convert a LangChain PromptValue or message list into OpenAI dicts and call call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    lc_msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
    messages = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in lc_msgs]
    return call_llm(messages, temperature=temperature, max_tokens=max_tokens)
