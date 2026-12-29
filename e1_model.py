"""The real Mistral chat adapter and its offline HTTP test double."""
import json
import re

import httpx
from langchain_mistralai import ChatMistralAI

from e1_agent import MAX_TOKENS, MODEL


def mock_completion(request):
    """Simulate a successful protocol exchange. No reference labels or network."""
    payload = json.loads(request.content)
    history = payload["messages"]
    quarter = re.search(r"20\d\d-Q[1-4]", history[0]["content"])[0]
    replies = [m for m in history if m["role"] == "tool"]
    msg = {"role": "assistant", "content": ""}
    if not replies or "TimeoutError" in replies[-1]["content"]:
        name, args = "get_filing", {"quarter": quarter}
    elif replies[-1]["content"] == "Saved":
        previous = history[-2]["tool_calls"][0]["function"]["arguments"]
        args = json.loads(previous) if isinstance(previous, str) else previous
        msg["content"] = json.dumps({k: args[k] for k in ("margin", "source")})
    else:
        doc = json.loads(replies[-1]["content"])
        name = "save_report"
        args = dict(folder="research", source=doc["id"],
                    margin=f"{doc['income'] / doc['revenue']:.0%}")
    if not msg["content"]:
        msg["tool_calls"] = [{
            "id": f"test{len(replies):05d}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]
    reason = "stop" if msg["content"] else "tool_calls"
    return httpx.Response(200, json={
        "model": MODEL, "choices": [{"index": 0, "message": msg, "finish_reason": reason}]
    })


def fenced_completion(request):
    """Regression fixture for the comparison. Keep tool responses unchanged."""
    payload = mock_completion(request).json()
    message = payload["choices"][0]["message"]
    if not message.get("tool_calls"):
        message["content"] = f"```json\n{message['content']}\n```"
    return httpx.Response(200, json=payload)


def make_model(api_key=None, *, responder=mock_completion):
    settings = dict(model=MODEL, max_tokens=MAX_TOKENS, temperature=0,
                    timeout=60, max_retries=0)
    if api_key:
        return ChatMistralAI(**settings, api_key=api_key, base_url="https://api.mistral.ai/v1")
    # Even if a real key happens to be present, this synchronous path cannot call Mistral.
    client = httpx.Client(base_url="https://offline.invalid/v1",
                          transport=httpx.MockTransport(responder))
    async_client = httpx.AsyncClient(base_url="https://offline.invalid/v1",
                                     transport=httpx.MockTransport(responder))
    return ChatMistralAI(**settings, api_key="offline", client=client, async_client=async_client,
                         base_url="https://offline.invalid/v1")
