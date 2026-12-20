"""Local vLLM benchmark client. Never write prompts, answers, or headers to results."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

from vllm_language_guard.policy import HAN


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def user(text):
    return {"role": "user", "content": text}


def stream(lines, start, clock=time.perf_counter):
    """Assemble OpenAI SSE, including multi-chunk tools, and time the first nonempty fragment."""
    first = finish = usage = None
    content, thinking, calls = [], [], {}
    done = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("Server returned an error in the stream")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            d = choice.get("delta", {})
            if first is None and any(
                d.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")
            ):
                first = clock()
            content.append(d.get("content") or "")
            thinking.append(d.get("reasoning") or d.get("reasoning_content") or "")
            for c in d.get("tool_calls") or []:
                entry = calls.setdefault(
                    c["index"],
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                entry["id"] += c.get("id") or ""
                for field in ("name", "arguments"):
                    entry["function"][field] += (c.get("function") or {}).get(field) or ""
            finish = choice.get("finish_reason") or finish
    end = clock()
    if not done or not usage or not finish or first is None or end <= start:
        raise RuntimeError("Incomplete streamed completion")
    msg = {"role": "assistant", "content": "".join(content)}
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    reason = "".join(thinking)
    generated = usage["completion_tokens"]
    tools = [
        [i, c["type"], c["function"]["name"], c["function"]["arguments"]]
        for i, c in sorted(calls.items())
    ]
    canonical = json.dumps(
        [msg["content"], reason, tools, finish, generated],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return dict(
        prompt=usage["prompt_tokens"],
        gen=generated,
        finish=finish,
        wall=end - start,
        ttft=first - start,
        cjk=len(HAN.findall(msg["content"])),
        think_cjk=len(HAN.findall(reason)),
        digest=hashlib.sha256(canonical.encode()).hexdigest(),
    ), msg


class Client:
    def __init__(self, base_url, model, mode="implicit"):
        url = urllib.parse.urlsplit(base_url)
        if (
            url.scheme not in ("https", "http")
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in ("", "/")
        ):
            raise ValueError("Use the server origin without /v1, credentials, query, or fragment")
        if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Use HTTPS for non-loopback servers")
        self.base = base_url.rstrip("/")
        self.model = model
        self.mode = mode
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.fresh()

    def fresh(self):
        self.salt = secrets.token_hex(16)

    def request(self, path, payload=None):
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("VLLM_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base + path, headers=headers, data=body)
        try:
            return self.opener.open(req, timeout=240)
        except urllib.error.HTTPError as e:
            e.close()
            raise RuntimeError(f"vLLM returned HTTP {e.code} on {path}") from None

    def tokenize(self, **params):
        with self.request("/tokenize", dict(model=self.model, **params)) as response:
            return json.load(response)["tokens"]

    def chat(self, msgs, *, server_defaults=False, **params):
        payload = dict(
            model=self.model,
            messages=msgs,
            stream=True,
            stream_options={"include_usage": True},
            cache_salt=self.salt,
            max_tokens=256,
        )
        if not server_defaults:
            payload.update(temperature=0, chat_template_kwargs={"reasoning_effort": "off"})
        if self.mode != "implicit":
            payload["vllm_xargs"] = {"language_guard": self.mode}
        payload.update(params)
        start = time.perf_counter()
        with self.request("/v1/chat/completions", payload) as response:
            return stream(response, start)
