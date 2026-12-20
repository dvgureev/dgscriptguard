"""Compare responses using only the Python standard library."""

import argparse
import json
import os
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Name reported by the running server")
    parser.add_argument("--mode", choices=("auto", "ru", "off"), default="auto")
    parser.add_argument(
        "prompt", nargs="?", default="Объясни по-русски, как работает кеш браузера."
    )
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": 256,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": "off"},
        "vllm_xargs": {"language_guard": args.mode},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        headers=headers,
        data=json.dumps(body).encode(),
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open(request, timeout=120) as response:
        print(json.load(response)["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
