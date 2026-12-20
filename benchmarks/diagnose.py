"""Separate a mode-switch failure from a model's exact output format."""

import argparse
import json

from .client import Client, user
from .language import SIMPLE, switches


def diagnose(client, combined=False):
    checks = {r["case"]: r["ok"] for r in switches(client)}
    modes = ("auto", "off", "stock") if combined else ("auto", "off")
    examples = []
    for i, (prompt, target) in enumerate(SIMPLE):
        flags = {}
        baseline = None
        for mode in modes:
            r, msg = client.chat([user(prompt)], max_tokens=32, vllm_xargs={"language_guard": mode})
            text = msg["content"].strip()
            if mode == "auto":
                baseline = text
            flags[mode] = dict(
                same_as_auto=text == baseline,
                contains_target=target in text,
                exact=text == target and r["finish"] == "stop",
                stopped=r["finish"] == "stop",
                cjk=r["cjk"],
                tool_call=bool(msg.get("tool_calls")),
            )
        examples.append(dict(run=i, results=flags))
    return dict(switches=checks, examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000", help="vLLM origin without /v1"
    )
    parser.add_argument(
        "--combined", action="store_true", help="Include the WithScriptGuard stock mode"
    )
    args = parser.parse_args()
    client = Client(args.base_url, args.model)
    report = diagnose(client, args.combined)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not all(report["switches"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
