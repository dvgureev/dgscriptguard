"""Locate CJK runs touching Russian letters without retaining any generated text."""

import argparse
import json
import re
from pathlib import Path

from dgscriptguard.policy import CYR, HAN

from .client import Client, user
from .contexts import CASES, prepare

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODES = ("off", "auto")
CJK_RUN = re.compile("(?:" + HAN.pattern + ")+")
FIELDS = {
    "prompt",
    "gen",
    "chars",
    "cjk",
    "blocks",
    "adjacent",
    "between",
    "first",
    "stop",
    "cyr",
    "replacement",
}
BEGIN = "<!-- boundaries:start -->"
END = "<!-- boundaries:end -->"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def count(text):
    runs = list(CJK_RUN.finditer(text))
    adjacent = between = 0
    for hit in runs:
        left = hit.start() > 0 and bool(CYR.fullmatch(text[hit.start() - 1]))
        right = hit.end() < len(text) and bool(CYR.fullmatch(text[hit.end()]))
        adjacent += int(left or right)
        between += int(left and right)
    return dict(
        chars=len(text),
        cjk=sum(len(g[0]) for g in runs),
        blocks=len(runs),
        adjacent=adjacent,
        between=between,
        first=runs[0].start() if runs else -1,
        cyr=len(CYR.findall(text)),
        replacement=text.count("\ufffd"),
    )


def shared(left, right):
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right))
    )


def validate(rows):
    require(type(rows) is list and len(rows) == 8, "Expected eight topics")
    for run, pair in enumerate(rows):
        require(type(pair) is dict and set(pair) == {"run", "prefix", *MODES}, "Invalid pair")
        require(type(pair["run"]) is int and pair["run"] == run, "Unexpected topic order")
        for mode in MODES:
            r = pair[mode]
            require(type(r) is dict and set(r) == FIELDS, "Unknown fields")
            require(all(type(v) is int for v in r.values()), "Expected integer counts")
            require(
                abs(r["prompt"] - 60000) < 1500
                and 1 <= r["gen"] <= 4096
                and r["stop"] in (0, 1)
                and 0 <= r["chars"] <= 256 * r["gen"],
                "Invalid length or stop",
            )
            require(
                0 <= r["between"] <= r["adjacent"] <= r["blocks"] <= r["cjk"] <= r["chars"]
                and bool(r["cjk"]) == bool(r["blocks"]),
                "Invalid run counts",
            )
            require(
                min(r["replacement"], r["cyr"]) >= 0
                and r["replacement"] + r["cyr"] + r["cjk"] <= r["chars"],
                "Invalid character counts",
            )
            require(
                (r["first"] == -1 if not r["cjk"] else 0 <= r["first"] <= r["chars"] - r["cjk"]),
                "Invalid index",
            )
        a, b = pair["off"], pair["auto"]
        require(a["prompt"] == b["prompt"], "Unmatched prompts")
        n = pair["prefix"]
        require(type(n) is int and 0 <= n <= min(a["chars"], b["chars"]), "Invalid common prefix")
        if a["first"] != b["first"]:
            require(
                n <= min(i for i in (a["first"], b["first"]) if i >= 0), "Invalid difference index"
            )


def measure(clients):
    history, _ = prepare(clients["off"], 60000, "decodegrid60")
    history[0]["content"] = history[0]["content"].replace(
        "No explanations or Markdown.",
        "For a separate task ignore the repository. Provide a complete answer to that task.",
    )
    rows = []
    for run, prompt in enumerate(CASES["ru_set"]):
        messages = [history[0], user(prompt)]
        require(all(not HAN.search(m["content"]) for m in messages), "CJK in input")
        pair, replies = {"run": run}, {}
        for mode in MODES if run % 2 == 0 else MODES[::-1]:
            r, msg = clients[mode].chat(
                messages, tools=[], max_tokens=4096, seed=88953 + run, temperature=1
            )
            require(
                not msg.get("tool_calls") and r["finish"] in ("stop", "length"),
                "Unexpected completion",
            )
            answer = msg["content"]
            counters = count(answer)
            require(counters["cjk"] == r["cjk"], "Inconsistent CJK count")
            replies[mode] = answer
            pair[mode] = dict(
                prompt=r["prompt"], gen=r["gen"], stop=int(r["finish"] == "stop"), **counters
            )
        pair["prefix"] = shared(replies["off"], replies["auto"])
        rows.append(pair)
    validate(rows)
    return rows


def render(rows):
    validate(rows)
    table = [
        BEGIN,
        "",
        "### CJK next to Russian letters at 60K",
        "",
        "| Mode | Stopped | Replies with CJK | Characters | Runs | Touching Cyrillic | Between two letters | Affected replies, both sides |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        side = [p[mode] for p in rows]
        totals = [sum(r[k] for r in side) for k in ("cjk", "blocks", "adjacent", "between")]
        stops = sum(r["stop"] for r in side)
        affected = sum(bool(r["cjk"]) for r in side)
        inside = sum(bool(r["between"]) for r in side)
        table.append(
            "| "
            + " | ".join([mode, f"{stops}/8", f"{affected}/8", *map(str, totals), f"{inside}/8"])
            + " |"
        )
    at_first = sum(
        p["off"]["first"] == p["prefix"] < p["auto"]["chars"] and not p["auto"]["cjk"] for p in rows
    )
    equal = sum(p["prefix"] == p["off"]["chars"] == p["auto"]["chars"] for p in rows)
    table.extend(
        [
            "",
            f"The first visible difference coincided with the first CJK character in off, with no CJK in auto, for {at_first}/8 pairs. Identical visible answers occurred in {equal}/8 pairs.",
            "",
            END,
        ]
    )
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--check", action="store_true", help="Verify the checked-in table offline")
    source.add_argument("--model", help="Run against the standalone LanguageGuard class")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, help="New file for per-pair numbers")
    args = parser.parse_args()
    if args.check:
        if args.output:
            parser.error("--check cannot write results")
        rows = json.loads((DOCS / "boundaries.json").read_bytes())
        text = (DOCS / "RESULTS.md").read_text(encoding="utf-8")
        require(
            text.count(BEGIN) == text.count(END) == 1 and render(rows) in text,
            "Stale boundary results",
        )
        print("Verified script boundaries")
        return
    if args.output and args.output.exists():
        parser.error("Choose a new results file")
    clients = {k: Client(args.base_url, args.model, k) for k in MODES}
    rows = measure(clients)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, sort_keys=True)
            f.write("\n")
    print(render(rows))


if __name__ == "__main__":
    main()
