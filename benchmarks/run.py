"""Repeatable, serial tests against one Qwen4 endpoint."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median

from .agent import agent, variants
from .client import Client
from .contexts import brief, extended, natural, rates
from .language import language, mixed, smoke

SUITES = {
    "smoke": smoke,
    "language": language,
    "mixed": mixed,
    "rates": rates,
    "agent": agent,
    "variants": variants,
    "natural": natural,
    "extended": extended,
    "brief": brief,
}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        kind = row["case"]
        if kind in ("ru_set", "code_set", "mixed_set"):
            groups["decode_" + row["mode"]].append(row)
            groups["decode_" + row["mode"] + "_" + str(row["size"])].append(row)
        elif kind == "primer":
            groups["primer_" + row["mode"] + "_" + str(row["size"])].append(row)
        else:
            groups[kind].append(row)
    result = {}
    for name, group in sorted(groups.items()):
        steps = [step for r in group for step in r.get("rows", [r])]
        agg = dict(
            n=len(group),
            passed=sum(r["ok"] for r in group),
            steps=len(steps),
            cjk_steps=sum(bool(r["cjk"]) for r in steps),
            reasoning_cjk_steps=sum(bool(r["think_cjk"]) for r in steps),
            mean_s=round(sum(r["wall"] for r in group) / len(group), 5),
            median_s=round(median(r["wall"] for r in group), 5),
        )
        if name.startswith("decode_"):
            agg["tokens_s"] = round(
                sum(r["gen"] - 1 for r in group) / sum(r["wall"] - r["ttft"] for r in group), 3
            )
        if name.startswith("primer_"):
            agg["ttft_s"] = round(group[0]["ttft"], 5)
        if name in ("mixed_report", "brief"):
            agg["correct"] = sum(r["correct"] for r in group)
            agg["replacement"] = sum(r["replacement"] for r in group)
        if name.startswith("natural_") or name in ("brief", "extended"):
            agg["stopped"] = sum(r["finish"] == "stop" for r in group)
            agg["empty"] = sum(r["empty"] for r in group)
            agg["replacement"] = sum(r["replacement"] for r in group)
            agg["cjk_stopped"] = sum(bool(r["cjk"]) and r["finish"] == "stop" for r in group)
            agg["generated"] = sum(r["gen"] for r in group)
        result[name] = agg
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000", help="vLLM origin without /v1"
    )
    parser.add_argument(
        "--mode", choices=("implicit", "auto", "ru", "off", "stock"), default="implicit"
    )
    parser.add_argument(
        "--sizes", type=int, choices=(60, 80, 100), nargs="+", default=[60, 80, 100]
    )
    parser.add_argument(
        "--output", type=Path, help="New JSONL of timings, counters and hashes only"
    )
    opt = parser.parse_args()
    if len(set(opt.sizes)) != len(opt.sizes):
        parser.error("Provide each input length only once")
    if opt.suite == "smoke" and opt.mode != "implicit":
        parser.error("Smoke probes explicitly exercise multiple settings")
    client = Client(opt.base_url, opt.model, opt.mode)
    rows = []
    with opt.output.open("x", encoding="utf-8") if opt.output else nullcontext() as out:
        for row in SUITES[opt.suite](client, opt.sizes):
            rows.append(row)
            if out:
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=out, flush=True)
    print(json.dumps(summarize(rows), sort_keys=True, allow_nan=False))
    if opt.suite == "smoke" and not all(row["ok"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
