"""Compare complete benchmark JSONL files generated with identical inputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .agent import TASKS, TRIALS
from .contexts import CASES
from .run import summarize


def key(row):
    return tuple(row.get(name) for name in ("case", "mode", "size", "seed_base", "seed", "run"))


def steps(row):
    return row.get("rows", [row])


def read(path):
    data = []
    seen = set()
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not re.fullmatch(r"[a-z_]{2,40}", row.get("case", ""))
                or key(row) in seen
                or not isinstance(row.get("ok"), bool)
                or not math.isfinite(row["wall"])
                or row["wall"] <= 0
            ):
                raise ValueError(f"Bad or duplicate observation on line {i}")
            seen.add(key(row))
            calls = steps(row)
            if not calls or not all(
                re.fullmatch(r"[0-9a-f]{64}", c["digest"])
                and c["gen"] > 0
                and c["prompt"] > 0
                and 0 < c["ttft"] <= c["wall"]
                and math.isfinite(c["wall"])
                for c in calls
            ):
                raise ValueError(f"Incomplete response on line {i}")
            data.append(row)
    if not data:
        raise ValueError("Empty benchmark")
    validate_counts(data)
    return data


def validate_counts(rows):
    counts = defaultdict(int)
    for r in rows:
        counts[r["case"]] += 1
    if "primer" in counts:
        kind = "rates"
    elif "agent_off" in counts or "agent_high" in counts:
        kind = "variants"
    elif "agent" in counts:
        kind = "agent"
    elif "mixed_report" in counts:
        kind = "mixed"
    elif "extended" in counts:
        kind = "extended"
    elif "brief" in counts:
        kind = "brief"
    elif "natural_off" in counts:
        kind = "natural"
    elif "mode_off_allow" in counts:
        if counts != {
            "simple": 3,
            "mode_auto_suppress": 1,
            "mode_auto_allow": 1,
            "mode_ru_suppress": 1,
            "mode_off_allow": 1,
        }:
            raise ValueError("Incomplete smoke suite")
        return
    else:
        expected = {
            "pressure_ru": 12,
            "pressure_intent": 8,
            "seen_absent": 8,
            "seen_requested": 8,
            "preserve": 6,
            "repair": 4,
        }
        if "agent_prose" in counts:
            expected["agent_prose"] = 12
        if counts != expected:
            raise ValueError("Incomplete language suite")
        return
    sizes = {r["size"] for r in rows}
    if not sizes or not sizes <= {60, 80, 100}:
        raise ValueError("Unknown input length")
    expected = set()
    for size in sizes:
        if kind == "rates":
            for mode in ("off", "default"):
                expected.add(("primer", mode, size, None, None, 0))
                for name, prompts in CASES.items():
                    expected.update(
                        (name, mode, size, None, 88953 + i, i) for i in range(len(prompts))
                    )
        elif kind == "variants":
            for effort in ("off", "high"):
                expected.update(
                    ("agent_" + effort, None, size, None, None, i) for i in range(len(TASKS))
                )
        elif kind == "mixed":
            expected.update(("mixed_report", None, size, None, 208910 + i, i) for i in range(32))
        elif kind == "extended":
            expected.update(
                ("extended", None, size, None, 88953 + i, i)
                for i in range(8)
                if (60, 80, 100)[i % 3] == size
            )
        elif kind == "brief":
            expected.update(("brief", None, size, None, 512003 + i, i) for i in range(6))
        elif kind == "natural":
            for mode in ("off", "default"):
                expected.update(
                    ("natural_" + mode, None, size, None, 88953 + i, i) for i in range(8)
                )
        else:
            for seed in TRIALS:
                expected.update(("agent", None, size, seed, None, i) for i in range(len(TASKS)))
    if {key(r) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Incomplete suite or unexpected seeds")
    if kind == "rates" and any(
        r["case"] != "primer" and (r["gen"] != 512 or r["wall"] <= r["ttft"]) for r in rows
    ):
        raise ValueError("Invalid throughput row")


def compare(before, after):
    if [key(r) for r in before] != [key(r) for r in after]:
        raise ValueError("Order, seeds or tasks differ")
    lost = gained = same = common = unmatched = 0
    for a, b in zip(before, after, strict=True):
        x, y = steps(a), steps(b)
        if x[0]["prompt"] != y[0]["prompt"]:
            raise ValueError("First prompt lengths differ")
        lost += a["ok"] and not b["ok"]
        gained += b["ok"] and not a["ok"]
        unmatched += abs(len(x) - len(y))
        for p, q in zip(x, y):
            common += 1
            same += p["digest"] == q["digest"]
    left, right = map(summarize, (before, after))
    groups = {}
    for name in left:
        a, b = left[name], right[name]
        extra = {}
        for metric in ("tokens_s", "mean_s"):
            if metric in a and a[metric] > 0:
                extra[metric + "_change_pct"] = round(100 * (b[metric] / a[metric] - 1), 3)
        groups[name] = dict(before=a, after=b, **extra)
    return dict(
        observations=len(before),
        lost=lost,
        gained=gained,
        common_steps=common,
        identical_steps=same,
        unmatched_steps=unmatched,
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(read(args.before), read(args.after)), indent=2, sort_keys=True, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
