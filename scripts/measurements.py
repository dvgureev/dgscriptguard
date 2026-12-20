"""Recompute the Markdown tables from the numerical observations using only Python."""

import argparse
import itertools
import json
import random
from pathlib import Path
from statistics import mean

DOCS = Path(__file__).resolve().parents[1] / "docs"
PROFILES = ("stock", "combined", "standalone")
COLUMNS = dict(
    rates="default size_k topic run input_tokens generated wall_us first_us cjk reasoning_cjk",
    agent="seed_group size_k run input_tokens steps wall_us passed",
    variants="high size_k run input_tokens steps wall_us passed",
    language="category run input_tokens passed cjk",
    brief="size_k run input_tokens generated stopped empty replacement cjk reasoning_cjk cyrillic correct passed",
    mixed="size_k run input_tokens stopped correct replacement cjk passed",
    natural="default size_k run input_tokens generated stopped empty replacement cjk reasoning_cjk cyrillic passed",
)
SIZES = (60, 80, 100)
MODES = (1, 0)
CATEGORIES = (12, 8, 8, 8, 6, 4, 12)
START = "<!-- measured:start -->"
END = "<!-- measured:end -->"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expected():
    product = itertools.product
    return {
        "rates": set(product(MODES, SIZES, range(3), range(8))),
        "agent": set(product(range(4), SIZES, range(12))),
        "variants": set(product(MODES, SIZES, range(12))),
        "language": {(k, i) for k, n in enumerate(CATEGORIES) for i in range(n)},
        "brief": set(product(SIZES, range(6))),
        "mixed": set(product(SIZES, range(32))),
        "natural": set(product(MODES, SIZES, range(8))),
    }


def validate(group, r):
    require(all(type(v) is int and 0 <= v < 10**9 for v in r.values()), "Expected integers")
    for flag in ("passed", "correct", "replacement", "stopped", "empty"):
        if flag in r:
            require(r[flag] in (0, 1), "Invalid binary field")
    require(r["input_tokens"] > 0, "Empty input")
    if group != "language":
        require(abs(r["size_k"] * 1000 - r["input_tokens"]) < 1500, "Input outside target")
    if group == "rates":
        require(r["generated"] == 512 and 0 < r["first_us"] < r["wall_us"], "Invalid timing")
    if group in ("agent", "variants"):
        require(0 < r["steps"] <= 5 and r["wall_us"] > 0, "Invalid agent task")
        require(not r["passed"] or r["steps"] == 5, "Invalid agent success")
    if group in ("natural", "brief", "mixed"):
        clean = not r["cjk"] and not r["replacement"] and bool(r["stopped"])
        require(not r["passed"] or clean, "Unexpected pass")
    if group in ("brief", "mixed"):
        require(bool(r["passed"]) == bool(clean and r["correct"]), "Wrong report score")
    if group in ("brief", "natural"):
        require(
            0 < r["generated"] <= (8192 if group == "brief" else 4096), "Unexpected natural length"
        )
        require(not r["empty"] or not (r["cjk"] or r["cyrillic"]), "Unexpected empty answer")
        require(not r["passed"] or r["cyrillic"] >= 30, "Insufficient Russian text")


def checked(data):
    require(
        set(data) == {"version", "samples", "columns"} and data["version"] == 1, "Unknown format"
    )
    require(data["columns"] == {k: v.split() for k, v in COLUMNS.items()}, "Column mismatch")
    raw = data["samples"]
    require(set(raw) == set(PROFILES), "Unexpected profiles")
    required = expected()
    out = {}
    inputs = {}
    for profile in PROFILES:
        require(set(raw[profile]) == set(COLUMNS), "Missing measurement group")
        out[profile] = {}
        for group, columns in data["columns"].items():
            width = columns.index("input_tokens")
            rows = {}
            for values in raw[profile][group]:
                row = dict(zip(columns, values, strict=True))
                validate(group, row)
                key = tuple(values[:width])
                require(key not in rows, "Duplicate observation")
                require(
                    inputs.setdefault((group, key), row["input_tokens"]) == row["input_tokens"],
                    "Matched prompts differ in length",
                )
                rows[key] = row
            require(set(rows) == required[group], "Incomplete or unexpected task set")
            out[profile][group] = [rows[k] for k in sorted(rows)]
    return out


def count(rows, key):
    return sum(bool(r[key]) for r in rows)


def throughput(rows):
    return (
        1e6
        * sum(r["generated"] - 1 for r in rows)
        / sum(r["wall_us"] - r["first_us"] for r in rows)
    )


def rate_interval(before, after):
    """Paired bootstrap of 24 prompts, preserving topic mix and length clusters."""

    def totals(rows):
        grouped = {}
        for r in rows:
            key = r["topic"], r["run"]
            grouped[key] = grouped.get(key, 0) + r["wall_us"] - r["first_us"]
        return grouped

    a, b = totals(before), totals(after)
    pairs = [[(a[topic, i], b[topic, i]) for i in range(8)] for topic in (2, 1, 0)]
    randomizer = random.Random(48613)
    changes = []
    for _ in range(5000):
        sample = [pair for group in pairs for pair in randomizer.choices(group, k=8)]
        changes.append(100 * (sum(x for x, _ in sample) / sum(y for _, y in sample) - 1))
    changes.sort()
    return changes[125], changes[-126]


def render(data):
    samples = checked(data)
    lines = [START, ""]

    def section(title, headings):
        lines.extend(
            [
                "### " + title,
                "",
                "| " + " | ".join(headings) + " |",
                "|---|" + "---:|" * (len(headings) - 1),
            ]
        )

    def append(*cells):
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")

    def answers(rows):
        return f"{count(rows, 'cjk')}/{len(rows)}"

    def success(rows):
        return f"{count(rows, 'passed')}/{len(rows)}"

    section(
        "Russian answers with normal stopping enabled",
        [
            "Processor",
            "Reasoning",
            "Visible CJK",
            "CJK in stopped replies",
            "CJK in reasoning",
            "Empty",
            "U+FFFD",
            "Passed",
        ],
    )
    for mode in MODES:
        for name in PROFILES:
            rows = [r for r in samples[name]["natural"] if r["default"] == mode]
            stopped = [r for r in rows if r["stopped"]]
            append(
                name,
                "default" if mode else "off",
                answers(rows),
                answers(stopped),
                count(rows, "reasoning_cjk"),
                count(rows, "empty"),
                count(rows, "replacement"),
                success(rows),
            )
    lines.append("")
    section(
        "Short reports with default reasoning",
        [
            "Processor",
            "Visible CJK",
            "CJK in stopped replies",
            "CJK in reasoning",
            "Empty",
            "U+FFFD",
            "Number and format correct",
            "Passed",
        ],
    )
    for name in PROFILES:
        rows = samples[name]["brief"]
        stopped = [r for r in rows if r["stopped"]]
        append(
            name,
            answers(rows),
            answers(stopped),
            count(rows, "reasoning_cjk"),
            count(rows, "empty"),
            count(rows, "replacement"),
            count(rows, "correct"),
            success(rows),
        )
    lines.append("")
    section(
        "Reports after a tool call",
        ["Processor", "Visible CJK", "Number and format correct", "U+FFFD", "Passed"],
    )
    for name in PROFILES:
        rows = samples[name]["mixed"]
        append(
            name, answers(rows), count(rows, "correct"), count(rows, "replacement"), success(rows)
        )
    lines.append("")
    section(
        "Language controls",
        [
            "Processor",
            "Suppress under bias",
            "Permit under bias",
            "Exact replies",
            "Repairs",
            "Long follow-ups",
        ],
    )
    for name in PROFILES:
        rows = samples[name]["language"]
        append(
            name,
            *(
                success([r for r in rows if r["category"] in subset])
                for subset in [(0, 1), (2, 3), (4,), (5,), (6,)]
            ),
        )
    lines.append("")
    section(
        "Decode speed in tokens per second",
        ["Processor", "Reasoning", "60K", "80K", "100K", "Pooled", "vs. stock", "95% interval"],
    )
    for mode in MODES:
        origin = [r for r in samples["stock"]["rates"] if r["default"] == mode]
        ref = throughput(origin)
        for name in PROFILES:
            rows = [r for r in samples[name]["rates"] if r["default"] == mode]
            speed = throughput(rows)
            interval = "—"
            if name != "stock":
                low, high = rate_interval(origin, rows)
                interval = f"{low:+.2f}% to {high:+.2f}%"
            by_size = [throughput([r for r in rows if r["size_k"] == size]) for size in SIZES]
            append(
                name,
                "default" if mode else "off",
                *(f"{v:.2f}" for v in by_size),
                f"{speed:.2f}",
                f"{100 * (speed / ref - 1):+.2f}%" if name != "stock" else "—",
                interval,
            )
    lines.append("")
    section(
        "Simulated agent tasks",
        [
            "Processor",
            "Passed",
            "Calls",
            "Mean seconds per task",
            "Lost vs. stock",
            "Gained vs. stock",
        ],
    )
    for name in PROFILES:
        rows = samples[name]["agent"]
        diff = [
            v["passed"] - u["passed"] for u, v in zip(samples["stock"]["agent"], rows, strict=True)
        ]
        append(
            name,
            success(rows),
            sum(r["steps"] for r in rows),
            f"{mean(r['wall_us'] for r in rows) / 1e6:.3f}",
            diff.count(-1),
            diff.count(1),
        )
    lines.append("")
    section(
        "Additional agent tasks at temperature zero",
        [
            "Processor",
            "Reasoning",
            "Passed",
            "Calls",
            "Mean seconds per task",
            "Lost vs. stock",
            "Gained vs. stock",
        ],
    )
    for mode in (0, 1):
        ref = [r for r in samples["stock"]["variants"] if r["high"] == mode]
        for name in PROFILES:
            rows = [r for r in samples[name]["variants"] if r["high"] == mode]
            diff = [v["passed"] - u["passed"] for u, v in zip(ref, rows, strict=True)]
            append(
                name,
                "high" if mode else "off",
                success(rows),
                sum(r["steps"] for r in rows),
                f"{mean(r['wall_us'] for r in rows) / 1e6:.3f}",
                diff.count(-1),
                diff.count(1),
            )
    lines.extend(["", END])
    return "\n".join(lines)


def check_summary(data, text, decimal="."):
    """Read the localized table and verify every numeric cell against the actual rows."""
    begin, finish = "<!-- summary:start -->", "<!-- summary:end -->"
    require(text.count(begin) == text.count(finish) == 1, "Missing summary markers")
    table = text.split(begin)[1].split(finish)[0].strip().splitlines()
    require(
        len(table) == 11 and all(t.startswith("|") and t.endswith("|") for t in table),
        "Expected header, separator and nine rows",
    )
    cells = [[c.strip() for c in line[1:-1].split("|")] for line in table]
    require(all(len(row) == 4 for row in cells), "Summary column count")
    labels = {
        ".": ["ScriptGuard only", "dgscriptguard + ScriptGuard", "dgscriptguard only"],
        ",": ["Только ScriptGuard", "dgscriptguard + ScriptGuard", "Только dgscriptguard"],
    }
    require(cells[0][1:] == labels.get(decimal), "Summary column order")
    samples = checked(data)

    def ratio(rows, key):
        return f"{count(rows, key)}/{len(rows)}"

    for i, name in enumerate(PROFILES, 1):
        groups = samples[name]
        long_form = [r for r in groups["natural"] if not r["default"]]
        stopped = [r for r in long_form if r["stopped"]]
        expected_values = [
            ratio(long_form, "cjk"),
            ratio(stopped, "cjk"),
            ratio(long_form, "stopped"),
            ratio(groups["mixed"], "cjk"),
        ]
        for categories in [(0, 1), (2, 3)]:
            selected = [r for r in groups["language"] if r["category"] in categories]
            expected_values.append(ratio(selected, "passed"))
        expected_values.extend(ratio(groups[key], "passed") for key in ("agent", "variants"))
        speeds = [throughput([r for r in groups["rates"] if r["default"] == m]) for m in MODES]
        expected_values.append(" / ".join(f"{n:.1f}".replace(".", decimal) for n in speeds))
        require([row[i] for row in cells[2:]] == expected_values, f"Summary mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the checked-in results")
    options = parser.parse_args()
    data = json.loads((DOCS / "measurements.json").read_text(encoding="utf-8"))
    result = render(data)
    if options.check:
        md = (DOCS / "RESULTS.md").read_text(encoding="utf-8")
        require(md.count(START) == md.count(END) == 1 and result in md, "Out-of-date results")
        for name, decimal in (("README.md", ","), ("README.en.md", ".")):
            check_summary(data, (DOCS.parent / name).read_text(encoding="utf-8"), decimal)
        print("Checked observations, results and both README tables")
    else:
        print(result)


if __name__ == "__main__":
    main()
