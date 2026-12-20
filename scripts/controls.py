"""Verify the additional paired measurements within a single vLLM process."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

if __package__:
    from . import measurements
else:
    import measurements

DOCS = Path(__file__).resolve().parents[1] / "docs"
BEGIN = "<!-- paired:start -->"
END = "<!-- paired:end -->"
COLUMNS = {
    "requests": "category size_k run input_tokens control_cjk auto_cjk control_ok auto_ok",
    "agents": (
        "high size_k run input_tokens auto_first control_ok auto_ok control_us auto_us same_reply"
    ),
    "extended": (
        "size_k run input_tokens control_gen auto_gen control_stop auto_stop "
        "control_cjk auto_cjk control_think_cjk auto_think_cjk control_empty auto_empty "
        "control_ok auto_ok"
    ),
}
MODES = {"combined": "stock", "standalone": "off"}
SIZES = (60, 80, 100)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(group, row):
    require(all(type(v) is int and 0 <= v < 10**9 for v in row.values()), "Invalid measurement")
    require(abs(row["input_tokens"] - 1000 * row["size_k"]) < 1500, "Input outside target")
    for mode in ("control", "auto"):
        passed = row[mode + "_ok"]
        require(passed in (0, 1), "Invalid score")
        if group == "requests":
            require(row["input_tokens"] > 0, "Empty control input")
            if row["category"] >= 6 and passed:
                require(row[mode + "_cjk"] == 0, "Unexpected CJK in a successful report")
        elif group == "agents":
            size = row["size_k"]
            require(row[mode + "_us"] > 0 and size in SIZES, "Invalid time or size")
            require(row["auto_first"] == (SIZES.index(size) + row["high"]) % 2, "Incorrect order")
            require(row["same_reply"] in (0, 1), "Invalid comparison")
            require(not row["same_reply"] or row["control_ok"] == row["auto_ok"], "Score mismatch")
        else:
            require(0 < row[mode + "_gen"] <= 16384, "Incorrect token count")
            stopped = row[mode + "_stop"]
            empty = row[mode + "_empty"]
            cjk = row[mode + "_cjk"]
            require(stopped in (0, 1) and empty in (0, 1) and not (empty and cjk), "Invalid flags")
            require(not passed or (stopped and not cjk and not empty), "Invalid success")


def request_key(category, run, size=None):
    if category < 7:
        size = 99 if category == 6 else 0
    return category, size, run


def request_keys():
    return (
        {request_key(k, i) for k, n in enumerate(measurements.CATEGORIES) for i in range(n)}
        | set(product((7,), SIZES, range(32)))
        | set(product((8,), SIZES, range(6)))
    )


def check_main(samples, primary):
    """The auto rows here are reused, so require exact agreement with the first study."""
    for name in MODES:
        targets = {}
        for group, category in [("language", None), ("mixed", 7), ("brief", 8)]:
            for r in primary[name][group]:
                key = request_key(r.get("category", category), r["run"], r.get("size_k"))
                targets[key] = (r["input_tokens"], r["cjk"], r["passed"])
        for row in samples[name]["requests"]:
            key = row["category"], row["size_k"], row["run"]
            auto = row["input_tokens"], row["auto_cjk"], row["auto_ok"]
            require(targets[key] == auto, "Primary observation differs from paired control")


def check(data):
    require(set(data) == {"version", "samples", "columns"} and data["version"] == 1, "Format")
    require(set(data["samples"]) == set(MODES), "Profile list")
    require(data["columns"] == {k: v.split() for k, v in COLUMNS.items()}, "Unexpected columns")
    expected = {
        "requests": request_keys(),
        "agents": set(product((0, 1), SIZES, range(12))),
        "extended": {(SIZES[i % 3], i) for i in range(8)},
    }
    prompts = {}
    output = {}
    for name in MODES:
        groups = data["samples"][name]
        require(set(groups) == set(COLUMNS), "Unexpected groups")
        output[name] = {}
        for group, values in groups.items():
            columns = data["columns"][group]
            rows = []
            keys = set()
            for numbers in values:
                row = dict(zip(columns, numbers, strict=True))
                validate(group, row)
                key = tuple(numbers[: columns.index("input_tokens")])
                require(key not in keys, "Duplicate")
                keys.add(key)
                require(
                    prompts.setdefault((group, key), row["input_tokens"]) == row["input_tokens"],
                    "Unmatched initial prompt lengths",
                )
                rows.append(row)
            require(keys == expected[group], "Missing or unexpected observation")
            output[name][group] = rows
    return output


def render(data):
    samples = check(data)
    text = [
        BEGIN,
        "",
        "### Repeated agent tasks in the same process",
        "",
        "| Processor | Control | Control passed | Auto passed | Lost | Gained | Same fingerprint | Mean seconds, control / auto |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def append(*cells):
        text.append("| " + " | ".join(str(x) for x in cells) + " |")

    for name, control in MODES.items():
        rows = samples[name]["agents"]
        diff = [r["auto_ok"] - r["control_ok"] for r in rows]
        passed = [str(sum(r[m + "_ok"] for r in rows)) + "/72" for m in ("control", "auto")]
        times = [mean(r[m + "_us"] for r in rows) / 1e6 for m in ("control", "auto")]
        append(
            name,
            control,
            *passed,
            diff.count(-1),
            diff.count(1),
            str(sum(r["same_reply"] for r in rows)) + "/72",
            f"{times[0]:.3f} / {times[1]:.3f}",
        )
    text.extend(
        [
            "",
            "### Longer generation budget with server defaults",
            "",
            "| Processor | Guard mode | Visible CJK | CJK in stopped replies | CJK in reasoning | Empty | Passed |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, control in MODES.items():
        rows = samples[name]["extended"]
        for m, mode in [("control", control), ("auto", "auto")]:

            def n(key, items=rows, prefix=m):
                return sum(bool(r[prefix + "_" + key]) for r in items)

            stopped = [r for r in rows if r[m + "_stop"]]
            append(
                name,
                mode,
                f"{n('cjk')}/8",
                f"{n('cjk', stopped)}/{len(stopped)}",
                n("think_cjk"),
                n("empty"),
                f"{n('ok')}/8",
            )
    text.extend(
        [
            "",
            "### Repeat request controls with the same model loaded",
            "",
            "| Processor | Control | Suite | Control passed | Auto passed | Lost | Gained | CJK in control | CJK in auto |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, control in MODES.items():
        for group, categories in (("language", range(7)), ("mixed", [7]), ("brief", [8])):
            rows = [r for r in samples[name]["requests"] if r["category"] in categories]
            scores = [
                f"{measurements.count(rows, mode + '_ok')}/{len(rows)}"
                for mode in ("control", "auto")
            ]
            cjk = [
                f"{measurements.count(rows, mode + '_cjk')}/{len(rows)}"
                if group != "language"
                else "—"
                for mode in ("control", "auto")
            ]
            diff = [r["auto_ok"] - r["control_ok"] for r in rows]
            append(name, control, group, *scores, diff.count(-1), diff.count(1), *cjk)
    return "\n".join([*text, "", END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((DOCS / "controls.json").read_bytes())
    primary = measurements.checked(json.loads((DOCS / "measurements.json").read_bytes()))
    check_main(check(data), primary)
    result = render(data)
    if args.check:
        md = (DOCS / "RESULTS.md").read_text(encoding="utf-8")
        require(
            md.count(BEGIN) == md.count(END) == 1 and result in md, "Out-of-date paired results"
        )
        print("Checked all paired controls")
    else:
        print(result)


if __name__ == "__main__":
    main()
