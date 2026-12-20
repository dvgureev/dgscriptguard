"""Repeat the 72 additional agent tasks with both request modes on the same server."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from .agent import variant_block
from .client import Client
from .compare import compare, read


def schedule(control):
    if control not in ("stock", "off"):
        raise ValueError("Use stock for the combined class or off for standalone")
    for i, size in enumerate((60, 80, 100)):
        for j, effort in enumerate(("off", "high")):
            order = (control, "auto") if (i + j) % 2 == 0 else ("auto", control)
            for mode in order:
                yield mode, size, effort


def collect(directory, clients, control):
    directory.mkdir()
    paths = {k: directory / (k + ".jsonl") for k in (control, "auto")}
    with ExitStack() as opened:
        outputs = {
            k: opened.enter_context(path.open("x", encoding="utf-8")) for k, path in paths.items()
        }
        for mode, size, effort in schedule(control):
            for row in variant_block(clients[mode], size, effort):
                print(
                    json.dumps(row, sort_keys=True, allow_nan=False), file=outputs[mode], flush=True
                )
    return compare(read(paths[control]), read(paths["auto"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000", help="vLLM origin without /v1"
    )
    parser.add_argument(
        "--control",
        choices=("stock", "off"),
        required=True,
        help="stock for WithScriptGuard or off for LanguageGuard",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for two result files"
    )
    args = parser.parse_args()
    clients = {k: Client(args.base_url, args.model, k) for k in (args.control, "auto")}
    result = collect(args.output_dir, clients, args.control)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
