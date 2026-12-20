"""Offline checks for a local tokenizer and individual instructions."""

import argparse
import json
import sys

from .policy import policy

ACTIONS = {-1: "allow", 0: "pass", 1: "suppress", 2: "preserve_literals"}


def main(*, prog="dgscriptguard"):
    parser = argparse.ArgumentParser(prog=prog)
    cmds = parser.add_subparsers(dest="action", required=True)
    vocab = cmds.add_parser(
        "check", help="Validate a local Qwen4 tokenizer without loading weights"
    )
    vocab.add_argument("directory")
    cmds.add_parser("classify", help="Classify one plain user message from UTF-8 stdin")
    opt = parser.parse_args()
    if opt.action == "classify":
        print(ACTIONS[policy(sys.stdin.buffer.read().decode("utf-8"))])
        return
    from .vocabulary import load_vocabulary

    try:
        table = load_vocabulary(opt.directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "base_tokens": len(table.tokens),
                "penalized_tokens": int(table.ids.size),
                "literal_groups": table.n_groups - 1,
            }
        )
    )


if __name__ == "__main__":
    main()
