"""Support the original console command and python -m vllm_language_guard.cli."""

from dgscriptguard.cli import ACTIONS
from dgscriptguard.cli import main as _main

__all__ = ["ACTIONS", "main"]


def main():
    return _main(prog="vllm-language-guard")


if __name__ == "__main__":
    main()
