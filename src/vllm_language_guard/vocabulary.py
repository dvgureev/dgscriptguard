"""Read the Qwen4 byte vocabulary without loading model code or weights."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .policy import EOL, IM_END, IM_START, USER, cjk_bytes, language_hints

BASE_SIZE = 248_044
MARKERS = {
    IM_START: "<|im_start|>",
    IM_END: "<|im_end|>",
    248058: "<tool_call>",
    248059: "</tool_call>",
    248066: "<tool_response>",
}
# Pin the rank-to-byte mapping, not the physical location of any checkpoint.
# This intentionally fails closed if a newer tokenizer recycles token IDs.
VOCAB_SHA256 = "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd"


@dataclass(frozen=True)
class Vocabulary:
    tokens: dict[int, bytes]
    ids: np.ndarray
    hints: np.ndarray
    groups: np.ndarray
    n_groups: int

    def exemptions(self, prompt):
        """Pack literal groups into a fresh bitmap, even for an empty prompt."""
        seen = np.zeros(self.n_groups, dtype=np.uint8)
        seen[np.take(self.groups, prompt, mode="clip")] = 1
        seen[0] = 0
        return np.packbits(seen, bitorder="little")


def token_tables(tokens, size):
    """Match CJK-bearing tokens after stripping boundary spaces, keeping raw fragments distinct."""
    ids = sorted(i for i, raw in tokens.items() if 0 < i < size and cjk_bytes(raw))
    hints = language_hints(tokens, size, ids)
    # Index zero and the sentinel at 'size' both stand for unseen input IDs.
    groups = np.zeros(size + 1, dtype=np.int32)
    index = {}
    for i in ids:
        token = tokens[i]
        try:
            key = token.decode().strip().casefold()
        except UnicodeDecodeError:
            key = token
        groups[i] = index.setdefault(key, len(index) + 1)
    return Vocabulary(tokens, np.asarray(ids, dtype=np.int32), hints, groups, len(index) + 1)


def validate_markers(config):
    added = config.get("added_tokens_decoder", {})
    if not isinstance(added, dict):
        raise ValueError("Qwen4 added_tokens_decoder must be a mapping")
    for number, name in MARKERS.items():
        record = added.get(str(number))
        if not isinstance(record, dict) or record.get("content") != name:
            raise ValueError(f"Unexpected Qwen4 marker at {number}, expected {name}")


def parse_ranks(data):
    tokens = {}
    for n, line in enumerate(data.splitlines(), 1):
        try:
            raw, rank = line.split()
            i = int(rank)
            value = base64.b64decode(raw, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError(f"Malformed tiktoken row {n}") from exc
        if not value or i < 0 or i in tokens:
            raise ValueError(f"Invalid or duplicate rank on row {n}")
        tokens[i] = value
    return tokens


def load_vocabulary(directory, size=248_320):
    """Check all role and tool assumptions before touching GPU memory."""
    root = Path(directory)
    if size <= max(MARKERS):
        raise ValueError("Model vocabulary is too small for Qwen4 tool markers")
    meta = root / "tokenizer_config.json"
    ranks = root / "tiktoken.model"
    if not meta.is_file() or not ranks.is_file():
        raise ValueError(
            "Pass a local Qwen4 directory containing tokenizer_config.json and tiktoken.model"
        )
    validate_markers(json.loads(meta.read_text(encoding="utf-8")))
    data = ranks.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != VOCAB_SHA256:
        raise ValueError(
            "Unverified Qwen4 byte vocabulary. Refusing to apply penalties to unknown token IDs."
        )
    tokens = parse_ranks(data)
    if len(tokens) != BASE_SIZE or max(tokens) >= BASE_SIZE:
        raise ValueError("Invalid Qwen4 base vocabulary")
    if any(tokens.get(k) != v for k, v in {USER: b"user", EOL: b"\n", 13766: b"tool"}.items()):
        raise ValueError("Unexpected Qwen4 role encoding")
    return token_tables(tokens, size)
