"""Small artificial vocabularies, no model files required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vllm_language_guard import policy
from vllm_language_guard.policy import EOL, IM_END, IM_START, USER, has_tool_result, user_text
from vllm_language_guard.vocabulary import (
    MARKERS,
    load_vocabulary,
    parse_ranks,
    token_tables,
    validate_markers,
)


class Tables(unittest.TestCase):
    def setUp(self):
        self.tokens = {
            1: b"x",
            2: "字".encode(),
            3: " 字".encode(),
            4: "韓".encode(),
            5: b"\xe6",
            6: b"\xe6\x96",
            7: "По-русски".encode(),
            8: "Переведи на корейский".encode(),
            9: b"OK",
            10: b"abc",
        }
        self.table = token_tables(self.tokens, 12)

    def test_literal_groups(self):
        self.assertEqual(self.table.ids.tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(self.table.groups[2], self.table.groups[3])
        self.assertNotEqual(self.table.groups[5], self.table.groups[6])
        for prompt, expected in (
            ([3], {2, 3}),
            ([-1, 599], set()),
            ([1, 4, 6], {4, 6}),
            ([], set()),
        ):
            seen = np.unpackbits(
                self.table.exemptions(np.array(prompt, dtype=np.int64)), bitorder="little"
            )
            self.assertEqual({i for i in self.tokens if seen[self.table.groups[i]]}, expected)

    def test_malformed(self):
        self.assertEqual(parse_ranks(b"YQ== 0\nYg== 1\n"), {0: b"a", 1: b"b"})
        for rows in (b"??? 1", b"YQ== -1", b"YQ== 0\nYg== 0", b"YQ== text", b"a b c"):
            with self.assertRaises(ValueError):
                parse_ranks(rows)

    def test_unknown_tokenizer(self):
        meta = {"added_tokens_decoder": {str(k): {"content": v} for k, v in MARKERS.items()}}
        validate_markers(meta)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                load_vocabulary(root)
            (root / "tiktoken.model").write_bytes(b"YQ== 0\n")
            (root / "tokenizer_config.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Unverified"):
                load_vocabulary(root)
            with self.assertRaisesRegex(ValueError, "too small"):
                load_vocabulary(root, 100)
        meta["added_tokens_decoder"][str(IM_START)]["content"] = "bad"
        with self.assertRaisesRegex(ValueError, "marker"):
            validate_markers(meta)

    def instruction(self, prompt):
        return user_text(np.array(prompt, dtype=np.int32), self.tokens, self.table.hints)

    def test_long_context(self):
        for size in (8193, 60000, 80000, 100000):
            for token, expected in [(7, 1), (8, -1)]:
                seq = [10] * size
                seq[size // 2] = token
                msg = [IM_START, USER, EOL, *seq, IM_END]
                # A word boundary around the Russian word is immaterial for Cyrillic detection.
                self.assertEqual(policy(self.instruction(msg)), expected)

    def test_roles(self):
        def message(role, *content):
            return [IM_START, role, EOL, *content, IM_END]

        for first in (7, 8):
            msg = message(USER, first) + message(13766, *([2] * 100000)) + message(USER, 9)
            self.assertEqual(self.instruction(msg), self.tokens[first].decode())
            self.assertTrue(has_tool_result(np.asarray(msg)))
            self.assertEqual(self.instruction(msg + message(USER, 8)), self.tokens[8].decode())
        self.assertEqual(self.instruction(message(13766, 7)), "")
        self.assertFalse(has_tool_result(np.array([13766, USER, EOL])))
        self.assertTrue(has_tool_result(np.array([248066])))
        self.assertEqual(self.instruction([7]), "По-русски")
        self.assertEqual(self.instruction([]), "")
        self.assertEqual(self.instruction(message(USER, 8) + message(USER, 9) * 8), "OK")
