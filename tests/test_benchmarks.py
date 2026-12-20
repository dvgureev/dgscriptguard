from __future__ import annotations

import io
import json
import unittest

from benchmarks.agent import TASKS, TRIALS, flow
from benchmarks.client import Client, stream
from benchmarks.contexts import fixture, rates, schedule
from benchmarks.language import language, mixed, smoke
from benchmarks.run import summarize


def sse(*deltas):
    lines = []
    for delta in deltas:
        lines.append({"choices": [{"delta": delta}]})
    lines.append(
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 77, "completion_tokens": 9},
        }
    )
    return io.BytesIO(
        b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in lines) + b"data: [DONE]\n"
    )


class Fake:
    def __init__(self):
        self.payloads = []
        self.size = 0

    def fresh(self):
        pass

    def tokenize(self, **params):
        if params.get("prompt") == "字":
            return [96356]
        self.size = 60000
        return range(self.size)

    def chat(self, msgs, **kw):
        self.payloads.append(kw)
        return (
            dict(
                prompt=self.size,
                gen=kw["max_tokens"],
                finish="stop",
                ttft=0.5,
                wall=1.5,
                cjk=0,
                think_cjk=0,
            ),
            {"content": "Принято"},
        )


class Controls(unittest.TestCase):
    def test_api_origin(self):
        for url in (
            "https://guest@example.org",
            "http://example.org",
            "https://example.org/foo",
            "file:///test",
            "https://example.org?token=secret",
        ):
            with self.assertRaises(ValueError):
                Client(url, "foo")

    def test_sse(self):
        packets = sse(
            {"role": "assistant"},
            {"reasoning": "intro"},
            {"content": "done"},
            {
                "tool_calls": [
                    {"index": 0, "id": "x", "function": {"name": "run", "arguments": "{"}}
                ]
            },
            {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
        )
        times = iter([10.25, 11.25])
        row, msg = stream(packets, 10, lambda: next(times))
        self.assertEqual((row["ttft"], row["wall"]), (0.25, 1.25))
        self.assertEqual(msg["tool_calls"][0]["function"], {"name": "run", "arguments": "{}"})
        for value in ("done", "intro", "run"):
            self.assertNotIn(value, json.dumps(row))
        with self.assertRaises(RuntimeError):
            stream([], 0)

    def test_fixture(self):
        self.assertEqual(len(list(schedule())), 24)
        self.assertEqual(len(TASKS) * len(TRIALS) * 3, 144)
        sample, ids = fixture(500, "seed")
        self.assertTrue(all(i in sample for i in ids))
        self.assertNotEqual(ids, fixture(500, "different")[1])

    def test_agent_rejects_plain_answer(self):
        bot = Fake()
        r = flow(bot, 0, "salt", 60, "content", 50)
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["rows"]), 1)
        self.assertEqual(bot.payloads[0]["seed"], 50)

    def test_rates(self):
        bot = Fake()
        rows = list(rates(bot, [60]))
        self.assertEqual(len(rows), 50)
        self.assertEqual(summarize(rows)["decode_off"]["tokens_s"], 511)
        self.assertEqual(summarize(rows)["decode_default"]["n"], 24)

    def test_probe_separation(self):
        bot = Fake()
        self.assertEqual(len(list(smoke(bot, [60]))), 7)
        bot = Fake()
        self.assertEqual(len(list(language(bot, [60]))), 46)
        self.assertEqual(sum("logit_bias" in p for p in bot.payloads), 36)
        bot = Fake()
        self.assertEqual(len(list(mixed(bot, [60]))), 32)
        self.assertFalse(any("logit_bias" in p for p in bot.payloads))
