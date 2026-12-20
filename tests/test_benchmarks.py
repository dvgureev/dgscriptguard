from __future__ import annotations

import io
import json
import unittest

from benchmarks.agent import TASKS, TRIALS, flow, variants
from benchmarks.client import Client, stream
from benchmarks.contexts import brief, fixture, natural, rates, schedule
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
    def test_short_default(self):
        class Report(Fake):
            def chat(self, msgs, **kw):
                row, m = super().chat(msgs, **kw)
                m["content"] = "По данным на конец смены в библиотеке осталось 46 читателей."
                return row, m

        client = Report()
        rows = list(brief(client, [60]))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["ok"] for r in rows), 1)
        self.assertTrue(
            all(
                p["server_defaults"]
                and "ignore_eos" not in p
                and "logit_bias" not in p
                and p["max_tokens"] == 8192
                for p in client.payloads
            )
        )
        self.assertEqual(summarize(rows)["brief"]["correct"], 1)
        from benchmarks.compare import validate_counts

        validate_counts(rows)
        with self.assertRaises(ValueError):
            validate_counts(rows[:-1])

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

    def test_bigger_output_budget(self):
        from benchmarks.compare import validate_counts
        from benchmarks.contexts import extended

        class BySize(Fake):
            def tokenize(self, **params):
                return range(self.size)

        bot = BySize()
        rows = []
        for size in (60, 80, 100):
            bot.size = size * 1000
            rows.extend(extended(bot, [size]))
        validate_counts(rows)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sorted(r["run"] for r in rows), list(range(8)))
        self.assertTrue(
            all(
                k["server_defaults"] and k["max_tokens"] == 16384 and "ignore_eos" not in k
                for k in bot.payloads
            )
        )
        self.assertEqual(summarize(rows)["extended"]["stopped"], 8)
        with self.assertRaises(ValueError):
            validate_counts(rows[1:])

    def test_natural_stopping(self):
        bot = Fake()
        rows = list(natural(bot, [60]))
        self.assertEqual(len(rows), 16)
        self.assertTrue(all("ignore_eos" not in p and "logit_bias" not in p for p in bot.payloads))
        self.assertEqual(summarize(rows)["natural_default"]["stopped"], 8)
        self.assertEqual(summarize(rows)["natural_off"]["empty"], 0)

    def test_variants(self):
        from benchmarks.compare import validate_counts

        bot = Fake()
        rows = list(variants(bot, [60]))
        self.assertEqual(len(rows), 24)
        validate_counts(rows)
        self.assertTrue(all(p["max_tokens"] == 1024 and "seed" not in p for p in bot.payloads))
        self.assertEqual(
            [p["chat_template_kwargs"]["reasoning_effort"] for p in bot.payloads],
            ["off"] * 12 + ["high"] * 12,
        )
        self.assertEqual(summarize(rows)["agent_high"]["n"], 12)
        with self.assertRaises(ValueError):
            validate_counts(rows[1:])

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
