import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from test_benchmarks import Fake

from benchmarks.compare import compare, read, validate_counts
from benchmarks.contexts import natural, rates
from benchmarks.language import language, mixed, smoke


def complete(rows):
    for r in rows:
        r["digest"] = "a" * 64
        r["prompt"] = r["prompt"] or 15
    return rows


class Compare(unittest.TestCase):
    def test_suites(self):
        for suite in (rates, natural, language, mixed, smoke):
            rows = complete(list(suite(Fake(), [60])))
            with tempfile.TemporaryDirectory() as t:
                file = Path(t) / "sample.jsonl"
                data = "".join(json.dumps(r) + "\n" for r in rows)
                file.write_text(data, encoding="utf-8")
                loaded = read(file)
                proof = compare(loaded, loaded)
                self.assertEqual(proof["identical_steps"], len(rows))
                self.assertEqual(proof["unmatched_steps"], 0)
                self.assertEqual(proof["gained"], 0)
                file.write_text(data + data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read(file)
            with self.assertRaises(ValueError):
                validate_counts(rows[:-1])

    def test_changed(self):
        data = complete(list(rates(Fake(), [60])))
        altered = deepcopy(data)
        altered[1]["digest"] = "b" * 64
        altered[1]["ok"] = False
        result = compare(data, altered)
        self.assertEqual((result["lost"], result["identical_steps"]), (1, len(data) - 1))
        with self.assertRaises(ValueError):
            compare(data, list(reversed(altered)))
        altered[1]["prompt"] += 1
        with self.assertRaises(ValueError):
            compare(data, altered)
        altered[1]["gen"] -= 1
        with self.assertRaises(ValueError):
            validate_counts(altered)

    def test_agents(self):
        agent = []
        for seed in (298931, 810731, 1223521, 5809613):
            for i in range(12):
                agent.append(
                    dict(
                        case="agent",
                        size=60,
                        run=i,
                        seed_base=seed,
                        wall=1.5,
                        ok=False,
                        rows=[
                            dict(
                                prompt=60000,
                                gen=5,
                                cjk=0,
                                think_cjk=0,
                                digest="b" * 64,
                                wall=1.5,
                                ttft=0.1,
                            )
                        ],
                    )
                )
        validate_counts(agent)
        other = deepcopy(agent)
        other[0]["rows"].append(other[0]["rows"][0])
        self.assertEqual(compare(agent, other)["unmatched_steps"], 1)
        with self.assertRaises(ValueError):
            validate_counts(agent[:-1])
