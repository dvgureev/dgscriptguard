from unittest import TestCase

from benchmarks import boundaries as b


class MockClient:
    def __init__(self, mode, trace):
        self.mode = mode
        self.trace = trace

    def tokenize(self, **params):
        return range(60000)

    def chat(self, msgs, **params):
        self.trace.append((self.mode, params, msgs[1]["content"]))
        text = "соеди近東京нение" if self.mode == "off" else "соединение"
        return dict(prompt=59855, gen=12, cjk=3 if self.mode == "off" else 0, finish="stop"), {
            "content": text
        }


class Boundaries(TestCase):
    def make_rows(self):
        self.trace = []
        return b.measure({k: MockClient(k, self.trace) for k in b.MODES})

    def test_paired(self):
        rows = self.make_rows()
        result = b.render(rows)
        self.assertIn("off | 8/8 | 8/8 | 24 | 8 | 8 | 8 | 8/8", result)
        self.assertIn("auto | 8/8 | 0/8 |", result)
        self.assertEqual(len(self.trace), 16)
        for i, pair in enumerate(rows):
            self.assertEqual(pair["prefix"], 5)
            first, second = self.trace[2 * i : 2 * i + 2]
            self.assertEqual(first[0], ("off", "auto")[i % 2])
            self.assertNotEqual(first[0], second[0])
            self.assertEqual(first[1:], second[1:])
            self.assertEqual(
                first[1], dict(max_tokens=4096, seed=88953 + i, tools=[], temperature=1)
            )

    def test_endpoints(self):
        row = b.count("字АБВ水. 東京 и コーヒー")
        self.assertEqual((row["blocks"], row["adjacent"], row["between"]), (4, 2, 0))
        self.assertEqual(b.count("Ё字ё")["between"], 1)
        self.assertEqual(b.count("A字B")["adjacent"], 0)
        self.assertEqual(b.count("")["first"], -1)
        self.assertEqual(b.shared("А", "АБ"), 1)

    def test_bad_rows(self):
        for name, value in (
            ("msg", "text"),
            ("first", 6),
            ("cjk", 0),
            ("gen", True),
            ("prompt", 60000),
            ("between", 2),
        ):
            rows = self.make_rows()
            rows[1]["off"][name] = value
            if name == "first":
                rows[1]["prefix"] = 7
            with self.assertRaises(ValueError):
                b.validate(rows)
