import json
import unittest
from copy import deepcopy

from scripts import measurements as m


def fixture():
    suffix = dict(
        rates=[512, 1_100_000, 100_000, 0, 0],
        agent=[5, 2_000_000, 1],
        variants=[5, 1_500_000, 1],
        language=[1, 0],
        mixed=[1, 1, 0, 0, 1],
        brief=[4250, 1, 0, 0, 0, 0, 65, 1, 1],
        natural=[100, 1, 0, 0, 0, 0, 50, 1],
    )
    samples = {}
    for group, keys in m.expected().items():
        col = m.COLUMNS[group].split()
        samples[group] = [
            [*key, key[col.index("size_k")] * 1000 if "size_k" in col else 15, *suffix[group]]
            for key in sorted(keys)
        ]
    return dict(
        version=1,
        columns={g: cols.split() for g, cols in m.COLUMNS.items()},
        samples={name: deepcopy(samples) for name in m.PROFILES},
    )


class MeasurementTests(unittest.TestCase):
    def test_tables(self):
        data = fixture()
        example = data["samples"]["combined"]["natural"]
        example[0][8] = 3
        example[0][-1] = 0
        text = m.render(data)
        self.assertIn("511.00", text)
        self.assertIn("| combined | off | 1/24 | 1/24 |", text)
        self.assertIn("| stock | 144/144 | 720 | 2.000 |", text)
        self.assertIn("| stock | high | 36/36 | 180 | 1.500 |", text)

    def test_speed_interval(self):
        data = m.checked(fixture())
        before = [x for x in data["stock"]["rates"] if x["default"] == 1]
        after = [dict(x, wall_us=600_000) for x in before]
        self.assertEqual(m.rate_interval(before, after[::-1]), (100.0, 100.0))

    def test_truncation(self):
        data = fixture()
        for row in data["samples"]["standalone"]["natural"]:
            row[5] = 0
            row[-1] = 0
        self.assertIn("| standalone | off | 0/24 | 0/0 |", m.render(data))

    def test_invalid_export(self):
        for key, idx, value in [
            ("rates", 7, 1_200_000),
            ("mixed", 6, 1),
            ("agent", 3, 60001),
            ("agent", 4, 4),
            ("natural", 4, 0),
            ("brief", 3, 9000),
            ("language", 3, "sample"),
        ]:
            data = fixture()
            data["samples"]["combined"][key][0][idx] = value
            with self.assertRaises(ValueError):
                m.checked(data)
        data = fixture()
        data["samples"]["stock"]["mixed"].pop()
        with self.assertRaises(ValueError):
            m.checked(data)

    def test_summaries(self):
        def table(speed):
            rows = ["0/24", "0/24", "24/24", "0/96", "20/20", "16/16", "144/144", "72/72", speed]
            body = "\n".join(f"| Test | {row} | {row} | {row} |" for row in rows)
            return (
                "<!-- summary:start -->\n"
                "| Check | ScriptGuard only | dgscriptguard + ScriptGuard | dgscriptguard only |\n"
                "|---|---:|---:|---:|\n" + body + "\n<!-- summary:end -->"
            )

        data = fixture()
        en = table("511.0 / 511.0")
        m.check_summary(data, en)
        ru = table("511,0 / 511,0").replace("ScriptGuard only", "Только ScriptGuard")
        ru = ru.replace("dgscriptguard only", "Только dgscriptguard")
        m.check_summary(data, ru, ",")
        with self.assertRaises(ValueError):
            m.check_summary(data, ru.replace("Только dgscriptguard", "LanguageGuard"), ",")
        for typo in (
            en.replace("0/96", "1/96", 1),
            en.replace("511.0", "511.2"),
            en.replace("dgscriptguard + ScriptGuard", "dgscriptguard only"),
            en.replace("dgscriptguard + ScriptGuard", "WithScriptGuard"),
            en + en,
        ):
            with self.assertRaises(ValueError):
                m.check_summary(data, typo)

    def test_numeric_round_trip(self):
        payload = fixture()
        data = json.loads(json.dumps(payload))
        data["samples"]["combined"]["agent"].reverse()
        self.assertEqual(m.render(payload), m.render(data))


if __name__ == "__main__":
    unittest.main()
