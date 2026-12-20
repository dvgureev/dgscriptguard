from itertools import product
from unittest import TestCase

from test_measurements import fixture

from scripts import controls as c


def sample():
    tables = {}
    for name in c.MODES:
        tables[name] = {
            "requests": [
                [k, s, i, 15 if k < 6 else 1000 * s, 0, 0, 1, 1]
                for k, s, i in sorted(c.request_keys())
            ],
            "agents": [
                [h, s, i, 1000 * s, (c.SIZES.index(s) + h) % 2, 1, 1, 1000000, 2000000, 1]
                for h, s, i in product((0, 1), c.SIZES, range(12))
            ],
            "extended": [
                [s, i, s * 1000, 7000, 4000, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
                for i, s in enumerate(c.SIZES * 3)
                if i < 8
            ],
        }
    return dict(version=1, columns={k: v.split() for k, v in c.COLUMNS.items()}, samples=tables)


class PairedControlTests(TestCase):
    def test_primary_cross_check(self):
        data = sample()
        full = fixture()
        for group in full["samples"].values():
            for lang in group["language"]:
                if lang[0] == 6:
                    lang[2] = 99000
        primary = c.measurements.checked(full)
        samples = c.check(data)
        c.check_main(samples, primary)
        samples["combined"]["requests"][12]["auto_ok"] = 0
        with self.assertRaises(ValueError):
            c.check_main(samples, primary)

    def test_scoring(self):
        data = sample()
        data["samples"]["combined"]["agents"][0][6] = 0
        data["samples"]["combined"]["agents"][0][9] = 0
        data["samples"]["standalone"]["extended"][0][5] = 0
        data["samples"]["standalone"]["extended"][0][13] = 0
        data["samples"]["combined"]["requests"][58][4] = 1
        data["samples"]["combined"]["requests"][58][6] = 0
        text = c.render(data)
        self.assertIn("mixed | 95/96 | 96/96 | 0 | 1 | 1/96 | 0/96", text)
        self.assertIn("stock | 72/72 | 71/72 | 1 | 0 | 71/72 | 1.000 / 2.000", text)
        self.assertIn("standalone | off | 0/8 | 0/7 |", text)

    def test_schema(self):
        for group, index, value in [
            ("agents", 4, 1),
            ("agents", 7, 0),
            ("agents", 3, 60001),
            ("extended", 7, 1),
            ("extended", 0, 100),
            ("extended", 5, "text"),
        ]:
            data = sample()
            data["samples"]["standalone"][group][0][index] = value
            with self.assertRaises(ValueError):
                c.render(data)
        data = sample()
        data["samples"]["combined"]["agents"].pop()
        with self.assertRaises(ValueError):
            c.render(data)
