import unittest
import xml.etree.ElementTree as ET

from test_measurements import fixture

from scripts import figure


class FigureTests(unittest.TestCase):
    def test_cells(self):
        data = fixture()
        row = data["samples"]["stock"]["natural"][0]
        row[5] = 0
        row[8] = 3
        row[-1] = 0
        buf = figure.render(data)
        root = ET.fromstring(buf)
        cells = [r for r in root.iter() if r.get("width") == "21" and r.get("height") == "21"]
        self.assertEqual(len(cells), 3 * 24 + 3)
        self.assertEqual(sum(r.get("fill") == figure.CORAL for r in cells), 2)
        self.assertEqual(len([r for r in root.iter() if r.get("height") == "4"]), 2)
        labels = [r.text for r in root.iter() if r.tag.endswith("}text") and r.get("x") == "31"]
        self.assertEqual(
            labels[1:],
            [
                "ScriptGuard",
                "stock",
                "dgscriptguard",
                "with ScriptGuard",
                "dgscriptguard",
                "standalone",
            ],
        )
        self.assertIn(b">1/24<", buf)
        self.assertIn(b">23/24<", buf)
        for groups in data["samples"].values():
            groups["natural"].reverse()
        self.assertEqual(figure.render(data), buf)
