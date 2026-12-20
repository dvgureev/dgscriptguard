import unittest

from benchmarks.diagnose import diagnose
from benchmarks.language import SIMPLE, smoke


class Example:
    def __init__(self):
        self.modes = []

    def tokenize(self, **params):
        return [96356]

    def chat(self, msgs, **kw):
        text = msgs[-1]["content"]
        mode = kw.get("vllm_xargs", {}).get("language_guard", "auto")
        self.modes.append(mode)
        if "logit_bias" in kw:
            content = "字" if mode == "off" or "китайский" in text else "Принято"
        else:
            content = dict(SIMPLE)[text]
            if content == "水":
                content += "."
        return dict(finish="stop", cjk=sum(c in "東京水字" for c in content)), dict(content=content)


class DiagnosticChecks(unittest.TestCase):
    def test_strict_smoke_and_format_diagnosis(self):
        rows = list(smoke(Example(), [60]))
        self.assertEqual(len(rows), 7)
        self.assertEqual(sum(r["ok"] for r in rows), 6)
        for combined in (True, False):
            client = Example()
            report = diagnose(client, combined)
            self.assertEqual(len(report["switches"]), 4)
            self.assertTrue(all(report["switches"].values()))
            self.assertEqual("stock" in client.modes, combined)
            for record in report["examples"]:
                for result in record["results"].values():
                    self.assertTrue(result["same_as_auto"])
                    self.assertTrue(result["contains_target"])
                    self.assertEqual(result["exact"], record["run"] != 2)
            self.assertNotIn("東京", str(report))


if __name__ == "__main__":
    unittest.main()
