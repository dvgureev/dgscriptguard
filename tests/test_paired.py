import tempfile
from pathlib import Path
from unittest import TestCase

from benchmarks.paired import collect, schedule


class EarlyExit:
    """Return no tool so the test exercises early failures without using a server."""

    def __init__(self):
        self.payloads = []
        self.namespaces = 0

    def fresh(self):
        self.namespaces += 1

    def chat(self, msgs, **kw):
        self.payloads.append(kw)
        return (
            dict(
                prompt=60000,
                gen=5,
                finish="stop",
                ttft=0.25,
                wall=0.3,
                cjk=0,
                think_cjk=0,
                digest="a" * 64,
            ),
            dict(role="assistant", content=""),
        )


class TestPairing(TestCase):
    def test_schedule(self):
        for mode in ("stock", "off"):
            plan = list(schedule(mode))
            self.assertEqual(len(plan), 12)
            self.assertEqual(sum(m == "auto" for m, _, _ in plan[::2]), 3)
            for a, b in zip(plan[::2], plan[1::2], strict=True):
                self.assertEqual(a[1:], b[1:])
                self.assertNotEqual(a[0], b[0])
        with self.assertRaises(ValueError):
            list(schedule("ru"))

    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "pairs"
            clients = {k: EarlyExit() for k in ("off", "auto")}
            report = collect(folder, clients, "off")
            self.assertEqual(report["observations"], 72)
            self.assertEqual(report["identical_steps"], 72)
            self.assertEqual(report["lost"], 0)
            for c in clients.values():
                self.assertEqual(c.namespaces, 6)
                self.assertEqual(len(c.payloads), 72)
            with self.assertRaises(FileExistsError):
                collect(folder, clients, "off")
