"""Test frontend routing without importing an actual GPU runtime."""

import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class Modes(unittest.TestCase):
    def setUp(self):
        api = "vllm.v1.worker.gpu.sample.logits_processor.interface"
        fake = ModuleType(api)
        fake.LogitsProcessor = object
        with patch.dict(sys.modules, {api: fake}):
            self.mod = importlib.import_module("vllm_language_guard.processor")

    def test_runtime_independent(self):
        for value in ("ru", "auto", "off"):
            for name in ("script_guard", "language_guard"):
                params = SimpleNamespace(extra_args={name: value})
                self.mod.LanguageGuard.validate_params(params)
                self.assertEqual(self.mod._mode(params, False), value)
        for args in (
            {"language_guard": "stock"},
            {"script_guard": "bad"},
            {"language_guard": True},
            {"language_guard": "on"},
            {"language_guard": "off", "script_guard": "auto"},
        ):
            with self.assertRaises(ValueError):
                self.mod.LanguageGuard.validate_params(SimpleNamespace(extra_args=args))

    def test_disabled_and_reused(self):
        obj = object.__new__(self.mod.LanguageGuard)
        obj.host = [3]
        obj.pending = {}
        self.assertFalse(obj.add_request(0, SimpleNamespace(extra_args={"language_guard": "off"})))
        self.assertEqual(obj.host[0], 0)
        self.assertEqual(obj.pending[0][0], "off")
        self.assertTrue(obj.add_request(0, SimpleNamespace(extra_args={})))
        self.assertEqual(obj.pending[0][0], "auto")
