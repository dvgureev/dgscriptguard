"""Test frontend routing without importing an actual GPU runtime."""

import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch


class Modes(unittest.TestCase):
    def setUp(self):
        api = "vllm.v1.worker.gpu.sample.logits_processor.interface"
        fake = ModuleType(api)
        fake.LogitsProcessor = object
        with patch.dict(sys.modules, {api: fake}):
            self.mod = importlib.import_module("dgscriptguard.processor")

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

    def test_explicit_cjk_and_stock_forwarding(self):
        obj = object.__new__(self.mod.WithScriptGuard)
        obj.host = [0] * 5
        obj.flags = [9] * 5
        obj.exempt = [Mock() for _ in range(5)]
        obj.pending = {}
        obj.stock = Mock()
        obj._classify_slot = Mock(side_effect=[-1, 3, 0, 1, 0])
        modes = ("auto", "auto", "stock", "ru", "off")
        params = [
            SimpleNamespace(extra_args={"language_guard": m, "application_field": 7}) for m in modes
        ]
        for i, p in enumerate(params):
            obj.add_request(i, p)
        obj.apply_staged_writes()
        self.assertEqual(obj.flags, [0, 3, 0, 1, 0])
        self.assertEqual(obj.host, obj.flags)
        self.assertFalse(obj.pending)
        for mask in obj.exempt:
            mask.zero_.assert_called_once_with()
        submitted = obj.stock.add_request.call_args_list
        self.assertEqual([x.args[0] for x in submitted], list(range(5)))
        self.assertEqual(
            [x.args[1].extra_args["script_guard"] for x in submitted],
            ["off", "auto", "auto", "ru", "off"],
        )
        self.assertTrue(all(x.args[1].extra_args["application_field"] == 7 for x in submitted))
        self.assertTrue(all("script_guard" not in p.extra_args for p in params))
        self.assertEqual(obj.stock.method_calls[-1], call.apply_staged_writes())

    def test_companion_validation(self):
        fake = ModuleType("script_guard")
        fake.ScriptGuard = Mock()
        p = SimpleNamespace(extra_args={"language_guard": "stock"})
        with patch.dict(sys.modules, {"script_guard": fake}):
            self.mod.WithScriptGuard.validate_params(p)
            fake.ScriptGuard.validate_params.assert_called_once_with(p)
            with self.assertRaises(ValueError):
                self.mod.LanguageGuard.validate_params(p)
            with self.assertRaises(ValueError):
                self.mod.WithScriptGuard.validate_params(
                    SimpleNamespace(extra_args={"language_guard": "invalid"})
                )
            fake.ScriptGuard.validate_params.assert_called_once_with(p)
