"""The two public names must resolve to one implementation, including in workers."""

import importlib
import subprocess
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class Compatibility(unittest.TestCase):
    def test_import_order(self):
        for first, second in (
            ("dgscriptguard", "vllm_language_guard"),
            ("vllm_language_guard", "dgscriptguard"),
        ):
            with self.subTest(first=first):
                code = f"""
from importlib import import_module
import sys
a = import_module("{first}")
b = import_module("{second}")
for name in ("policy", "vocabulary"):
    assert import_module(f"{{a.__name__}}.{{name}}") is import_module(f"{{b.__name__}}.{{name}}")
assert a.policy is b.policy and callable(a.policy)
assert not {{"vllm", "triton", "torch"}}.intersection(sys.modules)
"""
                subprocess.run([sys.executable, "-c", code], check=True)

    def test_legacy_processor_paths(self):
        api = "vllm.v1.worker.gpu.sample.logits_processor.interface"
        fake = ModuleType(api)
        fake.LogitsProcessor = object
        with patch.dict(sys.modules, {api: fake}):
            old = importlib.import_module("vllm_language_guard.processor")
            new = importlib.import_module("dgscriptguard.processor")
            for name in ("LanguageGuard", "WithScriptGuard"):
                self.assertIs(getattr(old, name), getattr(new, name))
            for key in ("language_guard", "script_guard"):
                old.LanguageGuard.validate_params(SimpleNamespace(extra_args={key: "ru"}))

    def test_legacy_kernels(self):
        api = "vllm.triton_utils"
        fake = ModuleType(api)
        fake.triton = SimpleNamespace(jit=lambda f: f)
        fake.tl = SimpleNamespace(constexpr=object)
        with patch.dict(sys.modules, {api: fake}):
            old = importlib.import_module("vllm_language_guard.kernels")
            new = importlib.import_module("dgscriptguard.kernels")
            self.assertIs(old.arguments, new.arguments)
            self.assertIs(old.suppress_cjk, new.suppress_cjk)

    def test_module_commands(self):
        for module, name in (
            ("dgscriptguard", "dgscriptguard"),
            ("dgscriptguard.cli", "dgscriptguard"),
            ("vllm_language_guard.cli", "vllm-language-guard"),
        ):
            with self.subTest(module=module):
                cmd = [sys.executable, "-m", module]
                output = subprocess.check_output([*cmd, "--help"], text=True)
                self.assertIn(name, output.splitlines()[0])
                answer = subprocess.check_output(
                    [*cmd, "classify"], input="Ответь по-русски".encode()
                )
                self.assertEqual(answer.strip(), b"suppress")
