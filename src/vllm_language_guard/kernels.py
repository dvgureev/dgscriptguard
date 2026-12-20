"""Keep the original import path bound to the same kernels module."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("dgscriptguard.kernels")
