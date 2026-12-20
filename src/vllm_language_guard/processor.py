"""Keep the original import path bound to the same processor module."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("dgscriptguard.processor")
