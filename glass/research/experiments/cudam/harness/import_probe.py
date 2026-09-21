"""Diagnostics only: namespace mount bypasses broken eager __init__ imports.
This is NOT the stock import path and does not fabricate missing modules/types.
"""
import importlib
from pathlib import Path
import sys
import types

root = Path(sys.argv[1]).resolve()
for name in sys.argv[3:]:
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(root.joinpath(*name.split(".")[1:]))]
    sys.modules[name] = pkg
importlib.import_module(sys.argv[2])
