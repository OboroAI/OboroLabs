"""Compatibility entry point and import path for the former imagebench package."""

import sys

import bench
from bench.cli import main

if __name__ == "__main__":
    main()
else:
    # Share the CLI's modules (including their classes) under both names.
    # The package path also lets optional music modules load on demand.
    __path__ = bench.__path__
    for _name, _module in sys.modules.copy().items():
        if _name.startswith("bench."):
            _suffix = _name.removeprefix("bench.")
            sys.modules[f"imagebench.{_suffix}"] = _module
            if "." not in _suffix:
                globals()[_suffix] = _module
