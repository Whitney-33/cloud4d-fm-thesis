"""Compatibility import for the archived full-scene Gaussian model.

The recorded evaluate_real.py source stays byte-identical to the completed
experiments. Its obsolete sys.path entry is harmless: this module supplies the
same loader from legacy_gaussian after the original directory is removed.
"""
import importlib.util
import sys
from pathlib import Path

LEGACY_DIRECTORY = Path(__file__).resolve().parents[1] / "legacy_gaussian" / "整场在线训练"
_source = LEGACY_DIRECTORY / "gaussian_fullfield.py"
if not _source.is_file():
    raise ImportError(f"Archived Gaussian implementation is missing: {_source}")

# The unchanged historical implementation imports its sibling splat.py.
sys.path.insert(0, str(LEGACY_DIRECTORY))
_spec = importlib.util.spec_from_file_location("_cloud4d_legacy_gaussian_fullfield", _source)
_legacy = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _legacy
_spec.loader.exec_module(_legacy)


def __getattr__(name):
    return getattr(_legacy, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_legacy)))
