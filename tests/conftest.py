"""Shared test setup: an isolated state directory and a stub `settings` module.

Both are installed before any paraserv module is imported:

- XDG_RUNTIME_DIR points at a short temporary directory, so every STATE_DIR
  constant in paraserv_protocol (and the modules that import from it) resolves
  there instead of ~/.cache/paraserv. The directory is short because Unix
  socket paths are limited to about 104 bytes on macOS.
- sys.modules["settings"] is a stand-in built from config.sample.py, so tests
  neither need nor read the user's gitignored config.py. Tests change values
  with monkeypatch.setattr(settings, "NAME", value).

The real settings.py is tested by loading its source into a temporary directory
next to a config.py written by the test (see tests/test_settings.py).
"""

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_RUNTIME_DIR = Path(tempfile.mkdtemp(prefix="ps-"))
os.environ["XDG_RUNTIME_DIR"] = str(_RUNTIME_DIR)


def _stub_settings() -> types.ModuleType:
    """Return a settings module filled from config.sample.py."""
    module = types.ModuleType("settings")
    module.__dict__["CONFIG_PATH"] = ROOT / "config.sample.py"
    namespace: dict[str, object] = {"__name__": "paraserv_sample_config"}
    sample = (ROOT / "config.sample.py").read_text(encoding="utf-8")
    code = compile(sample, "config.sample.py", "exec")
    exec(code, namespace)  # noqa: S102  # pylint: disable=exec-used
    for name, value in namespace.items():
        if name.isupper():
            setattr(module, name, value)
    return module


sys.modules["settings"] = _stub_settings()


@pytest.fixture(autouse=True)
def clean_state_dir() -> None:
    """Empty the state directory before each test."""
    shutil.rmtree(_RUNTIME_DIR / "paraserv", ignore_errors=True)
    (_RUNTIME_DIR / "paraserv").mkdir(mode=0o700)


def pytest_sessionfinish() -> None:
    """Remove the temporary runtime directory."""
    shutil.rmtree(_RUNTIME_DIR, ignore_errors=True)
