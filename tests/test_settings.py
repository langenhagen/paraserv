"""Tests for the real settings.py, loaded next to a config.py written per test."""

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest
from conftest import ROOT

CONFIG = 'DEVICE = "cpu"\nMIN_SILENCE_MS = 100\nKEYPHRASES = {"go": print}\nlower = 1\n'


def load_real_settings(tmp_path: Path, config: str | None) -> ModuleType:
    """Import a copy of settings.py from tmp_path; CONFIG_PATH derives from __file__."""
    shutil.copy(ROOT / "settings.py", tmp_path / "settings.py")
    if config is not None:
        (tmp_path / "config.py").write_text(config, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "real_settings",
        tmp_path / "settings.py",
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_exposes_uppercase_names(tmp_path: Path) -> None:
    """Load exposes uppercase names."""
    module = load_real_settings(tmp_path, CONFIG)
    assert module.DEVICE == "cpu"
    assert module.MIN_SILENCE_MS == 100
    assert not hasattr(module, "lower")


def test_missing_config_raises(tmp_path: Path) -> None:
    """Missing config raises."""
    with pytest.raises(FileNotFoundError):
        load_real_settings(tmp_path, None)


@pytest.mark.parametrize(
    "keyphrases",
    ['{"go": "not callable"}', "{1: print}", '["go"]'],
)
def test_bad_keyphrases_raise(tmp_path: Path, keyphrases: str) -> None:
    """Bad keyphrases raise."""
    with pytest.raises(ValueError, match="KEYPHRASES"):
        load_real_settings(tmp_path, f"KEYPHRASES = {keyphrases}\n")


def test_reload_failure_keeps_old_values(tmp_path: Path) -> None:
    """Reload failure keeps old values."""
    module = load_real_settings(tmp_path, CONFIG)
    (tmp_path / "config.py").write_text("DEVICE = (\n", encoding="utf-8")
    assert module.reload() is False
    assert module.DEVICE == "cpu"


def test_reload_picks_up_new_values(tmp_path: Path) -> None:
    """Reload picks up new values."""
    module = load_real_settings(tmp_path, CONFIG)
    (tmp_path / "config.py").write_text(
        CONFIG.replace('"cpu"', '"gpu"'),
        encoding="utf-8",
    )
    assert module.reload() is True
    assert module.DEVICE == "gpu"
