"""Shared by all tests.

Recorded runs and saved values go to a temporary folder, never into
hardware/data or hardware/calibration. Nothing here touches a real drone or
Vicon: every device is simulated.
"""
import importlib.util
import os
from pathlib import Path

import pytest

from windmap_hw import config

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
# Real hardware is forbidden for the tests and for every script they start.
os.environ[config.NO_HARDWARE_ENV] = "1"


@pytest.fixture(autouse=True)
def temporary_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path / "calibration")


def load_script(experiment, name):
    """Import experiments/<experiment>/<name>.py as a module (the experiment
    folders are not packages, so this goes by file path)."""
    path = EXPERIMENTS / experiment / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{experiment}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
