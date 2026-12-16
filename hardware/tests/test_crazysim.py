"""Running without the arena: on another computer, and on a simulator's firmware.

The --crazysim mode runs in a Linux virtual machine with no Vicon library and
with a firmware that may not log everything the real drone's does. CrazySim
itself is never contacted here. What is tested is everything around it:

  * nothing simulated needs the Vicon library, or a path that exists only on
    one particular computer;
  * the check script names the variables a firmware lacks, and says which of
    them stop a flight;
  * a flight on a firmware without motor speeds and without Vicon still runs,
    records what exists and can be analysed.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from windmap_hw import analysis, config, handoff, session, sim
from windmap_hw.fakes import ViconNames

HARDWARE = Path(__file__).resolve().parents[1]
RPM = ["motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm"]


def load_check_script():
    path = HARDWARE / "scripts" / "05_check_crazysim.py"
    spec = importlib.util.spec_from_file_location("check_crazysim", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- no Vicon library, no paths of one computer ---------------------------------

def test_the_vicon_library_is_imported_in_one_place_only():
    """Only the worker that talks to the REAL Vicon may import it, and only
    inside the branch that does so (never at the top of a file)."""
    found = []
    for path in sorted((HARDWARE / "windmap_hw").glob("*.py")) \
            + sorted((HARDWARE / "scripts").glob("0*.py")) \
            + sorted((HARDWARE / "experiments").glob("*/*.py")):
        for line in path.read_text().splitlines():
            if re.match(r"\s*(import|from)\s+pyvicon_datastream", line):
                found.append((path.name, line))
    assert [name for name, _ in found] == ["vicon.py"], found
    assert found[0][1].startswith(" " * 12), "it must sit inside the real-Vicon branch"


def test_simulated_vicon_runs_where_the_vicon_library_cannot_be_imported(tmp_path):
    """A folder holding a pyvicon_datastream that refuses to load is put first
    on the path. The Vicon reader's own process inherits it, so this covers
    that process too."""
    (tmp_path / "pyvicon_datastream.py").write_text(
        "raise ImportError('blocked for this test')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(HARDWARE)]))
    done = subprocess.run([sys.executable, "scripts/03_print_vicon.py", "--dry-run",
                           "--seconds", "1"], cwd=HARDWARE, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "frames" in done.stdout and "blocked" not in done.stdout + done.stderr


def test_the_stand_in_names_match_the_real_library():
    pv = pytest.importorskip("pyvicon_datastream")       # skipped where it is not installed
    for group in ("Result", "StreamMode", "Direction"):
        for member in getattr(ViconNames, group):
            assert getattr(getattr(pv, group), member.name).value == member.value, member


def test_no_path_of_one_particular_computer():
    """The code must run from any clone, on any computer."""
    files = [p for pattern in ("windmap_hw/*.py", "scripts/*.py", "experiments/*/*.py",
                               "tests/*.py", "*.md", "*.toml", "*.txt")
             for p in HARDWARE.glob(pattern) if p.name != Path(__file__).name]
    assert len(files) > 40
    one_computer = re.compile(r"/Users/|/home/\w|~/\.venvs|iCloud|[A-Z]:\\\\")
    for path in files:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            assert not one_computer.search(line), f"{path.name}:{number}: {line.strip()}"
    # recordings and saved values are found from where the code itself sits
    # (the tests point both at a temporary folder, so this reads the source)
    source = (HARDWARE / "windmap_hw" / "config.py").read_text()
    assert 'DATA_DIR = Path(__file__).resolve().parents[1] / "data"' in source
    assert 'CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"' in source


# --- the check script -------------------------------------------------------------

def test_check_script_passes_a_firmware_that_has_everything(capsys):
    assert load_check_script().main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "missing: 0" in out and "supervisor.info      present" in out


def test_check_script_names_missing_motor_speeds_and_lets_it_fly(capsys):
    assert load_check_script().main(["--dry-run", "--without", "rpm"]) == 0
    out = capsys.readouterr().out
    assert "missing: 4" in out
    for name in RPM:
        assert re.search(rf"{re.escape(name)}\s+MISSING", out), name
    assert "Flights can run with --crazysim" in out and "CANNOT FLY" not in out


def test_check_script_says_a_flight_is_impossible_without_the_status_word(capsys):
    assert load_check_script().main(["--dry-run", "--without", "supervisor.info"]) == 2
    out = capsys.readouterr().out
    assert "CANNOT FLY" in out and "will be refused: supervisor.info" in out


def test_check_script_is_for_simulators_only(capsys):
    assert load_check_script().main(["--uri", "radio://0/80/2M/E7E7E7E7E7"]) == 1
    assert "simulator" in capsys.readouterr().out


def test_every_essential_variable_is_one_the_flight_scripts_log():
    logged = config.PRESETS["flight"] + config.PRESETS["flight_slow"]
    assert set(config.FLIGHT_ESSENTIAL) <= set(logged)
    assert "supervisor.info" in config.FLIGHT_ESSENTIAL


# --- a flight on a firmware that lacks things ---------------------------------------

def hover(f):
    f.takeoff(1.0)
    f.hold(6.0, label="hover")


def rehearse(*options):
    args = session.parser("test", flying=True).parse_args(["--dry-run", *options])
    with session.open_session(args, "e04_first_flights", world=sim.World()) as s:
        s.preflight_watch_s = 0.4
        s.meta["step"] = "hover"
        completed = s.fly(hover)
    return s, completed


def test_a_flight_without_vicon_and_without_motor_speeds_runs_and_is_analysed(capsys):
    s, completed = rehearse("--like-crazysim", "--sim-without", "rpm")
    assert completed and s.outcome == "completed"
    assert s.vicon is None and s.bridge is None
    assert s.not_logged == RPM
    out = capsys.readouterr().out
    assert "This firmware cannot log: motor.m1_rpm" in out

    meta = json.loads((s.run / "run.json").read_text())
    assert meta["not_logged"] == RPM
    assert not (s.run / "vicon.csv").exists()

    run = analysis.load(s.run, quiet=True)
    assert not run.has_rpm and "does not log motor speeds" in run.rpm_note
    assert run.stand_in, "the drone's own estimate should stand in for Vicon"
    hold = run.steps(kind="hold")[0]
    stats = analysis.hover_stats(run, hold, skip_start=1.0)
    assert abs(stats["z"] - 1.0) < 0.05
    assert all(np.isnan(stats["rpm"]))
    # with no motor speeds, "motors off" is read from the motor commands
    landed = run.steps(kind="land")[0]["t1"]
    assert analysis.motors_off_after(run.cf, landed) - landed < 1.0


def test_a_firmware_without_the_status_word_is_refused_before_flying(capsys):
    args = session.parser("test", flying=True).parse_args(
        ["--dry-run", "--like-crazysim", "--sim-without", "supervisor.info"])
    world = sim.World()
    with pytest.raises(SystemExit, match="does not log supervisor.info"):
        with session.open_session(args, "e04_first_flights", world=world) as s:
            s.fly(hover)
    assert not world.received, "nothing may be sent to a drone that cannot be watched"


def test_rehearsal_options_are_for_dry_runs_only():
    args = session.parser("test", flying=True).parse_args(["--like-crazysim"])
    with pytest.raises(SystemExit, match="--dry-run only"):
        with session.open_session(args, "e04_first_flights"):
            pass


# --- keeping three sets of saved values apart ----------------------------------------

def test_real_simulated_and_crazysim_values_live_in_three_files():
    files = {handoff.file_for("kaus_v0", which) for which in (False, True, "crazysim")}
    assert len(files) == 3
    handoff.save("kaus_v0", "e01_bench", {"e01.warmup_s": (33.0, "s", "pre-flight")},
                 {"run": "x/y"}, simulated="crazysim")
    assert handoff.get("kaus_v0", "e01.warmup_s", None, simulated="crazysim") == 33.0
    assert handoff.get("kaus_v0", "e01.warmup_s", None, simulated=True) is None
    assert handoff.get("kaus_v0", "e01.warmup_s", None, simulated=False) is None


def test_values_that_are_not_numbers_are_never_saved():
    with pytest.raises(ValueError, match="e02.vicon_late_s"):
        handoff.save("kaus_v0", "e02_vicon_agreement",
                     {"e02.vicon_late_s": (float("nan"), "s", "every analysis")}, {})
    assert handoff.not_numbers({"a": (1.0, "", ""), "b": ([0.1, float("inf")], "", "")}) == ["b"]


# --- a log that goes quiet while the link looks open -----------------------------------

def test_a_recording_stops_when_the_drone_goes_quiet(capsys):
    """After a second without radio contact the firmware drops all logging and
    tells nobody; the link then looks open and nothing arrives. A recording
    must notice, not run on for minutes."""
    import threading
    import time
    from windmap_hw import DroneError
    args = session.parser("test").parse_args(["--dry-run"])
    started = time.time()
    with pytest.raises(DroneError, match="stopped sending its log"):
        with session.open_session(args, "e01_bench", vicon=False) as s:
            threading.Timer(1.0, s.cf.forget_log_blocks).start()
            s.record(60.0, "rest")
    assert time.time() - started < 15.0, "it should stop within seconds, not after the minute"
    meta = json.loads((s.run / "run.json").read_text())
    assert meta["outcome"].startswith("failed") and meta["log_silent_s"] > 1.5
