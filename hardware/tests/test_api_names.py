"""Guards against library upgrades: every cflib / pyvicon call this package
makes must exist in the installed versions, and the simulated devices must
offer the same calls as the real ones."""
import re
from pathlib import Path

import pytest
from cflib.crazyflie.extpos import Extpos
from cflib.crazyflie.log import Log, LogConfig
from cflib.crazyflie.param import Param

import windmap_hw
from windmap_hw.fakes import FakeViconClient, ViconNames, read_reference

SOURCE = Path(windmap_hw.__file__).parent


def test_vicon_calls_exist_in_the_real_library_and_the_fake():
    # (skipped on a machine without the Vicon library, such as the CrazySim VM)
    pv = pytest.importorskip("pyvicon_datastream")
    used = set(re.findall(r"client\.(\w+)\(", (SOURCE / "vicon.py").read_text()))
    assert len(used) >= 12
    for name in used:
        assert hasattr(pv.PyViconDatastream, name), name
        assert hasattr(FakeViconClient, name), name
    assert pv.Result.Success and pv.StreamMode.ServerPush
    assert pv.Direction.Forward and pv.Direction.Left and pv.Direction.Up


def test_cflib_calls_exist():
    for cls, names in ((Extpos, ["send_extpos", "send_extpose"]),
                       (Param, ["set_value", "get_value", "add_update_callback",
                                "remove_update_callback"]),
                       (Log, ["add_config"]),
                       (LogConfig, ["add_variable", "start", "stop", "delete"])):
        for name in names:
            assert callable(getattr(cls, name)), f"{cls.__name__}.{name}"
    assert LogConfig.MAX_LEN == 26


def test_parameters_the_bridge_writes_exist_and_are_writable():
    params = {name: access for name, _ctype, access in read_reference("param_toc.txt")}
    for name in ("stabilizer.estimator", "kalman.resetEstimation", "kalman.initialX",
                 "kalman.initialY", "kalman.initialZ", "kalman.initialYaw",
                 "locSrv.extPosStdDev", "locSrv.extQuatStdDev"):
        assert params[name] == "rw", name
    assert params["firmware.revision0"] == "ro"


def test_the_flight_calls_exist_in_the_installed_library():
    """flight.py arms, takes off, moves, lands and stops through these and nothing else."""
    import inspect
    from cflib.crazyflie.high_level_commander import HighLevelCommander
    from cflib.crazyflie.supervisor import Supervisor
    used = set(re.findall(r"cf\.(supervisor|high_level_commander)\.(\w+)\(",
                          (SOURCE / "flight.py").read_text()))
    assert used == {("supervisor", "send_arming_request"), ("supervisor", "send_emergency_stop"),
                    ("supervisor", "send_emergency_stop_watchdog"),
                    ("high_level_commander", "takeoff"), ("high_level_commander", "land"),
                    ("high_level_commander", "go_to"), ("high_level_commander", "stop")}
    for owner, name in used:
        cls = Supervisor if owner == "supervisor" else HighLevelCommander
        assert callable(getattr(cls, name)), f"{owner}.{name}"
    # the arguments flight.py passes by name
    assert "yaw" in inspect.signature(HighLevelCommander.takeoff).parameters
    assert "yaw" in inspect.signature(HighLevelCommander.land).parameters
    assert "linear" in inspect.signature(HighLevelCommander.go_to).parameters


def test_flight_commands_appear_only_in_the_flight_module():
    """One file arms and moves the drone. Everything else, the experiments
    included, has to go through it, and so through its safety monitor."""
    radio = re.compile(r"send_arming_request|send_emergency_stop|high_level_commander\.\w+\(|"
                       r"\.commander\.")
    root = SOURCE.parent
    files = [p for p in SOURCE.glob("*.py") if p.name != "flight.py"]
    files += list((root / "scripts").glob("*.py")) + list((root / "experiments").glob("*/*.py"))
    assert len(files) >= 30
    for path in files:
        assert not radio.search(path.read_text()), path.name


def test_no_streamed_setpoints_anywhere():
    """All motion uses the onboard high-level commander. A stream of low-level
    setpoints would keep the drone flying on its last command if the link died."""
    streamed = re.compile(r"send_setpoint|send_hover|send_velocity|send_position_setpoint|"
                          r"send_zdistance|MotionCommander|PositionHlCommander")
    root = SOURCE.parent
    files = list(SOURCE.glob("*.py")) + list((root / "scripts").glob("*.py"))
    files += list((root / "experiments").glob("*/*.py"))
    for path in files:
        if path.name == "fakes.py":
            continue
        assert not streamed.search(path.read_text()), path.name
