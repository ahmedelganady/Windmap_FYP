"""Guards against library upgrades: every cflib / pyvicon call this package
makes must exist in the installed versions, and the simulated devices must
offer the same calls as the real ones."""
import re
from pathlib import Path

import pyvicon_datastream as pv
from cflib.crazyflie.extpos import Extpos
from cflib.crazyflie.log import Log, LogConfig
from cflib.crazyflie.param import Param

import windmap_hw
from windmap_hw.fakes import FakeViconClient, read_reference

SOURCE = Path(windmap_hw.__file__).parent


def test_vicon_calls_exist_in_the_real_library_and_the_fake():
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


def test_no_flight_command_appears_in_the_package_or_scripts():
    forbidden = re.compile(r"send_arming_request|send_setpoint|send_hover|send_velocity|"
                           r"send_position_setpoint|high_level_commander\.|\.takeoff\(|"
                           r"MotionCommander|PositionHlCommander")
    files = [p for p in SOURCE.glob("*.py") if p.name != "fakes.py"]
    files += list((SOURCE.parent / "scripts").glob("*.py"))
    assert len(files) >= 10
    for path in files:
        assert not forbidden.search(path.read_text()), path.name
