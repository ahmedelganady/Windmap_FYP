"""Bridge behaviour against the simulated drone and the simulated Vicon."""
import math
import time

import pytest

from windmap_hw import config, drone
from windmap_hw.bridge import BridgeError, ViconBridge
from windmap_hw.fakes import FakeCrazyflie, FlightCommandAttempted
from windmap_hw.vicon import ViconError, ViconReader

FLIGHT_PORTS = {3, 7, 8, 9, 13}     # commander, generic, high-level, supervisor, platform


@pytest.fixture
def cf():
    fake = FakeCrazyflie()
    fake.start()
    yield fake
    fake.stop()


def estimator(cf):
    return cf.param.get_value("stabilizer.estimator")


def test_bridge_feeds_vicon_position_and_restores_the_estimator(cf):
    with ViconReader(fake={}) as vicon:
        with ViconBridge(cf, vicon) as bridge:
            assert estimator(cf) == "2"                    # Kalman while running
            assert bridge.wait_converged(timeout=5)
            time.sleep(1.1)
            rate = bridge.send_rate_hz
            error = bridge.error()
        assert bridge.estimator_restored is True
    assert estimator(cf) == "1"                            # back to what it was
    assert 80 < rate < 110                                 # every 2nd of 200 Hz
    assert max(abs(e) for e in error) < 0.05
    assert not bridge.lost and bridge.sent == len(cf.extpos_sent) > 100
    for _, (x, y, z), quat in cf.extpos_sent:
        assert quat is None                                # position only
        assert math.hypot(x, y) == pytest.approx(0.5, abs=1e-6)   # metres, our object
        assert 0.89 < z < 1.11
    assert not FLIGHT_PORTS & {port for port, _, _ in cf.packets}


def test_filter_starts_at_the_vicon_position_and_heading(cf):
    with ViconReader(fake={}) as vicon:
        time.sleep(1.0)                                    # let the circle advance
        with ViconBridge(cf, vicon):
            x, y, z, yaw = (float(cf.param.get_value(f"kalman.initial{k}"))
                            for k in ("X", "Y", "Z", "Yaw"))
    assert math.hypot(x, y) == pytest.approx(0.5, abs=1e-4)
    assert 0.89 < z < 1.11
    assert 0.25 < yaw < 0.60                               # fake yaws at 0.3 rad/s


def test_full_pose_sends_the_quaternion_in_cflib_order(cf):
    with ViconReader(fake={}) as vicon:
        with ViconBridge(cf, vicon, full_pose=True):
            time.sleep(0.5)
    assert len(cf.extpos_sent) > 20
    for _, _, quat in cf.extpos_sent:
        qx, qy, qz, qw = quat
        assert qx == 0.0 and qy == 0.0 and 0.0 < qz < 0.3 and qw > 0.95


def test_object_lost_stops_the_bridge_for_good(cf):
    calls = []
    with ViconReader(fake={"dropouts": [(1.0, 99.0)]}) as vicon:
        with ViconBridge(cf, vicon, on_lost=lambda: calls.append(time.time())) as bridge:
            time.sleep(2.2)
            assert bridge.lost and len(calls) == 1
            sent_at_loss = bridge.sent
            time.sleep(0.4)
            assert bridge.sent == sent_at_loss             # nothing more goes out
            assert not bridge.wait_converged(timeout=0.2)
            assert estimator(cf) == "2"                    # untouched until stop()
    assert estimator(cf) == "1"
    # every position that was sent came from a real, tracked frame
    assert all(0.89 < pos[2] < 1.11 for _, pos, _ in cf.extpos_sent)
    last_send = max(t for t, _, _ in cf.extpos_sent)
    assert calls[0] - last_send == pytest.approx(config.VICON_LOST_TIMEOUT_S, abs=0.2)


def test_short_dropout_is_skipped_and_sending_resumes(cf):
    with ViconReader(fake={"dropouts": [(0.9, 1.1)]}) as vicon:
        with ViconBridge(cf, vicon) as bridge:
            time.sleep(1.8)
            assert not bridge.lost
            assert 25 <= bridge.skipped <= 50              # 0.2 s of 200 Hz frames
            assert bridge.send_rate_hz > 50                # sending again
    times = [t for t, _, _ in cf.extpos_sent]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert 0.18 < max(gaps) < 0.30                         # the hole, nothing invented


def test_stalled_vicon_stream_counts_as_lost(cf):
    with ViconReader(fake={"stall_at": 1.0}) as vicon:
        with ViconBridge(cf, vicon) as bridge:
            time.sleep(2.2)
            assert bridge.lost
    assert estimator(cf) == "1"


def test_refuses_an_armed_drone():
    armed = FakeCrazyflie(armed=True)
    armed.start()
    try:
        with ViconReader(fake={}) as vicon:
            with pytest.raises(BridgeError, match="ARMED"):
                ViconBridge(armed, vicon).start()
        assert estimator(armed) == "1" and not armed.extpos_sent
    finally:
        armed.stop()


def test_refuses_without_our_object(cf):
    with ViconReader(fake={"objects": ["Crazyflie_R"]}) as vicon:
        with pytest.raises(ViconError):
            ViconBridge(cf, vicon).start()
    assert estimator(cf) == "1" and not cf.extpos_sent


def test_set_param_confirms_and_rejects_bad_names(cf):
    drone.set_param(cf, "locSrv.extPosStdDev", 0.001)
    assert float(cf.param.get_value("locSrv.extPosStdDev")) == pytest.approx(0.001)
    with pytest.raises(KeyError):
        drone.set_param(cf, "kalman.noSuchParam", 1)
    with pytest.raises(AttributeError):
        drone.set_param(cf, "firmware.revision0", 1)       # read-only


def test_the_simulated_drone_rejects_any_flight_command(cf):
    with pytest.raises(FlightCommandAttempted):
        cf.commander.send_setpoint(0, 0, 0, 0)
    with pytest.raises(FlightCommandAttempted):
        cf.supervisor.send_arming_request(True)
    with pytest.raises(FlightCommandAttempted):
        cf.high_level_commander.takeoff(1.0, 2.0)
