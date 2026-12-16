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


def test_the_logging_only_simulated_drone_rejects_any_flight_command(cf):
    # FakeCrazyflie is what the bench scripts and the bridge are tested on. The
    # drone that can fly in simulation is a different one: sim.SimCrazyflie.
    with pytest.raises(FlightCommandAttempted):
        cf.commander.send_setpoint(0, 0, 0, 0)
    with pytest.raises(FlightCommandAttempted):
        cf.supervisor.send_arming_request(True)
    with pytest.raises(FlightCommandAttempted):
        cf.high_level_commander.takeoff(1.0, 2.0)


# --- the jump test: which Vicon positions are believed --------------------------

def feed(bridge, positions, period_s=0.005):
    """Offer the bridge one sample per position, 5 ms apart (as at 200 Hz).
    Returns, for each, whether it would have been refused as a jump."""
    from windmap_hw.vicon import ViconSample
    refused = []
    for i, pos in enumerate(positions):
        sample = ViconSample(seq=i, t_host=1000.0 + i * period_s, frame=i, latency=0.014,
                             valid=True, pos=pos, quat=(0.0, 0.0, 0.0, 1.0))
        jumped = bridge._jumped(sample)
        refused.append(jumped)
        if not jumped:
            bridge._accept(sample)
    return refused


def test_ordinary_flight_passes_the_jump_test():
    """1 m/s (the most the experiments fly) plus millimetres of noise."""
    bridge = ViconBridge(cf=None, vicon=None)
    path = [(0.005 * i + 0.002 * (-1) ** i, 0.0, 1.0) for i in range(200)]
    assert not any(feed(bridge, path))


def test_one_wild_frame_is_refused_and_the_next_good_one_is_believed():
    bridge = ViconBridge(cf=None, vicon=None)
    path = [(0.0, 0.0, 1.0)] * 20 + [(0.6, 0.0, 1.0)] + [(0.0, 0.0, 1.0)] * 5
    assert feed(bridge, path) == [False] * 20 + [True] + [False] * 5


def test_a_position_that_walks_away_in_small_steps_is_refused():
    """Each step is 14 cm, under the 15 cm limit, so it passes the test against
    the sample just before it. Five of them in 25 ms is 28 m/s: the test
    against the oldest sample of the last 0.1 s is what catches it."""
    bridge = ViconBridge(cf=None, vicon=None)
    steady = [(0.0, 0.0, 1.0)] * 20
    walking = [(0.14 * (i + 1), 0.0, 1.0) for i in range(8)]
    refused = feed(bridge, steady + walking)
    assert not any(refused[:20])
    assert refused[20] is False, "one 14 cm step alone is allowed"
    assert all(refused[23:]), refused[20:]
    # the furthest position believed stays within the allowance for 0.1 s
    assert bridge.good.pos[0] <= bridge.jump_m + bridge.max_speed_ms * 0.1 + 1e-9


def test_a_short_gap_in_vicon_during_a_fast_pass_is_bridged():
    """At 1 m/s the drone is 25 cm further on after a quarter of a second
    without Vicon. That is where it should be, not a glitch. (Refusing it
    would end every such pass in a landing without Vicon.)"""
    from windmap_hw.vicon import ViconSample
    for speed, gap_s in ((1.0, 0.20), (1.0, 0.28), (0.9, 0.25), (0.5, 0.29)):
        bridge = ViconBridge(cf=None, vicon=None)
        at = lambda t: (speed * t, 0.0, 1.0)
        before = [0.005 * i for i in range(60)]
        after = [before[-1] + gap_s + 0.005 * i for i in range(20)]
        refused = []
        for i, t in enumerate(before + after):
            sample = ViconSample(seq=i, t_host=1000.0 + t, frame=i, latency=0.014,
                                 valid=True, pos=at(t), quat=(0.0, 0.0, 0.0, 1.0))
            refused.append(bridge._jumped(sample))
            if not refused[-1]:
                bridge._accept(sample)
        assert not any(refused), (speed, gap_s, refused[55:])


def test_one_odd_frame_does_not_spoil_what_follows():
    """A frame 14 cm out is small enough to be believed. The frames after it
    must still be: the bridge's idea of how the drone is moving must not be
    thrown by one frame."""
    bridge = ViconBridge(cf=None, vicon=None)
    path = [(0.0, 0.0, 1.0)] * 30 + [(0.14, 0.0, 1.0)] + [(0.0, 0.0, 1.0)] * 40
    assert not any(feed(bridge, path))


def test_the_jump_test_uses_the_steady_clock():
    """The laptop's date being set back in mid-flight must not make every
    later sample look like a jump."""
    from windmap_hw.vicon import ViconSample
    bridge = ViconBridge(cf=None, vicon=None)
    refused = []
    for i in range(80):
        t = 0.005 * i
        wall = 1000.0 + t - (5.0 if i >= 40 else 0.0)        # the date jumps back 5 s
        sample = ViconSample(seq=i, t_host=wall, frame=i, latency=0.014, valid=True,
                             pos=(1.0 * t, 0.0, 1.0), quat=(0.0, 0.0, 0.0, 1.0),
                             t_mono=50.0 + t)
        refused.append(bridge._jumped(sample))
        if not refused[-1]:
            bridge._accept(sample)
    assert not any(refused)


def test_a_position_that_jumps_and_stays_wrong_is_never_believed():
    """The allowance stops growing after 0.1 s, so waiting does not help a
    wrong position: the bridge keeps refusing until it gives up (and the
    flight is landed)."""
    bridge = ViconBridge(cf=None, vicon=None)
    path = [(0.0, 0.0, 1.0)] * 20 + [(0.6, 0.0, 1.0)] * 100       # wrong for 0.5 s
    assert all(feed(bridge, path)[20:])
