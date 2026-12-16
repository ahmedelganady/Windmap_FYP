"""Vicon reader checks against the simulated Vicon PC (a real child process)."""
import math
import time

import pytest

from windmap_hw import config, drones
from windmap_hw.recording import load_vicon, read_meta
from windmap_hw.vicon import ViconError, ViconReader, parse_pose, quat_to_rpy_deg

OURS = drones.get().vicon_object      # the only object the reader may read


# --- pure conversions --------------------------------------------------------

def test_parse_pose_converts_mm_to_m_and_reorders_the_quaternion():
    half = math.radians(90) / 2                       # 90 deg yaw
    pos, quat = parse_pose([1500.0, -250.0, 1000.0],
                           [math.cos(half), 0.0, 0.0, math.sin(half)])   # w, x, y, z
    assert pos == (1.5, -0.25, 1.0)
    assert quat == pytest.approx((0.0, 0.0, math.sin(half), math.cos(half)))  # x, y, z, w
    assert quat_to_rpy_deg(*quat) == pytest.approx((0.0, 0.0, 90.0))


def test_parse_pose_rejects_untracked_and_broken_data():
    ok = [1.0, 0.0, 0.0, 0.0]
    assert parse_pose(None, ok) is None                       # occluded
    assert parse_pose([1.0, 2.0, 3.0], None) is None
    assert parse_pose([0.0, 0.0, 0.0], ok) is None            # SDK's zero-when-occluded
    assert parse_pose([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0]) is None
    assert parse_pose([float("nan"), 2.0, 3.0], ok) is None


def test_right_handed_angles():
    s, c = math.sin(math.radians(15)), math.cos(math.radians(15))    # 30 deg turns
    assert quat_to_rpy_deg(s, 0, 0, c) == pytest.approx((30.0, 0.0, 0.0))
    assert quat_to_rpy_deg(0, s, 0, c) == pytest.approx((0.0, 30.0, 0.0))
    assert quat_to_rpy_deg(0, 0, s, c) == pytest.approx((0.0, 0.0, 30.0))


# --- bookkeeping, fed by hand (no process) ------------------------------------

def test_dropouts_and_gaps_are_counted():
    reader = ViconReader(fake={})
    pose = ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
    for i, p in enumerate([pose, pose, None, None, None, pose, None, pose]):
        reader._ingest(("sample", 100.0 + i * 0.005, 500 + i, 0.014, p))
    assert reader.frames == 8 and reader.invalid == 4 and reader.dropouts == 2
    assert reader.longest_gap_s == pytest.approx(0.020)
    assert reader.latest().valid and reader.latest().seq == 7
    assert reader.wait_new(after_seq=7, timeout=0.05) is None
    assert reader.wait_new(after_seq=3, timeout=0.05).seq == 7


# --- the real path: child process + pipe --------------------------------------

def test_reads_only_our_object_in_metres():
    with ViconReader(fake={}) as vicon:
        assert "Crazyflie_R" in vicon.subjects and OURS in vicon.subjects
        first = vicon.require_object()
        assert first.valid
        time.sleep(1.2)
        rate = vicon.rate_hz
        samples = []
        vicon.add_listener(samples.append)
        time.sleep(0.3)
    assert 170 < rate < 215
    assert len(samples) > 40
    for s in samples:
        x, y, z = s.pos
        assert math.hypot(x, y) == pytest.approx(0.5, abs=1e-6)     # the 0.5 m circle
        assert 0.89 < z < 1.11                                      # never the 9 m object
        assert s.latency == pytest.approx(0.014)
        assert s.quat[0] == s.quat[1] == 0.0 and s.quat[3] > 0.9    # qw is last
    assert vicon.summary()["invalid"] == 0


def test_missing_object_is_an_error_and_never_replaced_by_another():
    with ViconReader(fake={"objects": ["Crazyflie_R", "Wand"]}) as vicon:
        time.sleep(0.3)
        with pytest.raises(ViconError) as error:
            vicon.require_object(timeout=0.3)
        assert "Crazyflie_R" in str(error.value) and OURS in str(error.value)
        assert vicon.frames > 20 and vicon.invalid == vicon.frames
        assert vicon.latest().pos is None


def test_occlusion_shows_as_invalid_samples_and_in_the_file(tmp_path):
    path = tmp_path / "vicon.csv"
    with ViconReader(fake={"dropouts": [(0.4, 0.6)]}) as vicon:
        with vicon.record(path, notes="occlusion test"):
            time.sleep(1.0)
    assert vicon.dropouts == 1
    assert 0.19 < vicon.longest_gap_s < 0.30
    df = load_vicon(path)
    lost = df[df.valid == 0]
    assert 25 <= len(lost) <= 50                   # 0.2 s at 200 Hz
    assert lost[["x", "qw"]].isna().all().all()
    assert df[df.valid == 1][["x", "y", "z", "qw"]].notna().all().all()
    assert read_meta(path)["notes"] == "occlusion test"
    assert "not tracked" in read_meta(path)["result"]


def test_zero_position_occlusion_bug_is_caught():
    with ViconReader(fake={"dropouts": [(0.2, 0.4)], "zero_bug": True}) as vicon:
        time.sleep(0.7)
    assert 25 <= vicon.invalid <= 50


def test_stalled_stream_goes_stale_and_can_still_be_stopped():
    vicon = ViconReader(fake={"stall_at": 0.4}).start()
    time.sleep(1.0)
    assert vicon.latest().age() > 0.4              # nothing new is arriving
    assert vicon.rate_hz < 150
    started = time.time()
    vicon.stop()                                   # child is blocked: gets killed
    assert time.time() - started < 3.5


def test_unreachable_vicon_fails_cleanly():
    with pytest.raises(ViconError, match="refused"):
        ViconReader(fake={"reachable": False}).start(timeout=5)


# --- things that must not stop the stream -----------------------------------------

def test_a_recording_that_fails_does_not_stop_the_stream():
    """The CSV writer is called for every frame, on the thread that also hands
    the frames to the bridge. A full disk must cost the recording, not the
    positions the drone is flying on."""
    reader = ViconReader(fake={})
    seen = []

    def full_disk(sample):
        raise OSError("No space left on device")

    reader.add_listener(full_disk)
    reader.add_listener(seen.append)
    pose = ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
    for i in range(5):
        reader._ingest(("sample", 100.0 + i * 0.005, 500 + i, 0.014, pose))
    assert reader.frames == 5 and len(seen) == 5 and reader.latest().seq == 4
    assert reader.listener_errors == 5 and "No space left" in reader.listener_error
    assert reader.summary()["not_recorded"] == 5


def test_the_vicon_process_survives_a_closed_terminal_and_a_kill():
    """Closing the terminal window sends SIGHUP to every process of the
    program, `kill` sends SIGTERM. The main program lands the drone on those;
    Vicon must keep streaming while it does."""
    import os
    import signal
    with ViconReader(fake={}) as vicon:
        vicon.require_object()
        for name in ("SIGHUP", "SIGTERM", "SIGINT"):
            os.kill(vicon._proc.pid, getattr(signal, name))
            time.sleep(0.3)
            assert vicon._proc.is_alive(), f"{name} ended the Vicon process"
            assert vicon.latest().age() < 0.1, f"no frames after {name}"
        started = time.time()
    assert time.time() - started < 3.5             # and it can still be stopped
