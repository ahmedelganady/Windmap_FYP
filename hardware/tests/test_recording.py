"""Run folders, the CSV format and the time alignment used when loading."""
import numpy as np

from windmap_hw import config, drones
from windmap_hw.recording import (CsvLog, load_vicon, new_run, read_meta,
                                  tick_to_host_time)
from windmap_hw.vicon import VICON_COLUMNS, quat_to_rpy_deg


def test_new_run_makes_a_dated_folder_with_notes(tmp_path):
    run = new_run("hover fan 50%", notes="line one\nline two", data_dir=tmp_path)
    assert run.parent.parent == tmp_path
    assert run.name.endswith("_hover_fan_50")
    assert (run / "notes.txt").read_text() == "line one\nline two\n"
    again = new_run("hover fan 50%", data_dir=tmp_path)
    assert again != run and again.exists()


def test_csv_round_trip_keeps_metadata_on_comment_lines(tmp_path):
    path = tmp_path / "a.csv"
    log = CsvLog(path, ["t", "v"], {"notes": "fan, 50 %: gusty\nsecond line", "rate": 100})
    log.write([1.0, 2])
    log.write([2.0, 3])
    log.close({"rows": log.rows})
    log.write([9.0, 9])                  # late packet after close is ignored
    meta = read_meta(path)
    assert meta == {"notes": "fan, 50 %: gusty | second line", "rate": "100", "rows": "2"}
    lines = path.read_text().splitlines()
    assert lines[2] == "t,v" and lines[-1] == "# rows: 2" and len(lines) == 6


def test_tick_to_host_time_recovers_the_clock_offset_despite_radio_delay():
    rng = np.random.default_rng(0)
    tick = np.arange(0, 60_000, 10) + 5_000_000          # 60 s at 100 Hz
    offset, drift = 1_797_000_000.0, 40e-6               # drone clock 40 ppm fast
    true_host = offset + tick / 1000.0 * (1 + drift)
    delay = 0.002 + rng.exponential(0.004, tick.size)    # 2 ms floor, long tail
    estimate = tick_to_host_time(tick, true_host + delay)
    error = estimate - (true_host + 0.002)               # floor is not observable
    assert np.abs(error).max() < 0.002


def test_load_vicon_adds_capture_time_and_angles(tmp_path):
    path = tmp_path / "vicon.csv"
    quat = (0.0, 0.2588190, 0.0, 0.9659258)              # +30 deg about y
    log = CsvLog(path, VICON_COLUMNS, {"object": drones.get().vicon_object})
    log.write([100.014, 7, 0.014, 1, 1.0, 2.0, 3.0, *quat])
    log.write([100.019, 8, 0.014, 0] + [""] * 7)
    log.close()
    df = load_vicon(path)
    assert abs(df.t[0] - 100.0) < 1e-9
    assert np.allclose(df.loc[0, ["roll", "pitch", "yaw"]].astype(float),
                       quat_to_rpy_deg(*quat), atol=1e-4)
    assert abs(df.pitch[0] - 30.0) < 1e-3
    assert df.valid.tolist() == [1, 0] and np.isnan(df.x[1])
