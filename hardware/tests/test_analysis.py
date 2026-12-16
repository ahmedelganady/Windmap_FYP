"""The analysis tools, each against a case with a known answer."""
import math

import numpy as np
import pandas as pd
import pytest

from windmap_hw import analysis, handoff


def test_hover_thrust_check_converts_rev_per_min_to_rad_per_s():
    # One rotor at 15,000 rev/min turns at 15000 * 2 pi / 60 = 1570.8 rad/s.
    assert analysis.RPM_TO_RAD_S == pytest.approx(2 * math.pi / 60)
    thrust = analysis.thrust_from_rpm([15000.0] * 4)
    assert thrust == pytest.approx(4 * 4.26e-8 * 1570.796 ** 2, rel=1e-6)       # 0.4204 N
    # A 46 g drone weighs 0.4513 N and needs about 15,540 rev/min per rotor.
    check = analysis.hover_thrust_check([15540.0] * 4, 0.046)
    assert check["weight_n"] == pytest.approx(0.4513, abs=1e-4)
    assert check["rpm_expected"] == pytest.approx(15540, abs=5)
    assert check["ratio"] == pytest.approx(1.0, abs=0.002) and check["ok"]


def test_hover_thrust_check_flags_a_mismatch_over_ten_percent():
    assert analysis.hover_thrust_check([16250.0] * 4, 0.046)["ok"]          # +9 % thrust
    assert not analysis.hover_thrust_check([16400.0] * 4, 0.046)["ok"]      # +11 %
    assert not analysis.hover_thrust_check([15540.0] * 4, 0.057)["ok"]      # wrong mass


def test_lean_signs_match_the_convention_in_the_module_header():
    # Nose down by 10 degrees (right-handed pitch +10): gravity's reaction
    # moves towards -x, and the lean is +10 towards the front.
    ax, ay, az = analysis.up_in_body(0.0, 10.0)
    lean_x, lean_y = analysis.lean_from_acc(ax, ay, az)
    assert (float(lean_x), float(lean_y)) == pytest.approx((10.0, 0.0), abs=1e-9)
    # Right side down by 5 degrees (roll +5): the lean is -5 towards the left.
    lean_x, lean_y = analysis.lean_from_acc(*analysis.up_in_body(5.0, 0.0))
    assert (float(lean_x), float(lean_y)) == pytest.approx((0.0, -5.0), abs=1e-9)


def test_body_and_world_axes_convert_both_ways():
    forward, left = analysis.to_body(1.0, 0.0, 90.0)       # facing +y, moving along +x
    assert (forward, left) == pytest.approx((0.0, -1.0), abs=1e-12)      # = moving to its right
    assert analysis.to_world(forward, left, 90.0) == pytest.approx((1.0, 0.0), abs=1e-12)


def test_split_headings_separates_what_turns_with_the_drone():
    body, room = (0.3, -0.5), (0.2, 0.1)
    headings = [0.0, 90.0, 180.0, 270.0]
    x, y = [], []
    for heading in headings:
        rx, ry = analysis.to_body(room[0], room[1], heading)
        x.append(body[0] + rx)
        y.append(body[1] + ry)
    bx, by, rx, ry, leftover = analysis.split_headings(headings, x, y)
    assert (bx, by, rx, ry) == pytest.approx((*body, *room), abs=1e-9) and leftover < 1e-9


def test_time_shift_finds_which_signal_is_late():
    t = np.arange(0.0, 20.0, 0.01)
    signal = np.sin(2 * np.pi * 1.3 * t) + 0.5 * np.sin(2 * np.pi * 0.4 * t)
    late = np.interp(t - 0.014, t, signal)                 # the same, 14 ms later
    shift, alike = analysis.time_shift(t, signal, t, late)
    assert shift == pytest.approx(0.014, abs=0.002) and alike > 0.99
    shift, _ = analysis.time_shift(t, late, t, signal)
    assert shift == pytest.approx(-0.014, abs=0.002)


def test_noise_reports_spread_of_samples_and_of_one_second_averages():
    rng = np.random.default_rng(1)
    white = rng.normal(0.0, 1.0, 60_000)
    n = analysis.noise(white, 100.0)
    assert n["std"] == pytest.approx(1.0, rel=0.03)
    assert n["std_1s"] == pytest.approx(0.1, rel=0.15)     # 100 independent samples a second
    assert n["corr_s"] < 0.03
    slow = np.convolve(white, np.ones(100) / 10.0, mode="same")      # alike for about 1 s
    assert analysis.noise(slow, 100.0)["corr_s"] == pytest.approx(1.0, rel=0.3)


def test_fit_drag_recovers_slope_offset_and_a_curved_term():
    rng = np.random.default_rng(2)
    u = np.repeat([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0], 6)
    spin = 1.0 + 0.02 * np.abs(u)
    straight = 0.62 * u * spin + 0.05 + rng.normal(0.0, 0.01, len(u))
    fit = analysis.fit_drag(u, spin, straight)
    assert fit["k"] == pytest.approx(0.62, abs=3 * fit["k_se"]) and fit["k_se"] < 0.01
    assert fit["offset"] == pytest.approx(0.05, abs=0.01)
    assert abs(fit["q_t"]) < 3.0                                     # no curve to find
    assert (fit["speed_min"], fit["speed_max"]) == (0.0, 1.0)
    assert fit["rmse_ms"] == pytest.approx(0.01 / 0.62, rel=0.4)

    curved = straight + 0.2 * u * np.abs(u)
    fit = analysis.fit_drag(u, spin, curved)
    assert fit["q"] == pytest.approx(0.2, abs=0.03) and abs(fit["q_t"]) > 5.0
    assert analysis.airspeed_from(0.62 * 0.5 * 1.0 + 0.05, 1.0, 0.62, 0.05) == pytest.approx(0.5)


def test_steady_part_picks_the_longest_stretch_at_the_commanded_speed():
    t = np.arange(0.0, 6.0, 0.01)
    speed = np.clip(t / 1.5, 0.0, 1.0)                   # speeds up for 1.5 s, then holds 1 m/s
    speed[t > 5.0] = 0.2                                 # and brakes at the end
    rows = pd.DataFrame({"t": t, "speed": speed})
    part = analysis.steady_part(rows, 1.0)
    assert part.t.iloc[0] == pytest.approx(1.35, abs=0.02)           # within 10 % from 0.9 m/s
    assert part.t.iloc[-1] == pytest.approx(5.0, abs=0.02)
    assert analysis.steady_part(rows, 2.0) is None                   # never reached


def test_frame_times_replaces_jittery_arrival_times_with_an_even_clock():
    rng = np.random.default_rng(3)
    frame = np.arange(4000)
    taken = 100.0 + frame / 200.0
    arrived = taken + 0.004 + rng.uniform(0.0, 0.006, len(frame))    # 4 to 10 ms on the network
    t = analysis.frame_times(frame, arrived)
    assert np.diff(t) == pytest.approx(0.005, abs=1e-5)              # even again
    assert np.mean(t - taken) == pytest.approx(0.004, abs=0.001)     # the fastest delivery


def test_complementary_lean_follows_a_slow_tilt():
    t = np.arange(0.0, 20.0, 0.01)
    pitch = 5.0 * np.sin(2 * np.pi * t / 10.0)
    ax, ay, az = analysis.up_in_body(0.0, pitch)
    cf = pd.DataFrame({"t": t, "acc.x": ax, "acc.y": ay, "acc.z": az, "gyro.x": 0.0,
                       "gyro.y": np.gradient(pitch, t), "gyro.z": 0.0})
    lean_x, lean_y = analysis.complementary_lean(cf)
    assert np.max(np.abs(lean_x - pitch)) < 0.05 and np.max(np.abs(lean_y)) < 0.05


# --- the store of saved values ---------------------------------------------------

def test_saved_values_come_back_with_their_run_and_history():
    meta = {"run": "2026-12-16/101500_e05", "started": "2026-12-16T10:15:00",
            "battery": "B2", "hat_fit": "fit3", "notes": "first"}
    assert handoff.get("kaus_v0", "e05.hold_rms_m", 0.05) == 0.05      # nothing saved: default
    handoff.save("kaus_v0", "e05_hover_baseline",
                 {"e05.hold_rms_m": (0.012, "m", "E6"), "e05.draught_ms": ([0.01, 0.0], "m/s", "E6")},
                 meta)
    handoff.save("kaus_v0", "e05_hover_baseline", {"e05.hold_rms_m": (0.015, "m", "E6")},
                 dict(meta, battery="B3", run="2026-12-17/090000_e05", started="2026-12-17T09:00:00"))
    assert handoff.get("kaus_v0", "e05.hold_rms_m") == 0.015           # the latest
    assert handoff.get("kaus_v0", "e05.draught_ms") == [0.01, 0.0]
    saved = handoff.load("kaus_v0")["values"]["e05.hold_rms_m"]
    assert saved["run"] == "2026-12-17/090000_e05" and saved["date"] == "2026-12-17"
    history = handoff.history("kaus_v0", "e05_hover_baseline")
    assert [h["battery"] for h in history] == ["B2", "B3"]
    assert history[0]["hat_fit"] == "fit3" and history[0]["values"]["e05.hold_rms_m"] == 0.012


def test_simulated_values_are_kept_apart_from_real_ones():
    handoff.save("kaus_v0", "e01_bench", {"e01.warmup_s": (93.0, "s", "")}, {}, simulated=True)
    assert handoff.get("kaus_v0", "e01.warmup_s", 120.0) == 120.0
    assert handoff.get("kaus_v0", "e01.warmup_s", 120.0, simulated=True) == 93.0
    assert handoff.file_for("kaus_v0", True) != handoff.file_for("kaus_v0", False)


# --- faults an independent review found in the shared tools ------------------------

def test_fit_line_finds_a_slope_when_x_is_a_large_number():
    """x in "minutes since 1970" is about 30 million with a spread of a few.
    Fitted as it stands, the slope comes out as 0."""
    minutes = 29_900_000.0 + np.array([0.0, 1.0, 2.0, 3.0])
    line = analysis.fit_line(minutes, 10.0 + 1.2 * (minutes - minutes[0]))
    assert line["slope"] == pytest.approx(1.2, abs=1e-6)
    assert line["intercept"] + line["slope"] * minutes[0] == pytest.approx(10.0, abs=1e-3)
    # and an ordinary case still gives the ordinary answer, with its uncertainty
    x = np.arange(50.0)
    noisy = 2.0 * x + 1.0 + np.random.default_rng(1).normal(0, 0.5, 50)
    line = analysis.fit_line(x, noisy)
    assert line["slope"] == pytest.approx(2.0, abs=3 * line["slope_se"])
    assert line["intercept"] == pytest.approx(1.0, abs=3 * line["intercept_se"])


def test_time_shift_says_not_found_when_the_answer_is_outside_the_search():
    t = np.arange(0.0, 20.0, 0.01)
    signal = np.sin(2 * np.pi * 1.3 * t) + 0.5 * np.sin(2 * np.pi * 0.4 * t)
    late = np.interp(t - 0.300, t, signal)                 # 300 ms: beyond the 250 ms searched
    shift, _ = analysis.time_shift(t, signal, t, late)
    assert math.isnan(shift), "a match at the edge of the search is not an answer"


def test_time_shift_shows_a_mirrored_signal_as_a_negative_match():
    t = np.arange(0.0, 20.0, 0.01)
    signal = np.sin(2 * np.pi * 1.3 * t) + 0.5 * np.sin(2 * np.pi * 0.4 * t)
    shift, alike = analysis.time_shift(t, signal, t, -np.interp(t - 0.020, t, signal))
    assert alike < -0.9
    assert shift == pytest.approx(0.020, abs=0.004)


def test_onto_gives_no_value_across_a_gap():
    table = pd.DataFrame({"t": [0.0, 0.01, 0.02, 5.00, 5.01], "x": [1.0, 1.0, 1.0, 3.0, 3.0]})
    values = analysis.onto([0.015, 0.05, 2.5, 4.97, 5.005, 9.0], table, "x")
    assert values[0] == 1.0 and values[4] == 3.0
    assert values[1] == pytest.approx(1.0, abs=0.02) and values[3] == pytest.approx(3.0, abs=0.02)
    assert math.isnan(values[2]) and math.isnan(values[5])      # mid-gap; after the end
    assert len(analysis.onto([1.0], table.iloc[:0], "x")) == 1


def test_block_means_and_standard_error_cope_with_nothing():
    t, means = analysis.block_means([], [])
    assert len(t) == 0 and len(means) == 0
    assert math.isnan(analysis.standard_error([], []))


def recording(tmp_path, experiment="e05_hover_baseline", **options):
    """A short simulated flight on disk. Returns its folder."""
    from windmap_hw import sim

    def hover(f):
        f.takeoff(1.0)
        f.hold(6.0, label="hover")

    folder = tmp_path / "data" / "_dry_run" / "2026-12-16" / f"120000_{experiment}"
    with sim.OfflineSession(experiment, folder, sim.World(), **options) as s:
        s.fly(hover)
    return folder


def test_a_run_of_another_experiment_is_refused(tmp_path):
    folder = recording(tmp_path, "e05_hover_baseline")
    assert analysis.find_run(str(folder), "e05_hover_baseline") == folder
    with pytest.raises(SystemExit, match="is a run of 'e05_hover_baseline', not of 'e06"):
        analysis.find_run(str(folder), "e06_speed_passes")
    with pytest.raises(SystemExit, match="add --dry-run"):
        analysis.find_run(None, "e06_speed_passes")              # none found among real runs


@pytest.mark.parametrize("damage, says", [
    (lambda f: (f / "events.csv").unlink(), "no events.csv"),
    (lambda f: (f / "cf.csv").unlink(), "no drone log"),
    (lambda f: (f / "cf.csv").write_text(""), "empty or cut off|no drone log"),
    (lambda f: (f / "vicon.csv").unlink(), "no tracked Vicon frames"),
])
def test_a_damaged_recording_ends_in_one_sentence(tmp_path, damage, says):
    folder = recording(tmp_path)
    damage(folder)
    with pytest.raises(SystemExit, match=says):
        analysis.load(folder, quiet=True, need_vicon=True)


def test_motor_speeds_of_65535_mean_no_reading(tmp_path):
    folder = recording(tmp_path)
    text = (folder / "cf.csv").read_text().splitlines()
    header = next(i for i, line in enumerate(text) if "motor.m1_rpm" in line and "," in line)
    column = text[header].split(",").index("motor.m1_rpm")
    rows = [i for i in range(header + 1, len(text)) if text[i] and not text[i].startswith("#")]
    for i in rows[200:205]:                                # five readings in a row
        cells = text[i].split(",")
        cells[column] = "65535"
        text[i] = ",".join(cells)
    (folder / "cf.csv").write_text("\n".join(text) + "\n")
    run = analysis.load(folder, quiet=True)
    assert "65535" in run.rpm_note and run.has_rpm
    assert run.cf["motor.m1_rpm"].max() < 30000, "65535 must not be used as a speed"
    assert run.cf["motor.m1_rpm"].notna().all(), "a short gap is filled from its neighbours"


class _Args:
    save, force = True, False


def test_finish_refuses_an_unfinished_run_and_values_that_are_not_numbers(tmp_path, capsys):
    folder = recording(tmp_path)
    run = analysis.load(folder, quiet=True)
    good = {"e05.hold_rms_m": (0.012, "m", "E6")}

    report = analysis.Report()
    assert analysis.finish(run, "e05_hover_baseline", good, report, _Args())
    assert handoff.get("kaus_v0", "e05.hold_rms_m", None, simulated=True) == 0.012

    # a value that could not be worked out: nothing is saved without --force...
    values = dict(good, **{"e05.draught_ms": (float("nan"), "m/s", "E6")})
    values["e05.hold_rms_m"] = (0.5, "m", "E6")
    assert not analysis.finish(run, "e05_hover_baseline", values, analysis.Report(), _Args())
    assert "Could not be worked out, so never saved: e05.draught_ms" in capsys.readouterr().out
    assert handoff.get("kaus_v0", "e05.hold_rms_m", None, simulated=True) == 0.012
    # ...and with --force the rest is saved, marked as forced, the NaN never
    forced = _Args()
    forced.force = True
    analysis.finish(run, "e05_hover_baseline", values, analysis.Report(), forced)
    saved = handoff.load("kaus_v0", simulated=True)
    assert saved["values"]["e05.hold_rms_m"]["value"] == 0.5
    assert saved["values"]["e05.hold_rms_m"]["forced"] is True
    assert "e05.draught_ms" not in saved["values"]
    # saving the same run again replaced its entry: one run, one line of history
    assert len(handoff.history("kaus_v0", "e05_hover_baseline", simulated=True)) == 1

    # a run that was stopped early is a failed check
    run.meta["outcome"] = "stopped with Ctrl-C"
    report = analysis.Report()
    assert not analysis.finish(run, "e05_hover_baseline", good, report, _Args())
    assert report.failed == ["the run finished"]
    # ...and so is one whose radio link died before the end
    run.meta["outcome"], run.meta["log_silent_s"] = "completed", 4.8
    report = analysis.Report()
    analysis.finish(run, "e05_hover_baseline", good, report, _Args())
    assert report.failed == ["the drone's log ran to the end"]


@pytest.mark.parametrize("lag_ms", [-20, 20, 45, 100, 150, 200, 240])
def test_time_shift_on_a_steady_back_and_forth_twist(lag_ms):
    """A hand twisting a drone to and fro makes a near-perfect sine wave. It
    matches itself upside down half a cycle away (294 ms at 1.7 Hz), which
    must not be mistaken for the answer."""
    t = np.arange(0.0, 15.0, 0.01)
    twist = np.sin(2 * np.pi * 1.7 * t)
    shift, alike = analysis.time_shift(t, twist, t, np.interp(t - lag_ms / 1000.0, t, twist))
    assert alike > 0.95
    assert shift == pytest.approx(lag_ms / 1000.0, abs=0.004)
