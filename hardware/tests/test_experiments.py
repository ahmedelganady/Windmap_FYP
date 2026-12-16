"""Each experiment, start to finish, against the simulated drone.

The simulator is built from numbers written in sim.SimParams (drag, sensor
offsets, hat tilt...). These tests run an experiment's own steps in simulated
time, analyse the recording with the experiment's own analyse.py, and check
that the analysis gets those numbers back. That tests the scripts and the
maths. It says nothing about the real drone.
"""
import math
import re
import sys

import numpy as np
import pytest

from conftest import load_script
from windmap_hw import analysis, arena, config, drone, flight, handoff, session, sim, vicon
from windmap_hw.safety import Limits

FOLDERS = ["e01_bench", "e02_vicon_agreement", "e03_tracking_volume", "e04_first_flights",
           "e05_hover_baseline", "e06_speed_passes", "e07_validation"]
TRUTH = sim.SimParams()


def run_main(monkeypatch, script, *arguments):
    """Call a script's main() as if from the command line WITHOUT --dry-run,
    i.e. as a hardware run. Opening a session is replaced by a tripwire, so
    this can only ever show that the script stops before it gets that far.
    Returns the message it exited with."""
    def tripwire(*_args, **_kwargs):
        raise AssertionError("the script went on to open a hardware session")
    monkeypatch.setattr(session, "open_session", tripwire)
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code not in (0, None)
    return str(stop.value.code)


def offline(tmp_path, experiment, steps, world=None, name=None, **session_options):
    """Run `steps(session)` in simulated time; return the loaded recording."""
    folder = tmp_path / "data" / "_dry_run" / "2026-12-16" / (name or f"120000_{experiment}")
    with sim.OfflineSession(experiment, folder, world or sim.World(), **session_options) as s:
        steps(s)
    return analysis.load(folder, quiet=True, align=experiment != "e02_vicon_agreement")


def value(values, key):
    return values[key][0]


def by_way(values, key):
    """A value saved as one number per way of measuring, as {way: number}."""
    return dict(zip(analysis.WAYS, value(values, key)))


def printed(capsys, values=None):
    """What has been printed since this was last called, followed (if given)
    by the block of values as the user sees it."""
    if values is not None:
        handoff.show(values)
    return capsys.readouterr().out


def line_with(text, words):
    """The one printed line that contains `words`."""
    found = [line for line in text.splitlines() if words in line]
    assert len(found) == 1, f"{len(found)} lines contain {words!r}"
    return found[0]


def assert_no_empty_numbers(text):
    """Nothing printed as "nan", and no "-0.00" or "-0" standing for zero.
    ("+-0.00" is an uncertainty of zero, and "-0.05" a real number: both fine.)"""
    assert not re.search(r"\bnan\b", text), line_with(text, "nan")
    minus_zero = re.search(r"(?<![\d.+eE])-0(\.0+)?(?![\d.])", text)
    assert not minus_zero, text[max(0, minus_zero.start() - 60):minus_zero.end() + 20]


@pytest.fixture(scope="module")
def flown_once(tmp_path_factory):
    """Simulated flights that several tests look at, each flown only once.

    flown_once(name, fly) calls fly(folder) the first time that name is asked
    for and keeps the recording; after that it loads the same recording again.
    Each test still analyses it itself, with its own empty calibration folder.
    """
    root, folders = tmp_path_factory.mktemp("flown_once"), {}

    def get(name, fly):
        if name not in folders:
            folders[name] = fly(root / name).folder
        return analysis.load(folders[name], quiet=True)
    return get


class NoMotorSpeeds(sim.World):
    """A drone whose log holds the firmware's "no reading" value (65535) for
    every motor speed."""
    def read(self, name):
        return 65535.0 if name.endswith("_rpm") else super().read(name)


# --- E1 to E3: no flight ------------------------------------------------------------

def test_e1_recovers_settle_time_gyro_bias_and_the_tilt_offset(tmp_path):
    world = sim.World(sim.SimParams(boot_age_s=8.0))
    run = offline(tmp_path, "e01_bench", load_script("e01_bench", "run").procedure,
                  world, vicon=False)
    values, report = load_script("e01_bench", "analyse").analyse(run)
    assert not report.failed, report.failed
    # The simulated tilt error is 1.2 deg at power-on and dies away over 25 s:
    # it is within 0.1 deg after 25 * ln(12) = 62 s. Saved with a 30 s margin.
    assert value(values, "e01.warmup_s") == pytest.approx(62 + 30, abs=4)
    assert value(values, "e01.gyro_bias_dps") == pytest.approx(TRUTH.gyro_bias_dps, abs=0.01)
    # IMU tilt (roll -0.42, pitch +0.16) as a lean: +0.16 to the front, +0.42 to the left.
    assert value(values, "e01.rest_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.02)
    assert value(values, "e01.rest_acc_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.02)


def test_e1_flags_a_drone_that_was_moved_at_power_on(tmp_path):
    params = sim.SimParams(boot_age_s=8.0, gyro_bias_dps=(0.02, -0.03, 0.40))
    run = offline(tmp_path, "e01_bench", load_script("e01_bench", "run").procedure,
                  sim.World(params), vicon=False)
    _, report = load_script("e01_bench", "analyse").analyse(run)
    assert "gyro bias" in report.failed and "heading creep" in report.failed


def test_e2_recovers_the_hat_tilt_and_the_time_lag(tmp_path):
    run = offline(tmp_path, "e02_vicon_agreement",
                  load_script("e02_vicon_agreement", "run").procedure)
    values, report = load_script("e02_vicon_agreement", "analyse").analyse(run)
    assert not report.failed, report.failed
    # hat (roll 0.80, pitch -0.50) minus IMU (roll -0.42, pitch 0.16), as leans
    assert value(values, "e02.hat_lean_offset_deg") == pytest.approx([-0.66, -1.22], abs=0.03)
    # Vicon reports 14 ms of delay but the simulated one has 6 ms more.
    assert value(values, "e02.vicon_late_s") == pytest.approx(TRUTH.vicon_extra_delay_s, abs=0.004)


def test_e3_recommends_a_box_inside_what_vicon_tracks(tmp_path):
    run_py = load_script("e03_tracking_volume", "run")
    run = offline(tmp_path, "e03_tracking_volume", run_py.procedure, run_py.dry_run_world(),
                  bridge=False)
    values, report = load_script("e03_tracking_volume", "analyse").analyse(run)
    assert not report.failed, report.failed
    (x_lo, x_hi), (y_lo, y_hi), _ = run_py.dry_run_world().params.vicon_volume
    box_x, box_y = value(values, "e03.box_x"), value(values, "e03.box_y")
    assert x_lo < box_x[0] < box_x[1] < x_hi and y_lo < box_y[0] < box_y[1] < y_hi
    assert box_x[1] - box_x[0] > 2.0 and box_y[1] - box_y[0] > 1.5      # and not needlessly small
    assert value(values, "e03.lane_axis") == "x"
    assert value(values, "e03.lane_m") == pytest.approx(box_x[1] - box_x[0] - 0.6)
    assert value(values, "e03.box_z")[1] > 1.8


# --- E5: hover ------------------------------------------------------------------------

def hover_run(tmp_path, sweep, params=None, **options):
    run_py = load_script("e05_hover_baseline", "run")
    sequence, limits = run_py.SWEEPS[sweep]
    run = offline(tmp_path, "e05_hover_baseline", lambda s: s.fly(sequence),
                  sim.World(params or sim.SimParams()), limits=limits, **options)
    return load_script("e05_hover_baseline", "analyse").analyse(run)


def test_e5_heading_sweep_recovers_offsets_in_still_air(tmp_path):
    values, report = hover_run(tmp_path, "heading")
    assert not report.failed, report.failed
    # Vicon tilt at zero airspeed = how the hat sits: (pitch -0.50, -roll -0.80)
    assert value(values, "e05.vicon_lean_offset_deg") == pytest.approx([-0.50, -0.80], abs=0.05)
    assert value(values, "e05.acc_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.03)
    assert max(abs(w) for w in value(values, "e05.draught_ms")) < 0.05
    # 16,000 rev/min in the simulator; a 46 g drone would need 15,540: 6 % more thrust.
    assert value(values, "e05.hover_rpm") == pytest.approx(TRUTH.hover_rpm, rel=0.002)
    assert value(values, "e05.thrust_over_weight") == pytest.approx(1.06, abs=0.01)
    assert value(values, "e05.hold_rms_m") < 0.02


def test_e5_finds_a_draught_and_its_direction(tmp_path):
    values, report = hover_run(tmp_path, "heading", sim.SimParams(wind=(0.2, -0.1, 0.0)))
    assert "room draught" in report.failed
    assert value(values, "e05.draught_ms") == pytest.approx([0.2, -0.1], abs=0.04)


def test_e5_flags_motor_speeds_that_do_not_carry_the_weight(tmp_path):
    _, report = hover_run(tmp_path, "heading", sim.SimParams(hover_rpm=13500.0))
    assert "thrust matches weight" in report.failed


def test_e5_height_sweep_sees_no_change_with_height(tmp_path):
    values, report = hover_run(tmp_path, "height")
    assert not report.failed, report.failed
    assert max(abs(c) for c in value(values, "e05.height_rpm_change_pct")) < 0.5


def test_e5_saved_runs_build_a_history_across_batteries(tmp_path):
    analyse_py = load_script("e05_hover_baseline", "analyse")
    for battery in ("B1", "B2"):
        run_py = load_script("e05_hover_baseline", "run")
        run = offline(tmp_path, "e05_hover_baseline", lambda s: s.fly(run_py.height_sweep),
                      limits=Limits(max_height_m=1.8), battery=battery, hat_fit="fit1",
                      name=f"12000{battery[1]}_e05")
        values, _ = analyse_py.analyse(run)
        handoff.save(run.drone_name, analyse_py.EXPERIMENT, values, run.meta, run.simulated)
    history = handoff.history("kaus_v0", "e05_hover_baseline", simulated=True)
    assert [h["battery"] for h in history] == ["B1", "B2"] and history[0]["hat_fit"] == "fit1"
    assert "e05.hover_rpm" in history[1]["values"]


# E5: what an independent review found, one test for each.

def hover_flown(tmp_path, sweep, world=None, **options):
    """Fly one E5 sweep in simulated time; returns the recording, not yet analysed."""
    sequence, limits = load_script("e05_hover_baseline", "run").SWEEPS[sweep]
    return offline(tmp_path, "e05_hover_baseline", lambda s: s.fly(sequence), world,
                   limits=limits, **options)


def still_air_hover(flown_once):
    """The heading sweep in still air, at its full length."""
    return flown_once("e05_heading", lambda folder: hover_flown(folder, "heading"))


class ViconUpIsOff(sim.World):
    """Vicon's "up" leans 0.7 degrees away from true vertical, towards its own
    x axis: every attitude it reports is turned by that much about the room's
    y axis. The air is still."""
    def _true_pose(self):
        x, y, z, qw, qx, qy, qz = super()._true_pose()
        half = math.radians(0.7) / 2.0
        c, s = math.cos(half), math.sin(half)
        # the turn (c, 0, s, 0) applied after the drone's own attitude (quaternion product)
        return (x, y, z, c * qw - s * qy, c * qx + s * qz, c * qy + s * qw, c * qz - s * qx)


class AccelerometerCreeps(sim.World):
    """The accelerometer's forward reading creeps by 0.02 mg each second: about
    0.2 degrees of apparent tilt between the first hover and the last."""
    def _accelerometer(self):
        reading = super()._accelerometer()
        reading[0] += 2.0e-5 * self.t
        return reading


def test_e5_reports_how_fast_the_heading_creeps_and_checks_it(tmp_path):
    # Four hovers (the height sweep). The simulated heading creeps 0.02 deg/s = 1.2 deg/min.
    values, report = hover_run(tmp_path / "usual", "height", time_scale=0.5)
    assert value(values, "e05.heading_creep_deg_per_min") == pytest.approx(
        60.0 * TRUTH.yaw_drift_dps, abs=0.1)
    assert "heading creep" not in report.failed
    # Four times as fast: 19 degrees off by the end of a four-minute flight,
    # just short of the 20 at which the safety monitor lands the drone.
    values, report = hover_run(tmp_path / "fast", "height", sim.SimParams(yaw_drift_dps=0.08),
                               time_scale=0.5)
    assert value(values, "e05.heading_creep_deg_per_min") == pytest.approx(4.8, abs=0.2)
    assert "heading creep" in report.failed


def test_e5_analyses_a_quick_run_and_says_which_hover_was_too_short(tmp_path, capsys):
    values, report = hover_run(tmp_path, "heading", time_scale=0.2)     # as --quick flies it
    out = printed(capsys, values)
    assert "hover 'heading_0_again'" in report.failed
    assert "too short to analyse" in line_with(out, "] hover 'heading_0_again'")
    # The four hovers that are long enough are still analysed.
    assert "room draught" not in report.failed and "four headings fit" not in report.failed
    assert value(values, "e05.acc_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.05)
    assert_no_empty_numbers(out)


def test_e5_stops_with_one_sentence_when_no_hover_is_long_enough(tmp_path):
    with pytest.raises(SystemExit, match="long enough to analyse"):
        hover_run(tmp_path, "heading", time_scale=0.05)


def test_e5_says_so_when_vicon_did_not_see_a_hover(flown_once, capsys):
    run = still_air_hover(flown_once)
    lost = next(h for h in run.steps(kind="hold") if h["label"] == "heading_90")
    run.vicon = run.vicon[~run.vicon.t.between(lost["t0"], lost["t1"])].reset_index(drop=True)
    values, report = load_script("e05_hover_baseline", "analyse").analyse(run)
    out = printed(capsys, values)
    assert "Vicon saw every hover" in report.failed
    assert "heading_90" in line_with(out, "] Vicon saw every hover")
    assert "holds position" not in report.failed          # judged on the hovers Vicon did see
    # The accelerometer needs no Vicon: its offsets and the draught are still found.
    assert value(values, "e05.acc_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.03)
    assert "room draught" not in report.failed
    assert_no_empty_numbers(out)


def test_e5_does_not_take_a_leaning_vicon_for_a_draught(tmp_path, capsys):
    e5 = load_script("e05_hover_baseline", "analyse")
    run = hover_flown(tmp_path, "heading", ViconUpIsOff(), time_scale=0.5)
    values, report = e5.analyse(run)
    out = printed(capsys)
    # The check goes by the accelerometer, which does not care where "up" is.
    assert "room draught" not in report.failed
    assert max(abs(w) for w in value(values, "e05.draught_ms")) < 0.03
    assert "accelerometer" in line_with(out, "] room draught")
    # Vicon's tilt alone would have shown g x tan(0.7 deg) / 0.6 = 0.2 m/s of air.
    seen = re.search(r"The same from Vicon's tilt: ([\d.]+) m/s", out)
    assert float(seen.group(1)) == pytest.approx(0.2, abs=0.05)
    # The difference between the two, in degrees, is how far Vicon's "up" is off.
    lean = re.search(r"Vicon minus accelerometer: ([-+][\d.]+), ([-+][\d.]+) deg", out)
    assert [float(lean.group(1)), float(lean.group(2))] == pytest.approx([0.7, 0.0], abs=0.15)
    assert "E2 has not saved e02.vicon_vertical_deg" in out
    # Once E2 has saved its own figure, it is printed beside this one.
    handoff.save(run.drone_name, "e02_vicon_agreement",
                 {"e02.vicon_vertical_deg": ([0.7, 0.0], "deg", "")}, run.meta, run.simulated)
    e5.analyse(run)
    assert "E2 saved e02.vicon_vertical_deg = [0.7, 0.0]" in printed(capsys)


def test_e5_turns_tilt_into_wind_with_the_drag_e6_saved(tmp_path, capsys):
    e5 = load_script("e05_hover_baseline", "analyse")
    wind = (0.2, -0.1, 0.0)
    run = hover_flown(tmp_path, "heading", sim.World(sim.SimParams(wind=wind)), time_scale=0.5)
    values, _ = e5.analyse(run)
    assert "an assumed k = 0.6" in line_with(printed(capsys), "] room draught")
    guessed = value(values, "e05.draught_ms")
    # E6 saves [k, offset] for each axis. The simulated drone drags more sideways.
    saved = {f"e06.acc_{axis}": ([k, 0.0], "", "") for axis, k in zip("xy", TRUTH.drag)}
    handoff.save(run.drone_name, "e06_speed_passes", saved, run.meta, run.simulated)
    values, _ = e5.analyse(run)
    assert "from E6" in line_with(printed(capsys), "] room draught")
    measured = value(values, "e05.draught_ms")
    assert measured == pytest.approx(wind[:2], abs=0.006)
    assert abs(measured[0] - wind[0]) < abs(guessed[0] - wind[0])    # one k for both axes was worse


def test_e5_prints_no_reading_when_the_log_has_no_motor_speeds(tmp_path, capsys):
    run = hover_flown(tmp_path, "heading", NoMotorSpeeds(), time_scale=0.5)
    values, report = load_script("e05_hover_baseline", "analyse").analyse(run)
    out = printed(capsys, values)
    assert "thrust matches weight" in report.failed
    sentence = line_with(out, "] thrust matches weight")
    assert "no reading" in sentence and "ratio" not in sentence
    assert "Per motor: no reading" in out
    assert not {"e05.hover_rpm", "e05.thrust_over_weight", "e05.rpm_per_volt"} & set(values)
    assert_no_empty_numbers(out)


def test_e5_drift_sentence_says_what_the_check_found(flown_once, tmp_path, capsys):
    e5 = load_script("e05_hover_baseline", "analyse")
    gate = "accelerometer did not drift during the flight"
    values, report = e5.analyse(still_air_hover(flown_once))
    out = printed(capsys, values)
    assert gate not in report.failed
    assert "within" in line_with(out, f"] {gate}") and "MORE than" not in line_with(out, f"] {gate}")
    # How motor speed changes with battery voltage comes with its uncertainty.
    assert re.search(r"Motor speed changed by [-+]\d+ \+-\d+ rev/min per volt", out)
    assert_no_empty_numbers(out)

    _, report = e5.analyse(hover_flown(tmp_path, "heading", AccelerometerCreeps()))
    sentence = line_with(printed(capsys), f"] {gate}")
    assert gate in report.failed
    assert "front changed by" in sentence and "MORE than" in sentence
    # Every "changed by X deg, within / MORE than the Y allowed" is true as printed.
    claims = re.findall(r"changed by ([\d.]+) deg, (within|MORE than) the ([\d.]+) allowed", sentence)
    assert len(claims) == 2
    for change, verdict, allowed in claims:
        assert (float(change) < float(allowed)) == (verdict == "within")


# --- E6 and E7 (drafts): the drag fit and its validation ---------------------------------

def speed_passes(tmp_path, directions=("nose", "side", "diagonal"), **params):
    run_py = load_script("e06_speed_passes", "run")
    runs = []
    for direction in directions:
        def steps(s, direction=direction):
            s.meta["direction"] = direction
            s.fly(run_py.passes(direction))
        runs.append(offline(tmp_path, "e06_speed_passes", steps,
                            sim.World(sim.SimParams(**params)), name=f"120000_e06_{direction}"))
    return load_script("e06_speed_passes", "analyse").analyse(runs)


def test_e6_recovers_the_drag_and_e7_confirms_it_on_another_flight(tmp_path):
    values, report = speed_passes(tmp_path)
    assert not report.failed, report.failed
    for axis, truth in (("x", TRUTH.drag[0]), ("y", TRUTH.drag[1])):
        assert value(values, f"e06.vicon_{axis}")[0] == pytest.approx(truth, rel=0.05)
        assert value(values, f"e06.acc_{axis}")[0] == pytest.approx(truth, rel=0.03)
        # the simulated filter reports only part of a steady tilt: a smaller k
        assert value(values, f"e06.onboard_{axis}")[0] < 0.95 * truth
        low, high = value(values, f"e06.speed_range_{axis}_ms")
        assert low == pytest.approx(0.25, abs=0.03) and high == pytest.approx(1.0, abs=0.03)

    # E7: a different path, flown by a "different" simulated drone (another seed).
    calibration = {key: v[0] for key, v in values.items()}
    run = offline(tmp_path, "e07_validation",
                  lambda s: s.fly(load_script("e07_validation", "run").circuit(30.0)),
                  sim.World(seed=7))
    result, report = load_script("e07_validation", "analyse").analyse(run, calibration)
    assert not report.failed, report.failed
    by_way = dict(zip(analysis.WAYS, value(result, "e07.rmse_1s_ms")))
    assert by_way["vicon"] < 0.2 and by_way["acc"] < 0.1
    assert by_way["imu"] > by_way["vicon"]            # no position help costs accuracy


def test_e6_notices_drag_that_is_not_a_straight_line(tmp_path):
    _, report = speed_passes(tmp_path, directions=("nose", "side"), drag_quadratic=0.2)
    assert "straight line is enough (forward)" in report.failed
    assert "straight line is enough (sideways)" in report.failed


def test_e7_says_when_a_flight_leaves_the_calibrated_speed_range(tmp_path):
    calibration = {f"e06.{way}_{axis}": [0.6, 0.0] for way in analysis.WAYS for axis in "xy"}
    calibration.update({"e06.speed_range_x_ms": [0.25, 0.5], "e06.speed_range_y_ms": [0.25, 0.5],
                        "e06.hover_rpm_sum": 64000.0})
    run = offline(tmp_path, "e07_validation",
                  lambda s: s.fly(load_script("e07_validation", "run").circuit(30.0)))
    _, report = load_script("e07_validation", "analyse").analyse(run, calibration)
    assert "every leg inside the calibrated range" in report.failed


# E6: what an independent review found, one test for each.

def passes_flown(tmp_path, direction, world=None, sequence=None, **options):
    """Fly one E6 flight in simulated time; returns the recording, not yet analysed."""
    def steps(s):
        s.meta["direction"] = direction
        s.fly(sequence or load_script("e06_speed_passes", "run").passes(direction))
    return offline(tmp_path, "e06_speed_passes", steps, world,
                   name=f"120000_e06_{direction}", **options)


def still_air_passes(flown_once):
    """The nose and the side flight of E6 in still air."""
    return [flown_once(f"e06_{direction}",
                       lambda folder, direction=direction: passes_flown(folder, direction))
            for direction in ("nose", "side")]


def test_e6_quick_and_short_flights_end_in_checks_not_in_a_crash(tmp_path, capsys):
    run_py = load_script("e06_speed_passes", "run")
    e6 = load_script("e06_speed_passes", "analyse")
    # As --quick flies it: the hovers last 2 s, too short to give the hover motor speed.
    values, report = e6.analyse([passes_flown(tmp_path / "quick", "nose", time_scale=0.2)])
    out = printed(capsys, values)
    assert "hover long enough (nose)" in report.failed
    assert "too little steady data" in line_with(out, "] hover long enough (nose)")
    assert not values                                   # nothing half worked out is handed on
    assert_no_empty_numbers(out)
    # A lane too short for all but the slowest passes.
    short = run_py.passes("nose", dict(run_py.DESIGN, lane_m=0.4))
    values, report = e6.analyse([passes_flown(tmp_path / "short", "nose", sequence=short)])
    out = printed(capsys, values)
    assert "every pass has a steady part (nose)" in report.failed
    assert "too little steady data" in line_with(out, "] every pass has a steady part (nose)")
    assert "straight line is enough (forward)" in report.failed     # one speed left: cannot tell
    assert_no_empty_numbers(out)


def test_e6_without_motor_speeds_takes_spin_as_one_and_says_so(tmp_path, capsys):
    e6 = load_script("e06_speed_passes", "analyse")
    values, report = e6.analyse([passes_flown(tmp_path, "nose", NoMotorSpeeds())])
    out = printed(capsys, values)
    assert "Spin is taken as 1" in out
    assert "forward axis fitted" not in report.failed
    assert value(values, "e06.acc_x")[0] == pytest.approx(TRUTH.drag[0], rel=0.03)
    assert value(values, "e06.hover_rpm_sum") == 0      # E7 reads 0 as "spin was taken as 1"
    assert_no_empty_numbers(out)


def test_e6_notices_a_steady_draught_along_the_lane(flown_once, tmp_path, capsys):
    e6 = load_script("e06_speed_passes", "analyse")
    still = still_air_passes(flown_once)
    e6.analyse(still)
    assert "Offset against the E5 hover: not compared" in printed(capsys)    # no E5 saved yet
    # What E5's heading sweep saves for the simulated drone: the accelerometer
    # reads as if tilted 0.16 deg to the front and 0.42 deg to the left.
    hover = {"e05.acc_lean_offset_deg": ([0.16, 0.42], "deg", "")}
    handoff.save(still[0].drone_name, "e05_hover_baseline", hover, still[0].meta,
                 still[0].simulated)
    _, report = e6.analyse(still)
    assert not [name for name in report.failed if name.startswith("offset agrees")]
    printed(capsys)
    # 0.15 m/s of air along the lane. Out and back still agree; the offsets do not.
    windy = [passes_flown(tmp_path, direction, sim.World(sim.SimParams(wind=(0.15, 0.0, 0.0))))
             for direction in ("nose", "side")]
    _, report = e6.analyse(windy)
    out = printed(capsys)
    for word, flow in (("forward", "from its tail to its nose"),      # nose along the wind
                       ("sideways", "from its left to its right")):   # then turned a quarter left
        assert f"out and back agree ({word})" not in report.failed
        assert f"offset agrees with the E5 hover ({word})" in report.failed
        sentence = line_with(out, f"] offset agrees with the E5 hover ({word})")
        assert flow in sentence
        assert float(re.search(r"what ([\d.]+) m/s of air", sentence).group(1)) == pytest.approx(
            0.15, abs=0.02)


def test_e6_checks_the_heading_which_out_and_back_cannot_see(flown_once, tmp_path, monkeypatch):
    e6 = load_script("e06_speed_passes", "analyse")
    _, report = e6.analyse(still_air_passes(flown_once))
    assert not [name for name in report.failed if name.startswith("heading agrees")]
    # The drone's heading drifting 0.1 deg/s: 14 degrees crabwise by the end of the flight.
    drifting = sim.World(sim.SimParams(yaw_drift_dps=0.1))
    _, report = e6.analyse([passes_flown(tmp_path / "drift", "nose", drifting)])
    assert "heading agrees with Vicon (nose)" in report.failed
    assert "out and back agree (forward)" not in report.failed

    # The heading wrong by 15 degrees from the start.
    def reset_15_degrees_off(link):
        link.world.cmd_reset_estimator(link.world.p, link.world.yaw + math.radians(15.0))
    monkeypatch.setattr(sim.OfflineLink, "reset", reset_15_degrees_off)
    _, report = e6.analyse([passes_flown(tmp_path / "offset", "nose")])
    assert "heading agrees with Vicon (nose)" in report.failed
    assert "out and back agree (forward)" not in report.failed
    # ... and neither header claims any longer that out and back would show it.
    for name in ("run", "analyse"):
        header = " ".join(load_script("e06_speed_passes", name).__doc__.split())
        assert "the heading estimate has drifted" not in header
    assert "does NOT notice a wrong heading" in " ".join(e6.__doc__.split())


def test_e6_warns_when_the_flights_do_not_share_one_hat_fit(flown_once, capsys):
    e6 = load_script("e06_speed_passes", "analyse")
    gate = "one hat fit for all flights"
    runs = still_air_passes(flown_once)
    _, report = e6.analyse(runs)
    assert gate not in report.failed and "Hat fit: not recorded" in printed(capsys)
    for run in runs:
        run.meta["hat_fit"] = "fit1"                 # what --hat-fit fit1 writes into run.json
    _, report = e6.analyse(runs)
    assert gate not in report.failed and f"[PASS] {gate}" in printed(capsys)
    runs[1].meta["hat_fit"] = "fit2"                 # the hat was refitted between the flights
    _, report = e6.analyse(runs)
    assert gate in report.failed
    sentence = line_with(printed(capsys), f"] {gate}")
    assert "'fit1'" in sentence and "'fit2'" in sentence


def test_e6_error_bars_are_honest_when_the_fast_passes_are_the_noisy_ones():
    # Made-up passes with exactly linear drag, as E6 flies them: four speeds,
    # out and back, twice, and two hovers. Fast passes are short, so noisier.
    limit = load_script("e06_speed_passes", "analyse").STRAIGHT_LINE_SIGMAS
    rng = np.random.default_rng(6)
    u = np.array([way * speed for speed in (0.25, 0.5, 0.75, 1.0) for way in (1, -1)] * 2
                 + [0.0, 0.0])
    spin = np.ones_like(u)
    fits = [analysis.fit_drag(u, spin, 0.6 * u + 0.03 + rng.normal(0.0, 0.01 + 0.03 * np.abs(u)))
            for _ in range(300)]
    scatter = np.std([fit["k"] for fit in fits])                 # how much k really varies
    quoted = np.sqrt(np.mean([fit["k_se"] ** 2 for fit in fits]))
    assert quoted == pytest.approx(scatter, rel=0.12)            # (the usual formula: 0.78 of it)
    # The curved term is then called real in fewer than 1 straight-line flight in 20.
    assert np.mean([abs(fit["q_t"]) >= limit for fit in fits]) < 0.05


def test_e6_does_not_call_straight_line_flights_curved(tmp_path):
    # Four simulated flights with exactly linear drag which the first version
    # of the check (2 x the usual error bar) all called curved. One false
    # alarm is allowed for, so that a change to the simulator's noise does
    # not break this test by bad luck.
    e6 = load_script("e06_speed_passes", "analyse")
    alarms = []
    for seed, direction in ((3, "nose"), (29, "nose"), (27, "side"), (40, "side")):
        run = passes_flown(tmp_path / f"seed{seed}", direction, sim.World(seed=seed))
        _, report = e6.analyse([run])
        alarms += [f"seed {seed}: {name}" for name in report.failed
                   if name.startswith("straight line is enough")]
    assert len(alarms) <= 1, alarms


def test_e6_says_when_out_and_back_could_not_be_compared(tmp_path, capsys):
    run_py = load_script("e06_speed_passes", "run")
    design = run_py.DESIGN

    def out_only(f):
        """Every pass flown the same way, the drone moved back slowly in between."""
        half = design["lane_m"] / 2.0
        f.takeoff(design["height_m"])
        f.move_to(x=f.home[0] - half, y=f.home[1], yaw_deg=run_py.DIRECTIONS["nose"])
        f.hold(design["hover_s"], "hover_start", direction="nose")
        for speed in design["speeds"]:
            f.line_to(f.home[0] + half, f.home[1], speed=speed, label="nose_out")
            f.hold(design["pause_s"], "pause")
            f.move_to(x=f.home[0] - half, y=f.home[1])
        f.hold(design["hover_s"], "hover_end", direction="nose")
    e6 = load_script("e06_speed_passes", "analyse")
    _, report = e6.analyse([passes_flown(tmp_path, "nose", sequence=out_only)])
    assert "out and back agree (forward)" in report.failed
    assert "could not be checked" in line_with(printed(capsys), "] out and back agree (forward)")


# E7: what an independent review found, one test for each.

def circuit_flown(tmp_path, world=None, design=None, **options):
    """Fly the E7 rectangle in simulated time, facing 30 degrees off the
    take-off heading; returns the recording, not yet analysed."""
    run_py = load_script("e07_validation", "run")
    sequence = run_py.circuit(30.0, design) if design else run_py.circuit(30.0)
    return offline(tmp_path, "e07_validation", lambda s: s.fly(sequence),
                   world or sim.World(seed=7), **options)


def still_air_circuit(flown_once):
    """The E7 rectangle flown in still air by the drone E6 calibrated."""
    return flown_once("e07_circuit", circuit_flown)


def still_air_calibration(flown_once):
    """What E6's analysis hands on from the still-air flights: (the values as
    it would save them, the same as plain numbers for E7's analyse())."""
    values, _ = load_script("e06_speed_passes", "analyse").analyse(still_air_passes(flown_once))
    return values, {key: entry[0] for key, entry in values.items()}


def test_e7_scores_the_moving_legs_and_checks_the_scale(flown_once, tmp_path, capsys):
    e7 = load_script("e07_validation", "analyse")
    _, calibration = still_air_calibration(flown_once)
    # The drone the calibration was made for.
    result, report = e7.analyse(still_air_circuit(flown_once), calibration)
    assert not report.failed, report.failed
    assert by_way(result, "e07.slope_forward")["acc"] == pytest.approx(1.0, abs=0.05)
    assert_no_empty_numbers(printed(capsys, result))
    # A drone with half as much drag again: every airspeed estimate is 50 % too large.
    more_drag = sim.World(sim.SimParams(drag=(0.90, 0.99, 0.30)), seed=7)
    result, report = e7.analyse(circuit_flown(tmp_path, more_drag), calibration)
    for way in ("vicon", "onboard", "acc"):
        assert f"airspeed scale is right ('{way}' way)" in report.failed
    assert by_way(result, "e07.slope_forward")["acc"] == pytest.approx(1.5, abs=0.08)
    assert by_way(result, "e07.slope_left")["acc"] == pytest.approx(1.5, abs=0.08)
    # The headline is the moving legs. The hovers alone look as good as before.
    assert by_way(result, "e07.rmse_1s_ms")["acc"] > 0.15
    assert by_way(result, "e07.hover_rmse_1s_ms")["acc"] < 0.05


def test_e7_claims_nothing_when_no_leg_is_inside_the_calibrated_range(flown_once, tmp_path, capsys):
    e7 = load_script("e07_validation", "analyse")
    _, calibration = still_air_calibration(flown_once)
    calibration.update({"e06.speed_range_x_ms": [0.25, 0.5], "e06.speed_range_y_ms": [0.25, 0.5]})
    printed(capsys)
    design = dict(load_script("e07_validation", "run").DESIGN, speeds=(0.6, 0.85))
    result, report = e7.analyse(circuit_flown(tmp_path, design=design), calibration)
    out = printed(capsys, result)
    gate = "an onboard-only way meets the WMO line"
    assert "every leg inside the calibrated range" in report.failed
    assert gate in report.failed
    assert "no moving leg inside the calibrated range" in line_with(out, f"] {gate}")
    assert "e07.rmse_1s_ms" not in result and "e07.slope_forward" not in result
    assert_no_empty_numbers(out)


def test_e7_warns_when_the_hat_was_refitted_since_e6(flown_once, tmp_path, capsys):
    e7 = load_script("e07_validation", "analyse")
    gate = "same hat fit as the E6 calibration"
    values, calibration = still_air_calibration(flown_once)
    e6_run = still_air_passes(flown_once)[0]
    handoff.save(e6_run.drone_name, "e06_speed_passes", values,
                 dict(e6_run.meta, hat_fit="fit1"), e6_run.simulated)    # E6 flown with fit1
    same = still_air_circuit(flown_once)
    same.meta["hat_fit"] = "fit1"                    # what --hat-fit fit1 writes into run.json
    _, report = e7.analyse(same, calibration)
    assert gate not in report.failed and f"[PASS] {gate}" in printed(capsys)
    refitted = sim.World(sim.SimParams(hat_tilt_deg=(2.0, -1.5)), seed=7)
    _, report = e7.analyse(circuit_flown(tmp_path / "refit", refitted, hat_fit="fit2"), calibration)
    assert gate in report.failed
    sentence = line_with(printed(capsys), f"] {gate}")
    assert "'fit2'" in sentence and "'fit1'" in sentence


def test_e7_takes_the_same_error_on_every_leg_for_moving_air(flown_once, tmp_path):
    e7 = load_script("e07_validation", "analyse")
    _, calibration = still_air_calibration(flown_once)
    windy = sim.World(sim.SimParams(wind=(0.2, 0.0, 0.0)), seed=7)
    result, report = e7.analyse(circuit_flown(tmp_path, windy), calibration)
    assert "no sign of moving air" in report.failed
    # The drone faces 30 degrees left of the wind, so the air reaches it from
    # behind and from its left: it reads 0.2 x cos 30 too little airspeed
    # forward and 0.2 x sin 30 too much to the left.
    assert value(result, "e07.steady_error_ms") == pytest.approx([-0.173, 0.100], abs=0.02)


@pytest.mark.parametrize("experiment", ["e06_speed_passes", "e07_validation"])
def test_the_drafts_say_so_and_refuse_a_real_drone(experiment, monkeypatch):
    for name in ("run", "analyse"):
        assert "DRAFT" in load_script(experiment, name).__doc__.splitlines()[0]
    script = load_script(experiment, "run")
    assert script.DRAFT is True
    assert "DRAFT" in run_main(monkeypatch, script)


def test_real_hardware_is_out_of_reach_of_the_tests():
    # conftest.py sets the switch; with it set, neither real connection is attempted.
    assert config.hardware_forbidden()
    with pytest.raises(drone.DroneError, match="WINDMAP_NO_HARDWARE"):
        with drone.connect():
            pass
    with pytest.raises(vicon.ViconError, match="WINDMAP_NO_HARDWARE"):
        vicon.ViconReader().start()



# --- every script -----------------------------------------------------------------------

@pytest.mark.parametrize("experiment", FOLDERS)
@pytest.mark.parametrize("name", ["run", "analyse"])
def test_every_script_opens_with_the_five_part_header(experiment, name):
    doc = load_script(experiment, name).__doc__
    for part in ("WHAT IT IS FOR", "HOW IT RUNS", "WHAT IT RECORDS", "WHAT TO EXPECT",
                 "WARNING SIGNS"):
        assert part in doc, f"{experiment}/{name}.py has no '{part}' part"


def flight_plans():
    e4, e5 = load_script("e04_first_flights", "run"), load_script("e05_hover_baseline", "run")
    e6, e7 = load_script("e06_speed_passes", "run"), load_script("e07_validation", "run")
    plans = [(f"e04 {name}", step, Limits()) for name, step in e4.STEPS.items()]
    plans += [(f"e05 {name}", seq, limits) for name, (seq, limits) in e5.SWEEPS.items()]
    plans += [(f"e06 {d}", e6.passes(d), Limits()) for d in e6.DIRECTIONS]
    plans += [("e07 30", e7.circuit(30.0), Limits()), ("e07 120", e7.circuit(120.0), Limits())]
    return plans


@pytest.mark.parametrize("name, sequence, limits", flight_plans(), ids=lambda p: p if isinstance(p, str) else "")
def test_every_flight_plan_fits_the_box_and_one_battery(name, sequence, limits):
    plan = flight.preview(sequence, arena.SIM_ARENA.box, limits)
    assert plan.flight_s <= limits.max_flight_s - 20.0
    for kind, _, _, (x, y, z, _) in plan.steps:
        if kind not in ("land", "ground"):
            assert arena.SIM_ARENA.box.contains((x, y, z), margin=limits.plan_margin_m - 1e-6)


def test_no_flight_plan_is_allowed_until_the_flight_box_is_set():
    assert arena.ARENA.box is None, "update this test once the real box is typed in"
    hop = load_script("e04_first_flights", "run").STEPS["hop"]
    with pytest.raises(flight.PlanError, match="No flight box"):
        flight.preview(hop, arena.ARENA.box, Limits())
    ground = load_script("e04_first_flights", "run").STEPS["ground_kill"]
    with pytest.raises(flight.PlanError, match="No flight box"):
        flight.preview(ground, arena.ARENA.box, Limits())


def test_the_e4_ladder_allows_no_step_before_the_ones_below_it(monkeypatch):
    e4 = load_script("e04_first_flights", "run")
    assert e4.LADDER[:4] == ["ground_kill", "ground_deadman", "hop", "hover"]
    assert e4.LADDER.index("drill_key") < e4.LADDER.index("jog") < e4.LADDER.index("square")
    # the Vicon drill is done low first, then at the height the experiments fly at
    assert e4.LADDER[-2:] == ["drill_vicon", "drill_vicon_high"]
    assert e4.missing_steps("ground_kill", []) == []
    assert e4.missing_steps("hover", ["ground_kill", "hop"]) == ["ground_deadman"]
    assert e4.missing_steps("jog", e4.LADDER[:5]) == []
    assert "drill_deadman" not in e4.LADDER                  # optional: it drops the drone
    assert e4.missing_steps("drill_deadman", e4.LADDER[:-1]) == [e4.LADDER[-1]]
    # On hardware, with nothing passed, a step stops before connecting to anything.
    assert "have not been passed" in run_main(monkeypatch, e4, "--step", "hover")
