"""The E1, E2 and E3 analyses, on simulated runs that went WRONG.

tests/test_experiments.py shows that each analysis gets the right numbers
out of a clean run. These tests are the other half: a run that was stopped
early, that Vicon did not see, that started too late, or whose hat sits
crooked must come out as a CHECK that names the real cause. It must never
pass, and never print "nan" or a box with a negative side.

Each test is one way a real session can go wrong. All devices are simulated
and time is simulated too, so the whole file takes under a minute. Like every
simulator test, this checks the scripts and the maths, not the real drone.
"""
import math
import re
import sys

import pytest

from conftest import load_script
from windmap_hw import analysis, session, sim, vicon
from windmap_hw.safety import Limits

E1, E2, E3 = "e01_bench", "e02_vicon_agreement", "e03_tracking_volume"
# The simulated E3 arena (the same as run.py's dry_run_world): Vicon sees this much.
E3_VOLUME = ((-1.65, 1.65), (-1.15, 1.15), (0.0, 2.05))
# The box a clean E3 run recommends in that arena (see test_experiments.py).
E3_BOX_X, E3_BOX_Y = [-1.25, 1.25], [-1.0, 1.0]
# A quicker walk for the E3 tests in which the walking speed is not the point.
E3_SHORT_WALK_S = 30.0
# A shorter E1 (seconds untouched, seconds per heading) for tests that do not
# look at the warm-up checks. (On a drone just switched on, 100 s is too short
# for "tilt has stopped creeping" to pass.)
E1_SHORT = (100.0, 20.0)


# --- helpers ------------------------------------------------------------------------

def offline(tmp_path, experiment, steps, world=None, **session_options):
    """Run `steps(session)` in simulated time; return the loaded recording."""
    folder = tmp_path / "data" / "_dry_run" / "2026-12-16" / f"120000_{experiment}"
    with sim.OfflineSession(experiment, folder, world or sim.World(), **session_options) as s:
        steps(s)
    return analysis.load(folder, quiet=True, align=experiment != E2)


def analysed(capsys, experiment, run):
    """Analyse a recording with the experiment's own analyse.py. Returns
    (values, names of the checks that did not pass, everything it printed)."""
    capsys.readouterr()                # drop what the simulated run itself printed
    values, report = load_script(experiment, "analyse").analyse(run)
    return values, report.failed, capsys.readouterr().out


def value(values, key):
    return values[key][0]


def stopped_after(count, procedure):
    """The experiment's steps, but stopped (as by Ctrl-C) when it reaches for
    its recording number `count` + 1."""
    class Stopped(Exception):
        pass

    def steps(s):
        real, made = s.record, []

        def record(*args, **kwargs):
            if len(made) >= count:
                raise Stopped
            made.append(1)
            return real(*args, **kwargs)
        s.record = record
        try:
            procedure(s)
        except Stopped:
            s.meta["outcome"] = "ended early: KeyboardInterrupt"
    return steps


def has_nan(text):
    """Does the printed text contain the word "nan" (a number that is not one)?"""
    return re.search(r"\bnan\b", text, flags=re.IGNORECASE) is not None


def has_negative_zero(text):
    """Does the printed text contain a "-0", "-0.0", "-0.000"... ?"""
    return re.search(r"(?<![\w.])-0(\.0+)?(?![\w.])", text) is not None


def quat_mul(a, b):
    """The product of two quaternions (w, x, y, z): turn by b, then by a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


class HatWorld(sim.World):
    """A simulated arena whose Vicon object is set up wrongly on the drone."""
    hat_yaw_deg = 0.0      # the hat turned by this about the drone's vertical axis
    mirror_y = False       # Vicon's y axis pointing the other way (a left-handed room)

    def _true_pose(self):
        hat_roll, hat_pitch = (math.radians(a) for a in self.params.hat_tilt_deg)
        q = sim.euler_to_quat_wxyz(self.roll + hat_roll, self.pitch + hat_pitch, self.yaw)
        if self.hat_yaw_deg:
            half = math.radians(self.hat_yaw_deg) / 2
            q = quat_mul(q, (math.cos(half), 0.0, 0.0, math.sin(half)))
        p = list(self.p)
        if self.mirror_y:
            p[1] = -p[1]
            q = (q[0], -q[1], q[2], -q[3])
        return (*p, *q)


def heading_from_vicon(link):
    """What the real bridge does when it starts: the drone takes its heading
    FROM Vicon. (The simulator's own reset uses the true heading, which is
    the same thing unless the Vicon object is set up wrongly, as in HatWorld.)"""
    pose, _ = link.world.vicon_pose()
    yaw_deg = vicon.quat_to_rpy_deg(pose[4], pose[5], pose[6], pose[3])[2]
    link.world.cmd_reset_estimator(link.world.p, math.radians(yaw_deg))


class HiddenWhenTurned(sim.World):
    """Vicon cannot see the drone on the floor when it faces backwards (its
    markers are hidden from the cameras at that heading)."""
    def vicon_pose(self):
        pose, visible = super().vicon_pose()
        if abs(abs(math.degrees(self.yaw)) % 360.0 - 180.0) < 20.0 and self.p[2] < 0.2:
            visible = False
        return pose, visible


class PatchyWorld(sim.World):
    """The E3 arena with a blind patch (`hole`: x, y and z ranges) and/or
    single frames lost at random (`flicker`: the share of frames lost)."""
    hole = None
    flicker = 0.0

    def vicon_pose(self):
        pose, visible = super().vicon_pose()
        if visible and self.hole is not None:
            visible = not all(low <= v <= high for v, (low, high) in zip(pose[:3], self.hole))
        if visible and self.flicker and self.rng.random() < self.flicker:
            visible = False
        return pose, visible


def patchy(hole=None, flicker=0.0):
    world = PatchyWorld(sim.SimParams(vicon_volume=E3_VOLUME), seed=1)
    world.hole, world.flicker = hole, flicker
    return world


def e1_run(tmp_path, timings=(), **drone):
    """An E1 recording. `timings`: (seconds untouched, seconds per heading) if
    not the script's own. `drone`: what differs from the usual simulated
    drone (sim.SimParams). It was switched on 8 s before the recording, as the
    script asks, unless boot_age_s says otherwise."""
    run_script = load_script(E1, "run")
    drone.setdefault("boot_age_s", 8.0)
    return offline(tmp_path, E1, lambda s: run_script.procedure(s, *timings),
                   sim.World(sim.SimParams(**drone)), vicon=False)


def e2_run(tmp_path, world=None, steps=None, **session_options):
    return offline(tmp_path, E2, steps or load_script(E2, "run").procedure, world,
                   **session_options)


def e3_run(tmp_path, world=None, walk_s=None, steps=None):
    run_script = load_script(E3, "run")
    if steps is None:
        steps = run_script.procedure if walk_s is None else (
            lambda s: run_script.procedure(s, walk_s))
    return offline(tmp_path, E3, steps, world or run_script.dry_run_world(), bridge=False)


# --- E1: the bench test -----------------------------------------------------------

def test_e1_started_long_after_power_on_does_not_save_a_warm_up_time(tmp_path, capsys):
    """The drone had been on for ten minutes: the tilt was settled before the
    recording began, so the warm-up was never seen. "Settled at once" must not
    be saved as if the drone needed no warm-up."""
    values, failed, out = analysed(capsys, E1, e1_run(tmp_path, E1_SHORT, boot_age_s=600.0))
    assert "warm-up could be measured" in failed
    assert "started too late to measure the warm-up; repeat from a cold start" in out
    assert "e01.warmup_s" not in values
    # the rest of the run is still good, and still measured
    assert value(values, "e01.rest_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.02)


def test_e1_tilt_still_creeping_at_the_end_does_not_save_a_warm_up_time(tmp_path, capsys):
    """A drone that settles slowly: its tilt error dies away over 80 s
    instead of 25, so it is within 0.1 deg only after 80 * ln(12) = 199 s. The
    untouched stretch is 180 s. The settle time read off that recording is
    too small, so it is a CHECK and is not saved."""
    values, failed, out = analysed(capsys, E1, e1_run(tmp_path, warmup_s=80.0))
    assert "tilt has stopped creeping" in failed
    assert "e01.warmup_s" not in values


def test_e1_flags_a_surface_that_is_not_level(tmp_path, capsys):
    """A desk sloping by more than 2 degrees. The four-heading fit takes the
    slope out, so the offsets are still right, but "flat, steady surface" was
    not met and the run must say so."""
    run = e1_run(tmp_path, desk_slope_deg=(2.0, -1.0))
    values, failed, out = analysed(capsys, E1, run)
    assert failed == ["surface is level"], failed
    assert value(values, "e01.rest_lean_offset_deg") == pytest.approx([0.16, 0.42], abs=0.02)


def test_e1_never_prints_or_saves_a_negative_zero(tmp_path, capsys):
    """The drone turned back to its first heading reads a heading a hair
    under zero. That must print as 0.0, not "-0.0"."""
    values, failed, out = analysed(capsys, E1, e1_run(tmp_path, E1_SHORT))
    assert "heading_0_again" in out
    assert not has_negative_zero(out), [line for line in out.splitlines()
                                        if has_negative_zero(line)]
    for key, entry in values.items():
        numbers = entry[0] if isinstance(entry[0], list) else [entry[0]]
        for number in numbers:
            if isinstance(number, float):
                assert not (number == 0.0 and math.copysign(1.0, number) < 0), key


def test_e1_help_explains_its_two_timing_options(monkeypatch, capsys):
    """--warmup-s and --heading-s change what the analysis can conclude, so
    --help must say what they are."""
    def tripwire(*_args, **_kwargs):
        raise AssertionError("--help went on to open a session")
    monkeypatch.setattr(session, "open_session", tripwire)
    monkeypatch.setattr(sys, "argv", ["run.py", "--help"])
    with pytest.raises(SystemExit) as stop:
        load_script(E1, "run").main()
    assert stop.value.code in (0, None)
    options = capsys.readouterr().out.split("options:")[-1]
    for option in ("--warmup-s", "--heading-s"):
        # this option's entry: from its name to the next option (or the end)
        entry = re.split(r"\n\s+-", options.split(option, 1)[1])[0]
        assert "seconds" in entry, f"{option} has no help text"


# --- E2: Vicon agreement ----------------------------------------------------------

def test_e2_a_still_stretch_vicon_did_not_see_is_a_check(tmp_path, capsys):
    """Vicon loses the drone at one of the four headings. There is then no
    Vicon data to compare with at that heading: that must be said, as a
    CHECK, not skipped over in silence."""
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, HiddenWhenTurned()))
    assert failed == ["still_180 seen by Vicon"], failed
    assert "no Vicon data" in out
    assert not has_nan(out)
    # the other three headings are enough to get the hat's tilt
    assert value(values, "e02.hat_lean_offset_deg") == pytest.approx([-0.66, -1.22], abs=0.03)


def test_e2_a_run_too_short_to_judge_does_not_pass(tmp_path, capsys):
    """--quick makes every stretch a fifth as long. The still stretches are
    then shorter than the part skipped at their start, and the drone is hardly
    tilted or twisted. None of that may pass, or print as "nan"."""
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, time_scale=0.2))
    for check in ("position agrees", "heading agrees", "hat tilt is fixed to the drone",
                  "resting tilt inside the pre-flight limit", "positions reach the drone",
                  "tilt left/right matches"):
        assert check in failed, f"'{check}' passed on a run too short to judge it"
    assert "too little motion to tell" in out
    assert not has_nan(out)
    assert math.isnan(value(values, "e02.vicon_late_s"))
    assert all(math.isnan(v) for v in value(values, "e02.hat_lean_offset_deg"))


def test_e2_a_run_stopped_early_names_every_stretch_it_lacks(tmp_path, capsys):
    """Stopped after the four still stretches: nothing was carried, tilted or
    twisted. Each missing stretch is its own CHECK."""
    steps = stopped_after(4, load_script(E2, "run").procedure)
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, steps=steps))
    for label in ("walk", "tilt", "twist", "still_end"):
        assert f"'{label}' recorded" in failed
    assert "'still_0' recorded" not in failed
    assert math.isnan(value(values, "e02.vicon_late_s"))


def test_e2_a_mirrored_vicon_axis_is_named_and_gives_no_time_lag(tmp_path, capsys, monkeypatch):
    """Vicon's y axis points the other way. Vicon then sees the drone turn
    the opposite way to the gyro. That is a CHECK that says so, and the "time
    lag" of that upside-down match must not be handed to later analyses."""
    monkeypatch.setattr(sim.OfflineLink, "reset", heading_from_vicon)
    world = HatWorld()
    world.mirror_y = True
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, world))
    for check in ("timing", "turn rate about z matches", "tilt left/right matches",
                  "heading agrees"):
        assert check in failed
    assert "OPPOSITE" in out and "mirrored" in out
    assert math.isnan(value(values, "e02.vicon_late_s"))


def test_e2_a_time_lag_outside_the_search_is_not_found_rather_than_invented(tmp_path, capsys):
    """Vicon 0.3 s late: more than the +-0.25 s the search covers. No lag may
    be reported from the nearest thing the search could find."""
    world = sim.World(sim.SimParams(vicon_extra_delay_s=0.300))
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, world))
    assert "timing" in failed
    assert math.isnan(value(values, "e02.vicon_late_s"))
    # the turn rates were still compared, and the line says how
    assert "with no time shift" in out


def test_e2_a_lag_the_search_ran_out_of_room_for_is_said_in_words(tmp_path, capsys, monkeypatch):
    """analysis.time_shift answers "no shift" (NaN) when its best match sits
    at the edge of the search. E2 must say "not found", not print "nan ms"."""
    run = e2_run(tmp_path)
    monkeypatch.setattr(analysis, "time_shift", lambda *args, **kwargs: (float("nan"), 0.97))
    values, failed, out = analysed(capsys, E2, run)
    assert "timing" in failed
    assert "not found: outside +-250 ms, or the motion repeats" in out
    assert not has_nan(out)
    assert math.isnan(value(values, "e02.vicon_late_s"))


@pytest.mark.parametrize("twist_deg", [10.0, -10.0])
def test_e2_a_hat_turned_on_the_drone_is_measured_and_flagged(tmp_path, capsys, monkeypatch,
                                                              twist_deg):
    """The hat is fitted turned by 10 degrees about the vertical. Heading
    cannot show it (the drone copies its heading from Vicon), and each tilt
    match is still cos(10 deg) = 0.98. Only the cross-talk between the two
    tilt directions shows it."""
    monkeypatch.setattr(sim.OfflineLink, "reset", heading_from_vicon)
    world = HatWorld()
    world.hat_yaw_deg = twist_deg
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, world))
    assert failed == ["hat is not twisted on the drone"], failed
    measured = [float(text) for text in re.findall(r"([+-]\d+\.\d) deg \(from the", out)]
    assert measured == pytest.approx([twist_deg, twist_deg], abs=1.0)


def test_e2_a_hat_too_crooked_for_the_take_off_check_is_flagged(tmp_path, capsys):
    """The hat tilted by 5 and 4 degrees on the drone. Vicon then sees the
    resting drone 6 degrees off level, and the pre-flight check (limit 3)
    would refuse every flight. E2 is where that should be found."""
    world = sim.World(sim.SimParams(hat_tilt_deg=(5.0, -4.0)))
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, world))
    assert failed == ["resting tilt inside the pre-flight limit"], failed
    assert f"limit {Limits().start_tilt_deg:g}" in out


def test_e2_splits_the_tilt_difference_into_hat_and_vicon_vertical(tmp_path, capsys):
    """(Vicon lean - accelerometer lean) at four headings is split into the
    part that turns with the drone (the hat) and the part fixed in the room
    (Vicon's vertical against gravity). The simulator's Vicon is exactly
    level, so the room part must come out as zero and the hat part as the
    simulator's hat tilt. (The simulator has no setting for a tilted Vicon
    vertical, so a non-zero room part is not tested here.)"""
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path))
    assert not failed, failed
    assert value(values, "e02.hat_lean_offset_deg") == pytest.approx([-0.66, -1.22], abs=0.03)
    assert value(values, "e02.vicon_vertical_deg") == pytest.approx([0.0, 0.0], abs=0.02)
    assert values["e02.vicon_vertical_deg"][1] == "deg"
    assert values["e02.vicon_vertical_deg"][2].startswith("E5")
    assert "hat tilt is fixed to the drone" in out


def test_e2_vicon_lost_during_the_walk_is_named_as_the_cause(tmp_path, capsys):
    """The walk leaves the region Vicon covers. The finding is "Vicon lost
    the drone", not a position disagreement."""
    world = sim.World(sim.SimParams(vicon_volume=((-0.3, 0.3), (-2.0, 2.0), (0.0, 3.0))))
    values, failed, out = analysed(capsys, E2, e2_run(tmp_path, world))
    assert "walk seen by Vicon" in failed
    assert re.search(r"\[CHECK\] walk seen by Vicon: no Vicon data for \d+ % of this stretch", out)


# --- E3: the tracking volume ------------------------------------------------------

@pytest.mark.parametrize("flicker, walk_s", [(0.002, None), (0.02, E3_SHORT_WALK_S)])
def test_e3_single_lost_frames_do_not_shrink_the_box(tmp_path, capsys, flicker, walk_s):
    """Vicon drops single frames at random (0.2 % or 2 % of them) all over a
    volume it otherwise tracks well. A lost frame is 5 ms; flights only end
    after 300 ms. The box must stay the one a clean run gives. (The old rule
    judged each square by its share of lost frames, and one frame is already
    1 % of a square: at 0.2 % it gave a box 3.00 by -0.25 m.)"""
    run = e3_run(tmp_path, patchy(flicker=flicker), walk_s)
    values, failed, out = analysed(capsys, E3, run)
    assert value(values, "e03.box_x") == E3_BOX_X and value(values, "e03.box_y") == E3_BOX_Y
    assert value(values, "e03.lane_m") == pytest.approx(1.9)
    assert "no long gaps inside the box" not in failed
    assert value(values, "e03.longest_gap_s") < 0.05


def test_e3_a_real_blind_patch_still_shrinks_the_box(tmp_path, capsys):
    """The other side of the rule above: a patch half a metre across where
    Vicon loses the drone for a second at a time must stay out of the box."""
    hole = ((0.4, 0.9), (-0.3, 0.3), (0.0, 3.0))
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, patchy(hole=hole),
                                                      E3_SHORT_WALK_S))
    box_x, box_y = value(values, "e03.box_x"), value(values, "e03.box_y")
    overlaps = (box_x[0] < hole[0][1] and box_x[1] > hole[0][0]
                and box_y[0] < hole[1][1] and box_y[1] > hole[1][0])
    assert not overlaps, (box_x, box_y)
    assert value(values, "e03.longest_gap_s") == 0.0


def test_e3_stopped_after_the_floor_walk_gives_no_box(tmp_path, capsys):
    """Stopped after the knee-height walk. The "box" would be 25 cm high and
    checked at one height only: it must not pass, be printed for typing into
    arena.py, or be saved."""
    steps = stopped_after(2, load_script(E3, "run").procedure)     # take-off spot + first walk
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, steps=steps))
    for check in ("'walk_middle' recorded", "'walk_high' recorded",
                  "box is high enough for the 1 m hover",
                  "box is high enough for the 1.5 m E5 height sweep"):
        assert check in failed
    assert "No flight box is recommended" in out and "box=Box(" not in out
    assert not any(key.startswith("e03.box") for key in values)
    assert "e03.lane_m" not in values and "e03.takeoff_spot" not in values


def test_e3_a_low_ceiling_is_named_as_the_cause(tmp_path, capsys):
    """Vicon only tracks up to 1.2 m, so the highest walk (1.9 m) is never
    seen. That used to end the analysis with "no box can be recommended" and a
    "nan m" height. It must name the walk and the low ceiling instead."""
    world = sim.World(sim.SimParams(vicon_volume=(E3_VOLUME[0], E3_VOLUME[1], (0.0, 1.2))))
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, world, E3_SHORT_WALK_S))
    assert "walk_high tracked" in failed
    assert "box is high enough for the 1 m hover" in failed
    assert "low ceiling" in out
    assert not has_nan(out)
    assert "box=Box(" not in out and not any(key.startswith("e03.box") for key in values)


def test_e3_names_the_flight_height_the_box_is_too_low_for(tmp_path, capsys, monkeypatch):
    """The highest walk was at 1.6 m, not 1.9. The box (up to 1.55 m) is high
    enough for the 1.0 m hover, which needs 1.3 m, but not for E5's height
    sweep at 1.5 m, which needs 1.8 m. Only that one is a CHECK, and the box
    is still given."""
    run_script = load_script(E3, "run")
    monkeypatch.setattr(run_script, "HEIGHTS", [("low", 0.3, "knee height"),
                                                ("middle", 1.0, "chest height"),
                                                ("high", 1.6, "not quite high enough")])
    run = offline(tmp_path, E3, lambda s: run_script.procedure(s, E3_SHORT_WALK_S),
                  run_script.dry_run_world(), bridge=False)
    values, failed, out = analysed(capsys, E3, run)
    assert failed == ["box is high enough for the 1.5 m E5 height sweep"], failed
    assert value(values, "e03.box_z") == pytest.approx([0.0, 1.55], abs=0.02)
    assert value(values, "e03.box_x") == E3_BOX_X


def test_e3_a_volume_too_small_to_fly_in_gives_no_box_and_no_negative_lane(tmp_path, capsys):
    """Vicon covers about a metre of floor. What is left after the margins is
    0.5 by 0.25 m, in which no flight can be planned. That used to print
    "Longest straight lane: -0.10 m" and save it."""
    world = sim.World(sim.SimParams(vicon_volume=((-0.6, 0.6), (-0.5, 0.5), (0.0, 2.05))))
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, world, E3_SHORT_WALK_S))
    assert "box is big enough" in failed
    assert "No flight box is recommended" in out and "box=Box(" not in out
    assert not re.search(r"lane: *-", out)
    assert "e03.lane_m" not in values and "e03.box_x" not in values


def test_e3_a_take_off_spot_vicon_cannot_see_is_said_in_words(tmp_path, capsys):
    """Vicon cannot see the drone on the floor where it was put down (but
    sees it there from knee height up, so the walks are fine). That used to
    print the spot as "(nan, nan), nan m from the nearest side". Now: a CHECK
    in words, the box as usual, and no take-off spot, because nothing in the
    run says where on the floor Vicon can see."""
    hole = ((-0.3, 0.3), (-0.3, 0.3), (0.0, 0.2))
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, patchy(hole=hole),
                                                      E3_SHORT_WALK_S))
    assert failed == ["take-off spot seen by Vicon"], failed
    assert re.search(r"\[CHECK\] take-off spot seen by Vicon: not found", out)
    assert not has_nan(out)
    assert value(values, "e03.box_x") == E3_BOX_X
    assert "takeoff_spot=" not in out and "e03.takeoff_spot" not in values


def test_e3_never_gives_a_box_with_a_side_that_is_not_positive(tmp_path, capsys):
    """Vicon covers a strip of floor only 0.6 m wide. Two squares of it are
    tracked well, and taking the edge margin off each side leaves a width of
    nothing. That used to be printed, as "box=Box(x=(0.0, 0.0), ...)". It is
    no box at all, and must be said to be none."""
    world = sim.World(sim.SimParams(vicon_volume=((-0.3, 0.3), E3_VOLUME[1], E3_VOLUME[2])))
    values, failed, out = analysed(capsys, E3, e3_run(tmp_path, world, E3_SHORT_WALK_S))
    assert "a usable box was found" in failed
    assert "No flight box is recommended" in out and "box=Box(" not in out
    assert not any(key.startswith(("e03.box", "e03.lane", "e03.takeoff")) for key in values)


def test_e3_analysis_expects_exactly_the_walks_the_run_script_records():
    """analyse.py reports a walk it expected and did not find. Its list must
    stay in step with run.py's."""
    walks = [f"walk_{name}" for name, _height, _words in load_script(E3, "run").HEIGHTS]
    assert load_script(E3, "analyse").WALKS == walks
