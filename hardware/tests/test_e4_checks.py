"""E4's own analysis, on simulated flights flown in real time.

The ladder decides whether any other experiment may fly, so its checks must
not pass a broken step, and must not fail a good one either.
"""
import time

from conftest import load_script
from windmap_hw import analysis, session, sim


def fly_step(step, keys=None, world=None):
    """Fly one step of the ladder in the simulator and return its analysis:
    (values, the names of the checks that did not pass, the loaded run)."""
    run_script = load_script("e04_first_flights", "run")
    options = ["--dry-run"] + ([f"--keys={keys}"] if keys else [])
    args = session.parser("test", flying=True).parse_args(options)
    with session.open_session(args, "e04_first_flights", world=world or sim.World()) as s:
        s.preflight_watch_s = 0.4
        s.meta["step"] = step
        s.fly(run_script.STEPS[step])
        time.sleep(0.3)
    run = analysis.load(s.run, quiet=True)
    values, report = load_script("e04_first_flights", "analyse").analyse(run)
    return values, Failed(report.failed, s.outcome, analysis.safety_events(run)), run


class Failed(list):
    """The names of the checks that did not pass. Shown together with how the
    run ended, so that a test which fails only now and then says why."""

    def __init__(self, names, outcome, safety):
        super().__init__(names)
        self.why = f"run {outcome!r}; safety actions {[(e[1], e[2]) for e in safety]}"

    def __repr__(self):
        return f"{list(self)} ({self.why})"


def test_a_jog_that_ends_away_from_the_take_off_point_still_passes(capsys):
    """After a jog the drone lands where the jog left it, not where it took
    off. The landing check must measure from where the descent began."""
    values, failed, run = fly_step("jog", keys="up,up,left,left,land")
    assert not failed, failed
    out = capsys.readouterr().out
    assert "[PASS] lands where it came down from" in out
    assert "cm from the take-off point" in out
    # it really did land somewhere else: about 28 cm from the take-off point
    end = run.vicon[["x", "y"]].iloc[-1].to_numpy()
    start = run.vicon[["x", "y"]].iloc[0].to_numpy()
    assert 0.2 < float(((end - start) ** 2).sum() ** 0.5) < 0.4


def test_ground_kill_checks_that_the_stop_command_itself_arrived(capsys):
    values, failed, _ = fly_step("ground_kill", keys="kill")
    assert not failed, failed
    out = capsys.readouterr().out
    assert "[PASS] motors stopped" in out and "[PASS] the emergency stop itself arrived" in out


def test_a_ground_kill_with_no_key_pressed_does_not_pass():
    """Nobody presses k: the step times out. That must read as a failed step,
    not as a pass by default."""
    values, failed, _ = fly_step("ground_kill")
    assert failed


# --- the drills ------------------------------------------------------------------

def test_the_key_drill_passes_when_a_key_lands_the_drone(capsys):
    values, failed, _ = fly_step("drill_key", keys="x")
    assert not failed, failed
    out = capsys.readouterr().out
    assert "[PASS] the safety monitor acted" in out and "[PASS] it came down" in out
    assert "[PASS] motors stopped" in out


def test_a_key_drill_in_which_no_key_is_pressed_does_not_pass():
    values, failed, _ = fly_step("drill_key")
    assert failed


def test_the_vicon_drills_pass_and_say_how_far_the_drones_own_position_drifted(capsys):
    """Low first, then from the height the experiments fly at. Both must end
    with the drone down, and both report what the drone's own position did
    while it had no Vicon: that figure is what the drills are for."""
    for step in ("drill_vicon", "drill_vicon_high"):
        values, failed, run = fly_step(step)
        out = capsys.readouterr().out
        assert not failed, (step, failed)
        assert "[PASS] it came down" in out and "[PASS] it acted quickly" in out
        assert "without Vicon the drone's own position was" in out
        sideways, height = values["e04.blind_error_m"][0]
        assert 0.0 <= sideways < 2.0 and abs(height) < 2.0
        assert 1.0 < values["e04.blind_s"][0] < 8.0


def test_a_vicon_drill_that_ends_with_the_drone_in_the_air_does_not_pass(capsys):
    """The drone's own height is made to read low quickly, so from 1 m the
    landing's time is up with the drone still well above the floor. That is
    the finding the higher drill exists for: it must fail, and say how high."""
    drifting = sim.World(sim.SimParams(dead_reckoning_drift=(0.25, -0.15, -0.10)))
    values, failed, _ = fly_step("drill_vicon_high", world=drifting)
    out = capsys.readouterr().out
    assert failed == ["it came down"], failed
    assert "cm above the floor when the motors were cut" in out
    assert "its own height read" in out and "too low" in out
    assert values["e04.blind_error_m"][0][1] < -0.3


def test_a_vicon_drill_in_which_nothing_lands_the_drone_does_not_pass(monkeypatch):
    """Positions are 'withheld' in name only: the drone keeps getting them, so
    the monitor has no reason to act. The drill must not pass by default."""
    from windmap_hw import flight
    monkeypatch.setattr(flight.LiveLink, "withhold_positions",
                        lambda self: self.events.add("positions_withheld"))
    values, failed, _ = fly_step("drill_vicon")
    assert "the safety monitor acted" in failed


def test_the_dead_man_drill_in_the_air_passes(capsys):
    values, failed, _ = fly_step("drill_deadman")
    assert not failed, failed
    assert "dead-man" in capsys.readouterr().out.lower()
