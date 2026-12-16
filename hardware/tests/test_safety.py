"""The safety table (decide) row by row, and how the monitor acts on it.
No drone: every input is made by hand."""
import threading
import time

import pytest

from windmap_hw.arena import Box
from windmap_hw.safety import KILL, LAND, Limits, SafetyMonitor, Snapshot, angle_between, decide

LIMITS = Limits()
BOX = Box(x=(-2.0, 2.0), y=(-1.5, 1.5), z=(-1.0, 1.5))


def healthy(**changes):
    """A snapshot of a drone hovering happily, with some values changed."""
    values = dict(position=(0.0, 0.0, 1.0), estimate=(0.01, 0.0, 1.0), speed_ms=0.05,
                  tilt_deg=2.0, yaw_error_deg=1.0, position_age_s=0.01,
                  telemetry_age_s=0.01, battery_v=3.8, battery_low_s=0.0, flight_s=30.0,
                  flags=("armed", "can fly", "flying"))
    values.update(changes)
    return Snapshot(**values)


def test_a_healthy_hover_needs_no_action():
    assert decide(healthy(), LIMITS, BOX) is None


@pytest.mark.parametrize("changes, action, word", [
    (dict(position_age_s=0.31), LAND, "no Vicon position"),
    (dict(position_age_s=None), LAND, "no Vicon position"),
    (dict(estimate=(0.35, 0.0, 1.0)), LAND, "position estimate"),
    (dict(yaw_error_deg=-21.0), LAND, "heading"),
    (dict(position=(2.05, 0.0, 1.0), estimate=(2.05, 0.0, 1.0)), LAND, "outside the flight box"),
    (dict(position=(0.0, 0.0, 1.6), estimate=(0.0, 0.0, 1.6)), LAND, "outside the flight box"),
    (dict(battery_v=3.45, battery_low_s=2.1), LAND, "battery"),
    (dict(flight_s=241.0), LAND, "flight time"),
    (dict(telemetry_age_s=0.6), LAND, "nothing heard"),
    (dict(position=(2.6, 0.0, 1.0)), KILL, "outside the flight box"),
    (dict(tilt_deg=50.0), KILL, "tilted"),
    (dict(speed_ms=4.5), KILL, "moving"),
    (dict(flags=("armed", "tumbled")), KILL, "tumbled"),
    (dict(flags=("crashed",)), KILL, "crashed"),
    (dict(flags=("locked",)), KILL, "locked"),
    # Vicon is not looking at the drone, or has stopped looking
    (dict(expected_rise_m=0.35, rise_m=0.02), KILL, "no lift-off seen"),
    (dict(follow_error_m=0.55, follow_bad_s=0.6), LAND, "from where it was told to be"),
    (dict(vicon_frozen_s=0.4), LAND, "stream is stuck"),
    # the drone or the script talking nonsense, or not at all
    (dict(nonsense="stateEstimate.roll = nan"), LAND, "stateEstimate.roll = nan"),
    (dict(script_silent_s=6.0), LAND, "script has been stuck"),
])
def test_each_row_of_the_safety_table(changes, action, word):
    finding = decide(healthy(**changes), LIMITS, BOX)
    assert finding is not None and finding.action == action
    assert word in finding.reason


def test_values_just_inside_the_limits_are_fine():
    snap = healthy(position_age_s=0.29, estimate=(0.29, 0.0, 1.0), yaw_error_deg=19.0,
                   position=(1.99, 0.0, 1.0), battery_v=3.45, battery_low_s=1.9,
                   tilt_deg=44.0, speed_ms=3.9, flight_s=239.0, telemetry_age_s=0.4)
    snap.estimate = (1.99 - 0.29, 0.0, 1.0)
    assert decide(snap, LIMITS, BOX) is None


def test_a_take_off_that_vicon_sees_is_fine_and_a_fast_pass_may_lag():
    assert decide(healthy(expected_rise_m=0.35, rise_m=0.12), LIMITS, BOX) is None
    assert decide(healthy(expected_rise_m=0.2, rise_m=0.0), LIMITS, BOX) is None    # too early
    # told to fly at 1 m/s: running 0.8 m behind is allowed; hovering, it is not
    assert decide(healthy(follow_error_m=0.8, follow_bad_s=2.0, commanded_speed_ms=1.0,
                          estimate=None), LIMITS, BOX) is None
    assert decide(healthy(follow_error_m=0.8, follow_bad_s=2.0,
                          estimate=None), LIMITS, BOX).action == LAND
    # ...and only once it has lasted: a brief jump is the bridge's business
    assert decide(healthy(follow_error_m=0.8, follow_bad_s=0.3, estimate=None),
                  LIMITS, BOX) is None


def test_landings_caused_by_doubting_vicon_are_flown_without_it():
    for changes in (dict(follow_error_m=0.6, follow_bad_s=1.0), dict(vicon_frozen_s=1.0)):
        assert decide(healthy(**changes), LIMITS, BOX).blind
    assert not decide(healthy(battery_low_s=3.0, battery_v=3.4), LIMITS, BOX).blind


def test_limits_say_which_of_them_were_changed():
    assert Limits().changed() == []
    assert Limits(max_height_m=1.8).changed() == ["max_height_m = 1.8 (standard 1.5)"]


def test_the_worst_finding_wins():
    finding = decide(healthy(position_age_s=1.0, tilt_deg=60.0), LIMITS, BOX)
    assert finding.action == KILL


def test_what_the_drone_reports_is_sure_and_measurements_are_not():
    assert decide(healthy(flags=("tumbled",)), LIMITS, BOX).sure
    assert not decide(healthy(tilt_deg=60.0), LIMITS, BOX).sure
    assert not decide(healthy(position_age_s=1.0), LIMITS, BOX).sure


def test_without_vicon_only_the_vicon_rows_are_skipped():
    snap = healthy(position_age_s=None, yaw_error_deg=None, uses_vicon=False)
    assert decide(snap, LIMITS, BOX) is None
    snap.position = (2.1, 0.0, 1.0)
    assert decide(snap, LIMITS, BOX).action == LAND


def test_box_geometry():
    assert BOX.outside_by((0.0, 0.0, 1.0)) == 0.0
    assert BOX.outside_by((2.3, 0.0, 1.0)) == pytest.approx(0.3)
    assert BOX.outside_by((0.0, -1.9, 1.7)) == pytest.approx(0.4)
    assert BOX.contains((1.7, 0.0, 1.0), margin=0.3) and not BOX.contains((1.8, 0, 1), margin=0.3)
    assert BOX.clamp((5.0, -5.0, 9.0), margin=0.2) == (1.8, -1.3, 1.3)
    assert angle_between(170.0, -170.0) == pytest.approx(-20.0)


# --- the monitor ---------------------------------------------------------------

class Rig:
    """A monitor wired to lists instead of a drone."""

    def __init__(self, on_event=None, on_blind=None, **limits):
        self.snap = healthy()
        self.landed, self.killed = [], []
        self.descent_s = 0.2             # seconds the descent takes
        self.limits = Limits(**limits)
        self.monitor = SafetyMonitor(lambda: self.snap, self._land, self.killed.append,
                                     self.limits, BOX, on_event=on_event, on_blind=on_blind)

    def _land(self, reason):
        self.landed.append(reason)
        return self.descent_s

    def look(self, times=1):
        for _ in range(times):
            self.monitor.check_now()


def test_on_the_ground_findings_do_nothing_but_a_stop_request_is_remembered():
    rig = Rig()
    rig.snap = healthy(tilt_deg=80.0, position_age_s=5.0)
    rig.look(10)
    assert not rig.landed and not rig.killed and rig.monitor.tripped is None
    rig.monitor.request(LAND, "a key was pressed")
    assert not rig.landed and not rig.killed          # never armed: nothing to stop
    assert rig.monitor.tripped == (LAND, "a key was pressed")    # ...but nothing may start


def test_a_stop_request_on_the_ground_cuts_the_motors_if_the_drone_was_ever_armed():
    rig = Rig()
    rig.monitor.may_be_armed = True       # armed earlier in this run, now "on the ground"
    rig.monitor.request(LAND, "Ctrl-C (once)")
    assert rig.killed == ["Ctrl-C (once)"] and not rig.landed


def test_armed_on_the_floor_every_key_and_every_fault_cuts_the_motors():
    rig = Rig()
    rig.monitor.phase("armed")
    rig.monitor.request(LAND, "a key was pressed")     # "land" makes no sense on the floor
    assert rig.killed == ["a key was pressed"] and not rig.landed
    assert rig.monitor.tripped[0] == KILL and rig.monitor.watching == "ground"

    rig = Rig()
    rig.monitor.phase("armed")
    rig.snap = healthy(position_age_s=1.0)             # a LAND finding
    rig.look(3)
    assert len(rig.killed) == 1 and not rig.landed


def test_a_landing_that_finds_the_drone_on_the_floor_cuts_the_motors_instead():
    rig = Rig()
    rig.descent_s = 0                     # what the link answers when it is not in the air
    rig.monitor.phase("flying")
    rig.monitor.request(LAND, "a key was pressed")
    assert rig.landed == ["a key was pressed"] and len(rig.killed) == 1
    assert rig.monitor.watching == "ground"


def test_the_command_goes_out_before_anything_is_reported():
    order = []
    rig = Rig(on_event=lambda *a, **k: order.append("recorded"))
    rig.monitor._kill = lambda reason: order.append("motors off")
    rig.monitor.phase("flying")
    rig.monitor.request(KILL, "the k key")
    rig.monitor.reporter.flush()
    assert order == ["motors off", "recorded"]


def test_a_stuck_terminal_or_a_full_disk_cannot_hold_up_a_safety_action(monkeypatch):
    stuck = threading.Event()

    def blocked(*args, **kwargs):         # printing and recording both hang for good
        stuck.wait(5.0)

    monkeypatch.setattr("builtins.print", blocked)
    rig = Rig(on_event=blocked)
    rig.monitor.phase("flying")
    t0 = time.monotonic()
    rig.monitor.request(LAND, "first")
    rig.monitor.request(KILL, "second")
    assert time.monotonic() - t0 < 0.2
    assert rig.landed == ["first"] and rig.killed == ["second"]
    stuck.set()


def test_a_failing_command_is_survived_and_the_motor_cut_still_tried():
    rig = Rig()
    rig.monitor._land = lambda reason: 1 / 0
    rig.monitor.phase("flying")
    rig.monitor.request(LAND, "a key was pressed")     # the landing command fails...
    assert len(rig.killed) == 1                        # ...so the motors are cut
    rig = Rig()
    rig.monitor._kill = lambda reason: 1 / 0
    rig.monitor.phase("flying")
    rig.monitor.request(KILL, "k")                     # must not raise
    assert rig.monitor.tripped == (KILL, "k") and rig.monitor.watching == "ground"


def test_a_landing_that_doubts_vicon_switches_it_off_first():
    order = []
    rig = Rig(on_blind=lambda: order.append("vicon off"))
    rig.monitor._land = lambda reason: order.append("land") or 0.2
    rig.monitor.phase("flying")
    rig.snap = healthy(follow_error_m=0.9, follow_bad_s=0.7)
    rig.look(3)
    assert order == ["vicon off", "land"]


def test_a_normal_landing_gets_a_motor_off_time_even_if_the_script_never_returns():
    rig = Rig(landing_extra_s=0.1)
    rig.monitor.phase("flying")
    rig.monitor.phase("landing", landing_s=0.1)        # what flight.land() does
    rig.look(1)
    assert not rig.killed
    time.sleep(0.25)
    rig.look(1)
    assert len(rig.killed) == 1 and "end of the landing" in rig.killed[0]


def test_the_monitor_only_counts_as_alive_while_it_keeps_looking():
    rig = Rig()
    assert not rig.monitor.alive          # not started
    release = threading.Event()
    rig.monitor.start()
    time.sleep(0.1)
    assert rig.monitor.alive
    rig.monitor._snapshot = lambda: release.wait(5.0) or healthy()    # it hangs
    time.sleep(0.7)
    assert not rig.monitor.alive          # the dead-man switch would now stop
    release.set()
    rig.monitor.stop()


def test_a_measured_problem_must_be_seen_three_times_in_a_row():
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.snap = healthy(position_age_s=1.0)
    rig.look(2)
    assert not rig.landed
    rig.snap = healthy()                 # one good look resets the count
    rig.look(1)
    rig.snap = healthy(position_age_s=1.0)
    rig.look(2)
    assert not rig.landed
    rig.look(1)
    assert len(rig.landed) == 1 and rig.monitor.tripped[0] == LAND
    assert rig.monitor.watching == "landing"


def test_what_the_drone_reports_is_acted_on_at_once():
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.snap = healthy(flags=("tumbled",))
    rig.look(1)
    assert rig.killed and rig.monitor.tripped[0] == KILL and rig.monitor.watching == "ground"


def test_an_emergency_landing_ends_with_the_motors_cut():
    rig = Rig(landing_extra_s=0.1)
    rig.monitor.watching = "flying"
    rig.monitor.request(LAND, "a key was pressed")
    assert rig.landed == ["a key was pressed"] and not rig.killed
    rig.look(1)
    assert not rig.killed                # still descending
    time.sleep(0.35)                     # 0.2 s descent + 0.1 s extra
    rig.look(1)
    assert len(rig.killed) == 1 and rig.monitor.watching == "ground"
    assert rig.monitor.cause == (LAND, "a key was pressed")


def test_kill_still_works_during_a_landing_and_land_is_not_repeated():
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.monitor.request(LAND, "first")
    rig.monitor.request(LAND, "second")
    rig.snap = healthy(position_age_s=9.0)
    rig.look(5)
    assert rig.landed == ["first"]
    rig.monitor.request(KILL, "the k key")
    assert rig.killed == ["the k key"] and rig.monitor.tripped == (KILL, "the k key")
    rig.monitor.request(KILL, "again")
    assert len(rig.killed) == 1


def test_a_request_during_a_normal_landing_puts_a_time_limit_on_it():
    rig = Rig(landing_extra_s=0.0, max_height_m=0.05, land_speed_ms=0.5)
    rig.monitor.watching = "landing"     # the script is landing normally
    rig.snap = healthy(position_age_s=9.0)
    rig.look(5)
    assert not rig.landed and not rig.killed      # LAND findings do not interrupt it
    rig.monitor.request(LAND, "Ctrl-C")
    assert not rig.landed                # no second landing command
    time.sleep(0.15)
    rig.look(1)
    assert len(rig.killed) == 1


def test_a_monitor_that_fails_in_flight_lands_the_drone_and_then_cuts_the_motors():
    """If a look itself goes wrong, the monitor cannot judge the flight any
    more. It lands the drone (it does not drop it), and the clock still cuts
    the motors at the end although every later look fails too."""
    rig = Rig(landing_extra_s=0.1)
    rig.monitor._snapshot = lambda: 1 / 0
    rig.monitor.watching = "flying"
    rig.monitor.start()
    time.sleep(0.15)
    assert len(rig.landed) == 1 and "safety monitor itself failed" in rig.landed[0]
    assert not rig.killed and rig.monitor.alive          # the dead-man switch keeps going
    time.sleep(0.4)                                      # 0.2 s descent + 0.1 s extra
    rig.monitor.stop()
    assert len(rig.killed) == 1 and rig.monitor.watching == "ground"


def test_a_monitor_that_fails_with_the_drone_armed_on_the_floor_cuts_the_motors():
    rig = Rig()
    rig.monitor._snapshot = lambda: 1 / 0
    rig.monitor.watching = "armed"
    rig.monitor.start()
    time.sleep(0.15)
    rig.monitor.stop()
    assert len(rig.killed) == 1 and not rig.landed


# --- one bad look ---------------------------------------------------------------

def test_one_bad_look_cannot_cut_the_motors_when_something_else_is_already_wrong():
    """Two looks with a reason to land, then one look that says "motors off":
    that is three looks with something wrong, so the drone lands. It is not
    three looks saying "motors off"."""
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.snap = healthy(position_age_s=1.0)             # a reason to land
    rig.look(2)
    rig.snap = healthy(position_age_s=1.0, tilt_deg=50.0)      # one look says KILL
    rig.look(1)
    assert not rig.killed and len(rig.landed) == 1
    assert "no Vicon position" in rig.landed[0]        # landed for the lasting reason


def test_one_bad_look_during_a_landing_does_not_cut_the_motors():
    """What led to the landing is still wrong during it. That must not count
    towards the three looks a motor cut needs."""
    rig = Rig(landing_extra_s=5.0)
    rig.descent_s = 5.0
    rig.monitor.watching = "flying"
    rig.snap = healthy(battery_low_s=3.0, battery_v=3.4)
    rig.look(3)
    assert rig.monitor.watching == "landing" and not rig.killed
    for _ in range(4):                                  # single bad looks, never in a row
        rig.snap = healthy(battery_low_s=3.0, battery_v=3.4, tilt_deg=50.0)
        rig.look(1)
        rig.snap = healthy(battery_low_s=3.0, battery_v=3.4)
        rig.look(2)
    assert not rig.killed
    rig.snap = healthy(battery_low_s=3.0, battery_v=3.4, tilt_deg=50.0)
    rig.look(3)                                         # three in a row is real
    assert len(rig.killed) == 1 and "tilted" in rig.killed[0]


# --- Ctrl-C and other signals -------------------------------------------------------

def test_a_signal_only_leaves_a_note_and_the_monitors_own_thread_acts_on_it():
    """ask() is what a signal handler calls. It must not act (the handler
    interrupts the main thread, perhaps in the middle of sending a command);
    the monitor's next look does."""
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.monitor.ask(LAND, "Ctrl-C (once)")
    assert not rig.landed and rig.monitor.tripped is None
    rig.look(1)
    assert rig.landed == ["Ctrl-C (once)"] and rig.monitor.tripped == (LAND, "Ctrl-C (once)")
    rig.monitor.ask(KILL, "Ctrl-C (twice)")
    rig.look(1)
    assert rig.killed == ["Ctrl-C (twice)"]
    # and with the monitor running on its own thread, within a few looks
    rig = Rig()
    rig.monitor.watching = "flying"
    rig.monitor.start()
    rig.monitor.ask(LAND, "the program was told to stop (SIGTERM)")
    time.sleep(0.1)
    rig.monitor.stop()
    assert rig.landed == ["the program was told to stop (SIGTERM)"]


# --- the end of a landing --------------------------------------------------------

def test_a_landing_that_ends_with_the_drone_still_in_the_air_says_so():
    """The motors are cut when the landing's time is up, wherever the drone
    is. If Vicon still sees it in the air, the record must say how high."""
    for height, wanted in ((0.45, "end of the landing: motors off, with Vicon still seeing "
                                  "the drone 0.45 m up"),
                           (0.02, "end of the landing: motors off"),      # down
                           (None, "end of the landing: motors off")):     # Vicon cannot say
        rig = Rig(landing_extra_s=0.05)
        rig.monitor.watching = "flying"
        rig.monitor.request(LAND, "a key was pressed")
        rig.snap = healthy(height_m=height)
        time.sleep(0.3)                                # 0.2 s descent + 0.05 s extra
        rig.look(1)
        assert rig.killed == [wanted]


# --- on the floor while ordered to fly ---------------------------------------------

def test_vicon_showing_the_drone_on_the_floor_while_it_is_ordered_to_fly_cuts_the_motors():
    snap = healthy(floor_s=0.2, ordered_height_m=0.47)
    assert decide(snap, LIMITS, BOX) is None           # not long enough yet
    snap = healthy(floor_s=0.35, ordered_height_m=0.47)
    finding = decide(snap, LIMITS, BOX)
    assert finding.action == KILL and "on the floor" in finding.reason and not finding.sure


def test_a_low_take_off_is_checked_against_a_share_of_its_own_height():
    """A take-off to 0.3 m rises 0.27 m: it never 'should have risen 0.3 m',
    so the check needs a lower mark for it."""
    unseen = dict(expected_rise_m=0.2, rise_m=0.01)
    assert decide(healthy(**unseen), LIMITS, BOX) is None              # as for a 1 m take-off
    assert decide(healthy(climb_m=0.97, **unseen), LIMITS, BOX) is None
    finding = decide(healthy(climb_m=0.27, **unseen), LIMITS, BOX)
    assert finding.action == KILL and "no lift-off seen" in finding.reason
    assert decide(healthy(climb_m=0.27, expected_rise_m=0.2, rise_m=0.15), LIMITS, BOX) is None


# --- the limits themselves ----------------------------------------------------------

@pytest.mark.parametrize("bad", [
    dict(confirm_looks=10 ** 9), dict(confirm_looks=2.5), dict(emergency_land_speed_ms=0.0),
    dict(climb_seen=0.0), dict(landing_extra_s=-5.0), dict(kill_margin_m=float("nan")),
    dict(max_speed_ms=float("inf")), dict(vicon_lost_s=30.0), dict(max_tilt_deg="45"),
])
def test_a_limit_that_would_switch_a_protection_off_is_refused(bad):
    with pytest.raises(ValueError, match="Safety limit"):
        Limits(**bad)


def test_the_limits_the_experiments_use_are_allowed():
    Limits(max_height_m=1.8)              # E5's height sweep
    Limits(warmup_s=0.0)                  # a simulator has nothing to warm up
