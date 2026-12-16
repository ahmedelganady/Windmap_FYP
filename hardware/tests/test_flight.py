"""Simulated flights: a normal one, and one for each thing that can go wrong.

Everything real is used except the hardware: cflib builds the command packets,
the Vicon reader runs in its own process, the safety monitor runs on its own
thread. Only the drone and the Vicon PC are simulated (sim.py).
"""
import math
import os
import signal
import threading
import time

import pytest
from cflib.crtp.crtpstack import CRTPPort

from windmap_hw import arena, flight, session, sim
from windmap_hw.recording import load_events
from windmap_hw.safety import KILL, LAND, Limits

BOX = arena.SIM_ARENA.box
STREAMED_SETPOINT_PORTS = {CRTPPort.COMMANDER, CRTPPort.COMMANDER_GENERIC}


def hover(seconds=30.0, height=1.0):
    def sequence(f):
        f.takeoff(height)
        f.hold(seconds, label="hover")
    return sequence


class Result:
    pass


def fly(sequence, faults=(), world=None, keys=None, limits=None, expect_error=None):
    """Run one simulated flight through session.fly(). Returns what happened."""
    options = ["--dry-run"] + [f"--fault={f}" for f in faults]
    if keys:
        options.append(f"--keys={keys}")
    args = session.parser("test", flying=True).parse_args(options)
    r = Result()
    r.world = world or sim.World()
    r.error = None
    with session.open_session(args, "test_flight", world=r.world, limits=limits) as s:
        s.preflight_watch_s = 0.4
        try:
            r.completed = s.fly(sequence)
        except Exception as e:           # the sequence itself failed
            r.completed, r.error = False, e
        r.packets = list(s.cf.packets)
        r.session = s
        time.sleep(1.3)                  # long enough for the dead-man to run out
    r.outcome = s.outcome
    r.events = load_events(s.run / "events.csv")
    r.safety = [(row.label, row["info"]["reason"]) for _, row in
                r.events[r.events.kind == "safety"].iterrows()]
    if expect_error is None:
        assert r.error is None, r.error
    return r


def assert_down_and_off(world):
    assert not world.thrusting and not world.armed
    assert world.p[2] < 0.06, f"still at {world.p[2]:.2f} m"


# The simulated drone also cuts its motors by itself, 1 s after the dead-man
# messages stop. So "the motors ended up off" proves nothing about the laptop's
# own commands. These two look at what the drone actually RECEIVED, and when.

def times(r, action):
    """Laptop times of the monitor's LAND or KILL actions in this run."""
    return [row.t0 for _, row in r.events[(r.events.kind == "safety")
                                          & (r.events.label == action)].iterrows()]


def got(world, name):
    """Laptop times at which the simulated drone received this command."""
    return [wall for _, wall, received in world.received if received == name]


def assert_the_laptop_cut_the_motors(r):
    """The motor-off command arrived when the monitor decided, and the drone's
    own dead-man switch never had to act."""
    decided = times(r, KILL)[0]
    assert any(abs(t - decided) < 0.15 for t in got(r.world, "emergency_stop")), \
        "no emergency stop reached the drone when the monitor acted"
    assert r.world.watchdog_cut_t is None, "the dead-man switch cut the motors, not the laptop"


def assert_the_laptop_landed_it(r):
    decided = times(r, LAND)[0]
    assert any(abs(t - decided) < 0.15 for t in got(r.world, "land")), \
        "no landing command reached the drone when the monitor acted"
    assert r.world.watchdog_cut_t is None, "the dead-man switch cut the motors, not the laptop"


# --- the normal case -----------------------------------------------------------

def test_a_normal_flight_takes_off_moves_lands_and_locks_afterwards():
    def sequence(f):
        f.takeoff(1.0)
        f.hold(2.0, label="hover")
        f.move_to(x=0.6, yaw_deg=f.home_yaw + 90.0)
        f.line_to(-0.6, 0.0, speed=0.5, label="pass")
        f.hold(1.5, label="after")

    r = fly(sequence)
    assert r.completed and r.outcome == "completed" and not r.safety
    assert_down_and_off(r.world)
    assert r.world.p[0] == pytest.approx(-0.6, abs=0.1)
    assert math.degrees(r.world.yaw) == pytest.approx(90.0, abs=5.0)
    assert r.world.locked                # the dead-man stopped, so the drone locked
    kinds = list(r.events.kind)
    for kind in ("armed", "takeoff", "hold", "move", "line", "land", "disarmed"):
        assert kind in kinds
    ports = {port for port, _, _ in r.packets}
    assert CRTPPort.SETPOINT_HL in ports and CRTPPort.SUPERVISOR in ports
    assert not ports & STREAMED_SETPOINT_PORTS      # nothing is ever streamed
    # what the drone was sent, in order; the last thing is "motors off, for sure"
    names = [name for _, _, name in r.world.received]
    assert names[:2] == ["arm", "takeoff"] and names.count("land") == 1
    assert names[-4:] == ["emergency_stop", "stop", "disarm", "emergency_stop"]
    assert r.world.watchdog_cut_t is None


def test_takeoff_keeps_the_heading_the_drone_started_with():
    world = sim.World(yaw_deg=70.0)
    r = fly(hover(2.0), world=world)
    assert r.completed
    assert math.degrees(world.yaw) == pytest.approx(70.0, abs=4.0)


# --- things going wrong --------------------------------------------------------

def test_vicon_lost_in_flight_lands_and_cuts_the_motors():
    r = fly(hover(), faults=["vicon_dropout@4"])
    assert not r.completed and "no Vicon position" in r.outcome
    assert r.safety[0][0] == LAND and r.safety[-1][0] == KILL      # landing, then motors off
    assert_down_and_off(r.world)
    assert_the_laptop_landed_it(r)
    assert_the_laptop_cut_the_motors(r)
    assert r.session.bridge.lost
    assert r.world.t - r.world.takeoff_t < 12.0                    # did not hover on


def test_a_vicon_jump_is_never_sent_to_the_drone():
    r = fly(hover(), faults=["vicon_jump@4"])
    assert not r.completed and r.safety[0][0] == LAND
    assert r.session.bridge.jumps > 20
    sent_x = [pos[0] for _, pos, _ in r.session.cf.extpos_sent]
    assert max(sent_x) < 0.3             # the 0.6 m jump never went out
    assert_down_and_off(r.world)


def test_radio_loss_is_caught_by_the_dead_man_switch():
    r = fly(hover(), faults=["radio_loss@4"])
    assert not r.completed
    assert r.world.locked and not r.world.thrusting
    assert r.world.p[2] < 0.06           # it dropped: nothing else can reach it
    assert r.world.watchdog_cut_t is not None       # this time the dead-man switch did it


def test_low_battery_lands():
    r = fly(hover(), faults=["low_battery@3"])
    assert not r.completed and "battery" in r.outcome and r.safety[0][0] == LAND
    assert_down_and_off(r.world)
    assert_the_laptop_landed_it(r)


def test_a_position_estimate_that_runs_away_lands():
    r = fly(hover(), faults=["flyaway@3"])
    assert not r.completed and r.safety[0][0] == LAND
    assert "position estimate" in r.outcome or "outside the flight box" in r.outcome
    assert_down_and_off(r.world)
    assert BOX.outside_by(r.world.p) < Limits().kill_margin_m + 0.3


def test_heading_drift_lands():
    r = fly(hover(), faults=["yaw_drift@1"])
    assert not r.completed and "heading" in r.outcome and r.safety[0][0] == LAND
    assert_down_and_off(r.world)


def test_a_tumble_cuts_the_motors_at_once():
    r = fly(hover(), faults=["tumble@3"])
    assert not r.completed and r.safety[0][0] == KILL
    assert not r.world.thrusting and not r.world.armed
    assert_the_laptop_cut_the_motors(r)


def test_no_lift_off_is_noticed_and_the_motors_are_cut():
    r = fly(hover(), faults=["no_liftoff"])
    assert not r.completed and "no lift-off" in r.outcome and r.safety[0][0] == KILL
    assert r.world.locked and not r.world.armed
    assert_the_laptop_cut_the_motors(r)


# --- Vicon is there, and wrong ---------------------------------------------------

def test_vicon_looking_at_something_else_is_caught_while_taking_off():
    # The hat lies on the floor (or Vicon tracks another object): a steady,
    # believable position that is not the drone's. The drone is told it is not
    # rising, so it climbs hard. Only the plan can show that Vicon is wrong.
    r = fly(hover(), faults=["hat_off"])
    assert not r.completed and r.safety[0][0] == KILL and "no lift-off seen" in r.outcome
    assert_the_laptop_cut_the_motors(r)
    assert r.world.top_z < 1.0, f"it reached {r.world.top_z:.2f} m before the motors were cut"
    assert got(r.world, "emergency_stop")[0] - got(r.world, "takeoff")[0] < 2.0
    print(f"(cut {got(r.world, 'emergency_stop')[0] - got(r.world, 'takeoff')[0]:.2f} s after "
          f"the take-off command, at a true height of at most {r.world.top_z:.2f} m)")


def test_a_vicon_stream_that_repeats_itself_lands_the_drone_without_vicon():
    r = fly(hover(), faults=["vicon_stuck@4"])
    assert not r.completed and r.safety[0][0] == LAND and "stream is stuck" in r.outcome
    assert r.session.bridge.withhold                # the landing did not use Vicon
    assert_the_laptop_landed_it(r)
    assert_down_and_off(r.world)
    assert BOX.outside_by(r.world.p) == 0.0


def test_vicon_data_that_arrives_late_is_not_passed_on():
    r = fly(hover(), faults=["vicon_late@4"])
    assert not r.completed and r.safety[0][0] == LAND and "no Vicon position" in r.outcome
    assert r.session.bridge.lost
    assert_down_and_off(r.world)


# --- the commands themselves ------------------------------------------------------

def test_nothing_can_be_sent_to_the_drone_once_the_monitor_has_acted():
    def sequence(f):
        f.takeoff(1.0)
        try:
            f.wait_for_key(20.0, "Press any key")   # the key lands it...
        except flight.FlightAborted:
            pass
        f.move_to(x=0.5)                             # ...and this must not undo that

    r = fly(sequence, keys="x")
    assert not r.completed and r.safety[0] == (LAND, "a key was pressed")
    assert "go_to" not in [name for _, _, name in r.world.received]
    assert_down_and_off(r.world)
    assert abs(r.world.p[0]) < 0.2


def test_a_key_pressed_while_the_drone_is_arming_cuts_the_motors():
    def sequence(f):
        if f.link.interactive:           # (not in the preview)
            threading.Timer(1.0, f.link.monitor.request,
                            (LAND, "a key was pressed")).start()
        f.takeoff(1.0)

    # this drone ignores the arming request, so the script waits (up to 4 s)
    t0 = time.monotonic()
    r = fly(sequence, faults=["refuse_arming"])
    assert not r.completed and "a key was pressed" in r.outcome
    assert r.safety[0][0] == KILL                    # on the floor, "land" means motors off
    assert_the_laptop_cut_the_motors(r)
    assert "takeoff" not in [name for _, _, name in r.world.received]
    assert time.monotonic() - t0 < 12.0


def test_the_drone_is_not_armed_unless_the_dead_man_switch_is_running():
    def sequence(f):
        if f.link.interactive:           # (not in the preview)
            f.link.deadman.ok = lambda: False        # it has nothing to say
        f.takeoff(1.0)

    r = fly(sequence)
    assert not r.completed and "dead-man switch did not start" in r.outcome
    assert "arm" not in [name for _, _, name in r.world.received]


def test_a_safety_monitor_that_hangs_stops_the_dead_man_switch():
    hung = threading.Event()

    def sequence(f):
        f.takeoff(0.5)
        if f.link.interactive:           # (not in the preview)
            f.link.monitor._snapshot = lambda: hung.wait(20.0)   # it never comes back
        f.hold(10.0)

    try:
        r = fly(sequence)
    finally:
        hung.set()
    assert not r.completed and "safety monitor has stopped looking" in r.outcome
    assert r.world.watchdog_cut_t is not None        # the drone cut its own motors
    assert not r.world.thrusting


def test_a_second_look_just_before_arming_catches_what_changed(monkeypatch):
    world = sim.World()
    real_preflight, calls = flight.preflight, []

    def preflight(*args, **kwargs):
        checks = real_preflight(*args, **kwargs)
        calls.append(len(checks))
        world.params.battery_v = 3.5                 # goes flat while the checklist is read
        return checks

    monkeypatch.setattr(flight, "preflight", preflight)
    r = fly(hover(), world=world)
    assert len(calls) == 2 and not r.completed
    assert r.outcome == "not flown: a check failed just before arming"
    assert not world.received                        # nothing at all was sent


def test_speed_is_only_believed_when_two_stretches_agree():
    fast, back, slow = (5.0, 0.0, 0.0), (-5.0, 0.0, 0.0), (0.2, 0.0, 0.0)
    assert flight.sustained_speed([fast]) is None
    assert flight.sustained_speed([slow, fast]) == pytest.approx(0.2)    # one jump
    assert flight.sustained_speed([fast, back]) == 0.0                   # there and back
    assert flight.sustained_speed([fast, fast]) == pytest.approx(5.0)    # really moving


def test_the_laptop_knows_where_the_drone_was_told_to_be():
    told = flight.Told(10.0, 2.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert told.at(9.0) == ((0.0, 0.0, 0.0), 0.0)
    position, speed = told.at(11.0)                  # half way: half the distance, top speed
    assert position[2] == pytest.approx(0.5) and speed == pytest.approx(flight.SMOOTH_PEAK / 2)
    assert told.at(13.0) == ((0.0, 0.0, 1.0), 0.0) and told.finished(12.0)
    line = flight.Told(0.0, 4.0, (0.0, 0.0, 1.0), (2.0, 0.0, 1.0), linear=True)
    assert line.at(1.0)[0][0] == pytest.approx(0.5) and line.at(1.0)[1] == pytest.approx(0.5)
    # the same curve as the simulated firmware flies
    move = sim.Move(10.0, 2.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0)
    for t in (10.3, 10.9, 11.6):
        assert told.at(t)[0] == pytest.approx(move.ref(t)[0])


def test_a_drone_that_refuses_to_arm_is_not_flown():
    r = fly(hover(), faults=["refuse_arming"])
    assert not r.completed and "did not become ready" in r.outcome
    assert r.world.takeoff_t is None and not r.world.armed


def test_being_blown_out_of_the_flight_box_ends_the_flight():
    world = sim.World()
    world.after_takeoff(4.0, lambda w: setattr(w.params, "wind", (9.0, 0.0, 0.0)))
    r = fly(hover(), world=world)
    assert not r.completed
    assert "outside the flight box" in r.outcome or "told to be" in r.outcome
    assert not world.thrusting and not world.armed
    assert r.safety[0][0] in (LAND, KILL) and "outside the flight box" in str(r.safety)
    assert world.watchdog_cut_t is None


def test_any_key_lands_and_k_cuts_the_motors():
    def sequence(f):
        f.takeoff(1.0)
        f.wait_for_key(20.0, "Press any key")

    r = fly(sequence, keys="x")
    assert not r.completed and r.safety[0] == (LAND, "a key was pressed")
    assert_down_and_off(r.world)
    assert_the_laptop_landed_it(r)
    assert_the_laptop_cut_the_motors(r)              # at the end of the landing

    r = fly(sequence, keys="kill")
    assert r.safety[0] == (KILL, "the k key")
    assert r.world.locked and not r.world.thrusting
    assert_the_laptop_cut_the_motors(r)


def test_ctrl_c_lands_and_a_second_ctrl_c_cuts_the_motors():
    def interrupt_after(seconds, times):
        def run():
            for _ in range(times):
                time.sleep(seconds)
                os.kill(os.getpid(), signal.SIGINT)
        threading.Thread(target=run, daemon=True).start()

    world = sim.World()
    world.after_takeoff(3.0, lambda w: interrupt_after(0.0, 1))
    r = fly(hover(), world=world)
    assert r.safety[0] == (LAND, "Ctrl-C (once)")
    assert_down_and_off(world)

    world = sim.World()
    world.after_takeoff(3.0, lambda w: interrupt_after(0.25, 2))
    r = fly(hover(), world=world)
    # (the reasons too: the motor cut that ends every landing is also a KILL)
    assert r.safety[:2] == [(LAND, "Ctrl-C (once)"), (KILL, "Ctrl-C (twice)")]
    assert world.locked and not world.thrusting
    assert times(r, KILL)[0] - times(r, LAND)[0] < 0.6, "the second Ctrl-C did not act at once"
    assert world.motor_stops[-1][0] > 0.5, "(it was still well up: the cut was the Ctrl-C's)"


def test_an_error_in_the_experiment_still_brings_the_drone_down():
    def sequence(f):
        f.takeoff(1.0)
        f.hold(1.0)
        if f.link.interactive:           # only in the real flight, not in the preview
            raise ZeroDivisionError("a bug in the experiment")

    r = fly(sequence, expect_error=True)
    assert isinstance(r.error, ZeroDivisionError)
    assert "ZeroDivisionError" in r.outcome
    assert r.world.takeoff_t is not None and r.safety[0][0] == LAND
    assert_down_and_off(r.world)


def test_a_bug_that_shows_in_the_preview_is_caught_before_arming():
    def sequence(f):
        f.takeoff(1.0)
        raise ZeroDivisionError("a bug in the experiment")

    r = fly(sequence)
    assert not r.completed and r.outcome.startswith("not flown")
    assert r.world.takeoff_t is None and r.world.wdt_last is None


def test_a_plan_outside_the_box_is_refused_before_arming():
    def sequence(f):
        f.takeoff(1.0)
        f.move_to(x=1.9)                 # the box ends at 2.0, less a 0.3 m margin

    r = fly(sequence)
    assert not r.completed and r.outcome.startswith("not flown")
    assert r.world.takeoff_t is None and r.world.wdt_last is None    # never armed
    plan = [c for c in r.session.meta["preflight"] if c[0] == "flight plan"][0]
    assert plan[1] is False and "not allowed" in plan[2]


def test_a_drone_that_is_not_ready_is_not_flown():
    world = sim.World()
    world.params.battery_v = 3.7                       # too empty
    world.params.boot_age_s = 20.0                     # only just switched on
    world.place(x=1.9)                                 # too close to the edge
    limits = Limits(warmup_s=20.4)                     # (so the test does not wait long)
    r = fly(hover(), world=world, limits=limits)
    failed = {c[0] for c in r.session.meta["preflight"] if not c[1]}
    assert {"battery", "inside the flight box", "on the take-off spot"} <= failed
    assert "warm-up" not in failed                     # it waited for that one
    assert world.takeoff_t is None


# --- manual jog ----------------------------------------------------------------

def jog_sequence(f):
    f.takeoff(1.0)
    f.jog(max_s=30.0)


def test_jog_keys_move_the_target_ten_centimetres_each():
    r = fly(jog_sequence, keys="up,up,left,w,land")
    assert r.completed and not r.safety
    steps = r.events[r.events.kind == "jog_step"]
    assert list(steps.label) == ["up", "up", "left", "w"]
    last = steps.iloc[-1]["info"]
    assert (last["x"], last["y"], last["z"]) == pytest.approx((0.2, 0.1, 1.1), abs=1e-6)
    assert_down_and_off(r.world)
    assert r.world.p[0] == pytest.approx(0.2, abs=0.05)
    assert r.world.p[1] == pytest.approx(0.1, abs=0.05)


def test_jog_cannot_leave_the_flight_box():
    world = sim.World(pos=(1.55, 0.0, sim.GROUND_Z))   # 0.15 m from the planning edge
    room = arena.Arena("test", "simulated", 0, 200, BOX, takeoff_spot=None)
    old, arena.SIM_ARENA = arena.SIM_ARENA, room
    try:
        r = fly(jog_sequence, world=world, keys="up,up,up,land")
    finally:
        arena.SIM_ARENA = old
    assert r.completed
    assert list(r.events[r.events.kind == "jog_step"].label) == ["up"]
    assert len(r.events[r.events.kind == "jog_refused"]) == 2
    assert world.p[0] < 1.72


def test_the_kill_key_works_during_jog():
    r = fly(jog_sequence, keys="up,kill")
    assert not r.completed and r.safety[0] == (KILL, "the k key")
    assert r.world.locked
    assert_the_laptop_cut_the_motors(r)


# --- plans without a drone -------------------------------------------------------

def test_preview_adds_up_time_and_checks_every_step():
    limits = Limits()
    plan = flight.preview(hover(45.0), BOX, limits)
    climb = (1.0 - 0.03) / limits.land_speed_ms      # up and down at the same gentle speed
    assert plan.flight_s == pytest.approx((climb + 2.0) + 45.0 + (climb + 0.5))
    assert flight.SMOOTH_PEAK * limits.land_speed_ms <= limits.max_plan_speed_ms
    assert [s[0] for s in plan.steps] == ["takeoff", "hold", "land"]
    quick = flight.preview(hover(45.0), BOX, limits, time_scale=0.2)
    assert quick.flight_s == pytest.approx((climb + 2.0) + 9.0 + (climb + 0.5))

    def bad(change):
        def sequence(f):
            f.takeoff(1.0)
            change(f)
        return sequence

    for change in (lambda f: f.move_to(y=1.3),             # too near the wall
                   lambda f: f.move_to(z=1.3),             # above the height limit
                   lambda f: f.move_to(z=0.2),             # too low
                   lambda f: f.line_to(1.0, 0.0, speed=1.5),   # too fast
                   lambda f: f.hold(300.0),                # longer than one battery
                   lambda f: f.takeoff(1.0)):              # already flying
        with pytest.raises(flight.PlanError):
            flight.preview(bad(change), BOX, limits)


def test_a_plan_with_a_number_that_is_not_a_number_is_refused():
    # NaN compares False with everything, so a plain "is it in range?" lets it
    # through to the drone. Every number in a plan is checked for it.
    nan, inf, limits = float("nan"), float("inf"), Limits()

    def plan(change):
        return lambda f: (f.takeoff(1.0), change(f))

    for change in (lambda f: f.move_to(yaw_deg=nan),
                   lambda f: f.move_to(x=inf),
                   lambda f: f.move_to(z=nan),
                   lambda f: f.move_to(yaw_deg=90.0, turn_dps=1e9),    # an instant turn
                   lambda f: f.move_to(yaw_deg=90.0, turn_dps=-5.0),
                   lambda f: f.move_to(x=0.5, speed=nan),
                   lambda f: f.move_to(x=0.5, settle_s=-1.0),
                   lambda f: f.line_to(nan, 0.0, speed=0.5),
                   lambda f: f.line_to(1.0, 0.0, speed=nan),
                   lambda f: f.hold(nan),
                   lambda f: f.hold(-5.0),
                   lambda f: f.wait(inf),
                   lambda f: f.jog(step_m=nan),
                   lambda f: f.hold("ten")):
        with pytest.raises(flight.PlanError):
            flight.preview(plan(change), BOX, limits)
    with pytest.raises(flight.PlanError):
        flight.preview(lambda f: f.takeoff(nan), BOX, limits)
    with pytest.raises(flight.PlanError, match="No flight box"):
        flight.preview(hover(), None, limits)


def test_a_smooth_move_is_timed_from_its_top_speed():
    plan = flight.preview(lambda f: (f.takeoff(1.0), f.move_to(x=1.0, speed=0.5, settle_s=0.0)),
                          BOX, Limits())
    move = [s for s in plan.steps if s[0] == "move"][0]
    assert move[2] == pytest.approx(flight.SMOOTH_PEAK * 1.0 / 0.5)


# --- the keyboard and the dead-man switch, without a drone -------------------------

def test_the_dead_man_switch_says_nothing_unless_somebody_is_watching():
    sent = []

    class Supervisor:
        def send_emergency_stop_watchdog(self):
            sent.append(time.monotonic())

    class Drone:
        supervisor = Supervisor()

    watching = [True]
    deadman = flight.DeadMan(Drone(), ok=lambda: watching[0], period_s=0.02)
    deadman.start()
    assert deadman.running and deadman.sent >= 1     # start() waits for the first one
    time.sleep(0.1)
    watching[0] = False                               # the monitor has died
    time.sleep(0.05)
    count = len(sent)
    time.sleep(0.15)
    assert len(sent) == count and deadman.held_back > 3
    deadman.stop()


def test_ctrl_s_and_ctrl_z_arrive_as_ordinary_keys_and_arrows_are_read(monkeypatch):
    # A real terminal is needed for single key presses; a "pty" is a pretend
    # one. Ctrl-S would normally freeze the terminal's output and Ctrl-Z would
    # suspend the program in mid-air: both must simply count as a key.
    import pty
    import termios
    master, slave = pty.openpty()

    class Terminal:
        def fileno(self):
            return slave

        def isatty(self):
            return True

    monkeypatch.setattr(flight.sys, "stdin", Terminal())
    pressed = []
    keys = flight.Keys()
    keys.on_abort = lambda action, reason: pressed.append(action)
    keys.start()
    try:
        assert not termios.tcgetattr(slave)[0] & termios.IXON
        for byte in (b"\x13", b"\x1a", b"k"):          # Ctrl-S, Ctrl-Z, k
            os.write(master, byte)
            time.sleep(0.2)
        assert pressed == [LAND, LAND, KILL]
        keys.jogging = True
        os.write(master, b"\x1b[A")                    # the up arrow
        os.write(master, b"w")
        assert keys.next_jog(timeout=1.0) == "up" and keys.next_jog(timeout=1.0) == "w"
        os.write(master, b"q")                          # not a jog key: land
        time.sleep(0.2)
        assert keys.land_pressed
    finally:
        keys.stop()
        os.close(master)
        os.close(slave)


def test_no_real_flight_until_e2_has_passed_for_this_hat_fit():
    # Session.fly() in hardware mode, stopped before anything is connected.
    s = session.Session()
    s.mode, s.experiment = "hardware", "e04_first_flights"
    s.drone = session.drones.get()

    def refusal(*options):
        s.args = session.parser("test", flying=True).parse_args(list(options))
        with pytest.raises(SystemExit) as stopped:
            s.fly(hover())
        assert s.cf is None                           # nothing was ever opened
        return str(stopped.value)

    def save_e2(fit, **options):
        session.handoff.save(s.drone.name, "e02_vicon_agreement",
                             {"e02.vicon_late_s": (0.008, "s", "")},
                             {"run": f"x/{fit}", "hat_fit": fit}, **options)

    assert "no --hat-fit label" in refusal()
    assert "E2 has not been analysed and saved" in refusal("--hat-fit", "fit2")
    save_e2("fit1")
    assert "was for hat fit 'fit1', and this run says 'fit2'" in refusal("--hat-fit", "fit2")
    save_e2("fit2", forced=True)
    assert "saved with --force" in refusal("--hat-fit", "fit2")
    save_e2("fit2")
    # E2 is in order now: what stops another experiment next is the E4 ladder
    s.experiment = "e05_hover_baseline"
    assert "first-flight steps have not all been passed" in refusal("--hat-fit", "fit2")


def test_no_real_flight_of_another_experiment_before_the_first_flight_steps():
    # Session.fly() in hardware mode, stopped before anything is connected.
    s = session.Session()
    s.args = session.parser("test", flying=True).parse_args(["--hat-fit", "fit1"])
    s.mode, s.experiment = "hardware", "e05_hover_baseline"
    s.drone = session.drones.get()
    session.handoff.save(s.drone.name, "e02_vicon_agreement",
                         {"e02.vicon_late_s": (0.008, "s", "")}, {"run": "x", "hat_fit": "fit1"})
    with pytest.raises(SystemExit, match="first-flight steps have not all been passed"):
        s.fly(hover())
    assert s.cf is None                               # nothing was ever opened

    session.handoff.save(s.drone.name, "e04_first_flights",
                         {"e04.passed_steps": (list(session.FIRST_FLIGHTS[:-1]), "", "")},
                         {"run": "x"})
    with pytest.raises(SystemExit, match="Missing: drill_vicon_high"):
        s.fly(hover())
