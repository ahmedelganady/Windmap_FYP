"""Simulated flights: how a flight ends when something is wrong at the end of it.

These are the cases an independent check of the safety code found: the hat
coming off in the air, wild Vicon frames, landings that do not get down,
Ctrl-C at an awkward moment, a closed terminal. Each test here failed, or
could not have failed, before the fix it belongs to.

The helpers (fly, got, times, ...) are the ones test_flight.py uses.
"""
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest
from cflib.crazyflie.high_level_commander import HighLevelCommander
from cflib.crtp.crtpstack import CRTPPort

from windmap_hw import flight, sim
from windmap_hw.safety import KILL, LAND, Limits, Snapshot

from test_flight import (assert_down_and_off, assert_the_laptop_cut_the_motors,
                         assert_the_laptop_landed_it, fly, got, hover, times)


def assert_it_was_landed_not_dropped(world):
    """Where the drone truly was when its motors stopped: low and slow."""
    height, sink = world.motor_stops[-1]
    assert height < 0.08 and sink < 0.5, \
        f"the motors stopped {height:.2f} m up, with the drone sinking at {sink:.2f} m/s"


# --- Vicon is there, and wrong ---------------------------------------------------

@pytest.mark.parametrize("height", [0.5, 1.0])
def test_the_hat_coming_off_in_the_air_cuts_the_motors(height):
    """Vicon follows the hat down to the floor. The drone is told it is on the
    floor, so it climbs as hard as it can. Nothing can land it (it does not
    know where it is); the motors must stop, and soon."""
    r = fly(hover(15.0, height), faults=["hat_falls@5"])
    assert not r.completed
    kills = [reason for action, reason in r.safety if action == KILL]
    assert kills and "on the floor" in kills[0], r.safety
    cut = got(r.world, "emergency_stop")[0] - got(r.world, "takeoff")[0] - 5.0
    assert cut < 1.3, f"the motors were cut {cut:.2f} s after the hat came off"
    assert_the_laptop_cut_the_motors(r)
    print(f"(hover at {height} m: motors cut {cut:.2f} s after the hat came off, "
          f"the drone having reached {r.world.top_z:.2f} m)")
    assert r.world.top_z < height + 1.0


def test_a_low_take_off_with_the_hat_left_on_the_floor_is_cut_too():
    """A take-off to 0.3 m rises 0.27 m, less than the 0.3 m the take-off check
    waits for. It needs its own, lower mark."""
    r = fly(hover(10.0, 0.3), faults=["hat_off"])
    assert not r.completed and r.safety[0][0] == KILL and "no lift-off seen" in r.safety[0][1]
    cut = got(r.world, "emergency_stop")[0] - got(r.world, "takeoff")[0]
    assert cut < 2.2 and r.world.top_z < 0.9, (cut, r.world.top_z)
    assert_the_laptop_cut_the_motors(r)


def test_a_few_wild_vicon_frames_do_not_end_a_good_flight():
    """Vicon puts the drone 3 m away for a tenth of a second. Nothing of that
    is sent to the drone, and the monitor must not cut the motors of a drone
    that is hovering where it should."""
    world = sim.World()
    world.after_takeoff(5.0, lambda w: setattr(w, "vicon_offset", [3.0, 0.0, 0.0]))
    world.after_takeoff(5.1, lambda w: setattr(w, "vicon_offset", [0.0, 0.0, 0.0]))
    r = fly(hover(8.0), world=world)
    assert r.completed and not r.safety, r.safety
    assert r.session.bridge.jumps > 5
    assert_it_was_landed_not_dropped(world)


def test_vicon_jumping_far_away_and_staying_there_lands_the_drone_and_does_not_drop_it():
    """3 m away is outside the flight box. But a drone cannot jump, so this is
    not the drone: it is landed on its own sensors, not dropped."""
    world = sim.World()
    world.after_takeoff(5.0, lambda w: setattr(w, "vicon_offset", [3.0, 0.0, 0.0]))
    r = fly(hover(15.0), world=world)
    assert not r.completed and r.safety[0][0] == LAND, r.safety
    assert not any("outside the flight box" in reason for _, reason in r.safety), r.safety
    assert r.session.bridge.withhold or r.session.bridge.lost
    assert world.land_durations and world.land_durations[0] > 1.8     # a descent, not a slam
    assert_the_laptop_landed_it(r)


# --- what the monitor believes of Vicon, look by look ------------------------------

class Looks:
    """The monitor's question "is this Vicon sample the drone?", asked one
    look at a time, with the clock in the test's hands."""

    def __init__(self):
        self.link = SimpleNamespace(_seen_last=None, _doubt_since=None, _agree_since=None,
                                    limits=Limits())
        self.t = 100.0

    def look(self, vicon, estimate, after_s=0.02):
        self.t += after_s
        sample = SimpleNamespace(pos=vicon, t_mono=self.t)
        return flight.LiveLink._believed(self.link, sample, estimate, Snapshot())

    def steady(self, vicon, estimate, seconds):
        """Looks every 20 ms for this long; what each one answered."""
        return [self.look(vicon, estimate) for _ in range(round(seconds / 0.02))]


HERE, AWAY = (0.0, 0.0, 1.0), (3.0, 0.0, 1.0)


def test_a_pause_alone_does_not_make_the_monitor_doubt_vicon():
    """The laptop stalls, or the WiFi does: for a quarter of a second the
    monitor sees no Vicon sample. Vicon comes back where the drone believes
    it is, so there is nothing to doubt. (Doubting it refused take-offs and,
    twice in a row, landed a good flight without Vicon.)"""
    looks = Looks()
    assert all(looks.steady(HERE, HERE, 1.0))
    for _ in range(4):                               # pause after pause
        assert looks.look((0.05, 0.0, 1.0), HERE, after_s=0.25)
        assert all(looks.steady((0.05, 0.0, 1.0), HERE, 0.2))


def test_vicon_coming_back_somewhere_else_after_a_pause_has_to_earn_belief():
    looks = Looks()
    assert all(looks.steady(HERE, HERE, 1.0))
    assert not looks.look((0.5, 0.0, 1.0), HERE, after_s=0.25)   # 0.5 m from the estimate
    assert not any(looks.steady((0.5, 0.0, 1.0), HERE, 1.0))     # and it stays doubted
    answers = looks.steady(HERE, HERE, 0.7)                      # back where the drone is:
    assert not any(answers[:20]) and all(answers[-5:])           # believed after 0.5 s


def test_a_jump_is_doubted_even_when_no_look_was_missed():
    looks = Looks()
    assert all(looks.steady(HERE, HERE, 1.0))
    assert not looks.look(AWAY, HERE)                 # 3 m in 20 ms: not a drone
    assert not any(looks.steady(AWAY, HERE, 0.5))
    assert not looks.look(HERE, HERE)                 # jumping back is a jump too
    answers = looks.steady(HERE, HERE, 0.7)
    assert not any(answers[:20]) and all(answers[-5:])


def test_the_very_first_look_is_believed_only_if_the_drone_agrees():
    assert Looks().look(HERE, HERE)
    assert Looks().look(HERE, None)                   # no estimate yet: nothing to compare
    assert not Looks().look(HERE, AWAY)


# --- the look before arming --------------------------------------------------------

def miss_vicon(monkeypatch, which):
    """Make the pre-flight check's own looks miss Vicon: `which(n)` says
    whether its n-th look (counted from 0) does."""
    real, count = flight.LiveLink.snapshot, []

    def snapshot(self):
        snap = real(self)
        if threading.current_thread() is threading.main_thread():
            count.append(1)
            if which(len(count) - 1):
                snap.from_vicon, snap.position, snap.height_m = False, snap.estimate, None
        return snap
    monkeypatch.setattr(flight.LiveLink, "snapshot", snapshot)
    return count


def test_one_look_that_misses_vicon_before_arming_does_not_refuse_the_flight(monkeypatch):
    """The checks look twice (0 and 1), and twice more just before arming (2
    and 3). Look 3 misses Vicon; the next one has it again."""
    count = miss_vicon(monkeypatch, lambda n: n == 3)
    r = fly(hover(2.0))
    assert r.completed, r.outcome
    assert len(count) >= 5
    vicon_row = [row for row in r.session.meta["preflight"] if row[0] == "Vicon tracking"][0]
    assert vicon_row[1]


def test_vicon_missing_for_good_before_arming_refuses_the_flight(monkeypatch):
    miss_vicon(monkeypatch, lambda n: n >= 3)
    r = fly(hover(2.0))
    assert not r.completed and r.outcome == "not flown: a check failed just before arming"
    assert got(r.world, "arm") == []


# --- landings ---------------------------------------------------------------------

def test_an_emergency_landing_is_a_descent_and_not_a_drop():
    def sequence(f):
        f.takeoff(1.0)
        f.wait_for_key(20.0, "Press any key")

    r = fly(sequence, keys="x")
    assert r.safety[0] == (LAND, "a key was pressed")
    assert r.world.land_durations == [pytest.approx(0.97 / 0.45, abs=0.2)]
    took = got(r.world, "emergency_stop")[0] - got(r.world, "land")[0]
    assert 2.5 < took < 4.0, f"motors off {took:.2f} s after the landing began"
    assert_it_was_landed_not_dropped(r.world)


def test_a_landing_asks_the_plan_how_high_the_drone_is_and_not_only_vicon():
    """The hat has come off and Vicon has it near the floor. A landing that
    believed Vicon alone would take the drone for landed and cut its motors
    at once, 1 m up. It must be flown as a descent from where the drone was
    TOLD to be."""
    r = fly(hover(15.0, 1.0), faults=["hat_falls@5"])
    first = r.safety[0]
    assert first[0] == LAND, r.safety              # (the estimate row notices the fall first)
    assert r.world.land_durations and r.world.land_durations[0] > 1.8, r.world.land_durations


def test_a_landing_without_vicon_that_ends_in_the_air_is_recorded_as_that():
    """Positions are withheld at 1 m (the Vicon drill, higher up). The drone
    lands on its own idea of where it is. Here that idea is made to read low
    quickly, so the landing's time is up with the drone still in the air.
    Nothing can be done about that without Vicon. What must be right is the
    record: the reason says how high it was, and nothing calls the flight
    completed."""
    def sequence(f):
        f.takeoff(1.0)
        f.hold(3.0, label="hover")
        f.withhold_positions()
        f.wait(12.0, "positions_withheld")

    drifting = sim.World(sim.SimParams(dead_reckoning_drift=(0.25, -0.15, -0.10)))
    r = fly(sequence, world=drifting)
    assert not r.completed and r.safety[0][0] == LAND and "no Vicon position" in r.safety[0][1]
    height, sink = r.world.motor_stops[-1]
    print(f"(landing without Vicon from 1 m: motors stopped {height:.2f} m up, "
          f"sinking at {sink:.2f} m/s; safety actions: {r.safety})")
    assert [action for action, _ in r.safety] == [LAND, KILL]
    assert r.world.land_durations == [pytest.approx(0.97 / 0.45, abs=0.2)]   # one descent only
    assert height > 0.3, "the drift set here should leave the drone in the air"
    assert "with Vicon still seeing the drone" in r.safety[1][1], r.safety


def test_a_drone_that_ignores_the_landing_is_reported_and_never_counted_as_landed():
    """Nothing can bring down a drone that takes no notice of "land" except
    cutting its motors. What must not happen is the run being recorded as a
    completed flight, with the motors stopped 1 m up without a word."""
    r = fly(hover(4.0), faults=["land_ignored@2"])
    assert not r.completed and "completed" not in r.outcome
    reasons = [reason for _, reason in r.safety]
    assert any("Vicon still has the drone" in reason for reason in reasons), reasons
    assert any("still seeing the drone" in reason for reason in reasons), reasons
    assert not r.world.thrusting
    # The only motor-off command is the monitor's own, as part of its cut
    # (recorded times are rounded, hence the 50 ms). The script's would have
    # come a second earlier.
    stops = got(r.world, "stop")
    assert not stops or stops[0] > times(r, KILL)[0] - 0.05, \
        "the script's own motor-off went out while the drone was still up"


def test_the_monitor_ends_a_landing_the_script_never_finishes():
    """The script starts a normal landing and then hangs. The monitor's own
    clock cuts the motors a little after the landing should be over."""
    def sequence(f):
        f.takeoff(0.5)
        f.hold(1.0)
        if f.link.interactive:
            f.link.land(f.ground_z, 2.0)
            time.sleep(6.0)                  # (a plain sleep: the script is stuck)

    r = fly(sequence, expect_error=True)
    took = got(r.world, "emergency_stop")[0] - got(r.world, "land")[0]
    assert 3.0 < took < 4.5, f"motors off {took:.2f} s after the landing began"
    assert_it_was_landed_not_dropped(r.world)


# --- the drone not doing what it was told -------------------------------------------

def test_a_script_that_hangs_in_mid_air_is_noticed_and_the_drone_landed():
    def sequence(f):
        f.takeoff(0.5)
        f.hold(1.0)
        if f.link.interactive:
            time.sleep(8.0)                  # stuck, with the drone hovering

    r = fly(sequence, expect_error=True)
    assert r.safety and r.safety[0][0] == LAND and "script has been stuck" in r.safety[0][1]
    assert_the_laptop_landed_it(r)
    assert_it_was_landed_not_dropped(r.world)


def test_a_drone_that_does_not_go_where_it_is_told_is_landed():
    """Vicon and the drone agree with each other; only the plan shows that the
    drone is not where it was sent."""
    def sequence(f):
        f.takeoff(1.0)
        f.hold(1.0)
        f.move_to(x=0.9, speed=0.5)
        f.hold(5.0)

    world = sim.World()
    world.ignore_go_to = True
    r = fly(sequence, world=world)
    assert not r.completed and r.safety[0][0] == LAND
    assert "from where it was told to be" in r.safety[0][1], r.safety
    assert r.session.bridge.withhold            # landed without Vicon


def test_taking_off_is_checked_once_more_when_the_climb_should_be_over(monkeypatch):
    """Flight.takeoff() asks the link whether the drone is really up there. Two
    things are checked: that it asks, and that the answer can end the flight."""
    asked = []
    real = flight.LiveLink.confirm_airborne
    monkeypatch.setattr(flight.LiveLink, "confirm_airborne",
                        lambda self, height: asked.append(height) or real(self, height))

    def sequence(f):
        f.takeoff(0.5)
        if f.link.interactive:
            f.link.confirm_airborne(2.5)     # "it should be at 2.5 m": it is not

    r = fly(sequence)
    assert asked[0] == 0.5
    action, reason = r.safety[0]
    assert action == KILL and reason.startswith("no lift-off: at 0.")
    assert reason.endswith("after taking off to 2.50 m"), reason
    assert_the_laptop_cut_the_motors(r)


# --- Ctrl-C, kill, a closed terminal ----------------------------------------------

def send_after_takeoff(world, seconds, name):
    world.after_takeoff(seconds, lambda w: os.kill(os.getpid(), getattr(signal, name)))


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGQUIT"])
def test_being_told_to_stop_lands_the_drone(name):
    world = sim.World()
    send_after_takeoff(world, 3.0, name)
    r = fly(hover(), world=world)
    assert r.safety[0] == (LAND, f"the program was told to stop ({name})")
    assert_the_laptop_landed_it(r)
    assert_it_was_landed_not_dropped(world)


def test_ctrl_c_early_in_a_take_off_lands_without_a_false_alarm():
    """0.7 s into a take-off the drone has barely left the floor. The landing
    replaces the take-off, so the take-off check must stop too: it used to cut
    the motors and blame Vicon ("no lift-off seen ... hat on it?")."""
    world = sim.World()
    send_after_takeoff(world, 0.7, "SIGINT")
    r = fly(hover(), world=world)
    assert r.safety[0] == (LAND, "Ctrl-C (once)")
    assert not any("lift-off" in reason for _, reason in r.safety), r.safety
    assert_down_and_off(world)


def test_ctrl_c_in_the_middle_of_a_command_does_not_undo_the_landing(monkeypatch):
    """The signal arrives while the main thread is sending "go to" with the
    monitor's lock held. The landing must come AFTER that command, or the
    command would cancel it and the drone would fly on."""
    real = sim.SimCrazyflie.send_packet
    state = {"sent": False}

    def send_packet(self, pk, *args, **kwargs):
        if (not state["sent"] and pk.port == CRTPPort.SETPOINT_HL
                and pk.data[0] == HighLevelCommander.COMMAND_GO_TO_2
                and threading.current_thread() is threading.main_thread()):
            state["sent"] = True
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.1)                      # the monitor looks five times meanwhile
        return real(self, pk, *args, **kwargs)

    monkeypatch.setattr(sim.SimCrazyflie, "send_packet", send_packet)

    def sequence(f):
        f.takeoff(1.0)
        f.hold(1.0)
        f.move_to(x=0.6)
        f.hold(5.0)

    r = fly(sequence)
    assert state["sent"], "the test never reached a go-to command"
    names = [name for _, _, name in r.world.received]
    assert "go_to" in names and "land" in names
    assert names.index("land") > names.index("go_to"), names
    assert "go_to" not in names[names.index("land"):], "a go-to was sent after the landing"
    assert r.safety[0] == (LAND, "Ctrl-C (once)")
    assert_it_was_landed_not_dropped(r.world)


def test_a_key_pressed_while_a_command_is_going_out_waits_for_it(monkeypatch):
    """The keyboard thread asks for a landing between the command gate and
    the command itself. It has to wait for the lock: first the command, then
    the landing. (Without the lock the landing went first and was undone.)"""
    real_gate = flight.LiveLink._gate
    state = {"thread": None}

    def gate(self, *phases):
        real_gate(self, *phases)
        if phases == ("flying",) and state["thread"] is None and self._told is not None \
                and not self._told.linear and self._takeoff_t is not None \
                and time.monotonic() - self._takeoff_t > 3.0:
            state["thread"] = threading.Thread(
                target=self.monitor.request, args=(LAND, "a key was pressed"), daemon=True)
            state["thread"].start()
            state["thread"].join(0.15)           # it cannot finish: the lock is held here
            state["waited"] = state["thread"].is_alive()

    monkeypatch.setattr(flight.LiveLink, "_gate", gate)

    def sequence(f):
        f.takeoff(1.0)
        f.hold(1.5)
        f.move_to(x=0.6)
        f.hold(5.0)

    r = fly(sequence)
    assert state["thread"] is not None and state["waited"], "the landing did not wait"
    names = [name for _, _, name in r.world.received]
    assert names.index("land") > names.index("go_to"), names
    assert r.safety[0] == (LAND, "a key was pressed")
    assert_it_was_landed_not_dropped(r.world)


# --- the keyboard ----------------------------------------------------------------

def pretend_terminal(monkeypatch):
    import pty
    master, slave = pty.openpty()

    class Terminal:
        def fileno(self):
            return slave

        def isatty(self):
            return True

    monkeypatch.setattr(flight.sys, "stdin", Terminal())
    return master, slave


def test_the_control_keys_a_terminal_swallows_arrive_as_keys_too(monkeypatch):
    """Ctrl-V, Ctrl-O and Ctrl-T never reached the program, and Ctrl-\\ ended it
    where it stood. "Any key lands" has to include them."""
    master, slave = pretend_terminal(monkeypatch)
    pressed = []
    keys = flight.Keys()
    keys.on_abort = lambda action, reason: pressed.append(action)
    keys.start()
    try:
        for byte in (b"\x16", b"x", b"\x0f", b"\x1c", b"\x14", b"\r", b"\t"):
            os.write(master, byte)               # Ctrl-V, x, Ctrl-O, Ctrl-\\, Ctrl-T, Enter, Tab
            time.sleep(0.15)
        assert pressed == [LAND] * 7, pressed
    finally:
        keys.stop()
        os.close(master)
        os.close(slave)


def test_a_terminal_that_goes_away_lands_once_and_the_keyboard_thread_stops(monkeypatch):
    master, slave = pretend_terminal(monkeypatch)
    pressed = []
    keys = flight.Keys()
    keys.on_abort = lambda action, reason: pressed.append((action, reason))
    keys.start()
    os.close(master)                             # the window is closed
    time.sleep(0.6)
    assert pressed == [(LAND, "the keyboard has gone (terminal closed)")], pressed[:3]
    assert not keys._thread.is_alive() and not keys.available
    keys.stop()                                  # must not raise on the dead terminal
    os.close(slave)


def test_a_land_key_during_jog_ends_the_whole_flight():
    """With steps planned after the jog, a land key used to end only the jog:
    the drone then flew the next move. The key means land."""
    def sequence(f):
        f.takeoff(1.0)
        f.hold(1.0)
        f.jog(max_s=30.0)
        f.move_to(x=0.8)
        f.hold(5.0, label="after_the_jog")

    r = fly(sequence, keys="up,land")
    assert r.completed and not r.safety              # a normal landing, on the person's key
    kinds = list(r.events.kind)
    assert "move" not in kinds[kinds.index("jog_step"):]
    assert "after_the_jog" not in list(r.events.label)
    assert_it_was_landed_not_dropped(r.world)
    assert r.world.p[0] == pytest.approx(0.1, abs=0.05)   # one jog step, and no further
