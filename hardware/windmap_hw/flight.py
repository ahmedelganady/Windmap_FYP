"""Flying: the only module in this package that arms the drone or moves it.

    flight.takeoff(1.0)
    flight.hold(45, label="heading_0")
    flight.move_to(yaw_deg=90)
    flight.line_to(x=1.5, y=0.0, speed=0.5, label="pass")
    flight.land()

A `Flight` turns steps like these into commands. It checks every step against
the flight box before sending anything, and writes each step, with its start
and end time, to events.csv so the analysis knows what happened when.

The same Flight runs on three kinds of "link":
    PreviewLink   nothing is sent; adds up the time and checks the box (--plan)
    LiveLink      a real drone, a CrazySim one, or the simulated one (--dry-run)
    sim.OfflineLink   simulated time, as fast as the computer goes (tests)

All motion uses the firmware's onboard "high-level commander": the laptop says
"go there in 3 s" once and the drone flies the path itself. Nothing has to be
streamed, so a radio hiccup does not disturb the flight. The price is that the
drone would also carry on if the laptop died. That is what the dead-man switch
below is for.

Rules LiveLink keeps to (each one closes a hole a review found):
  * every command to the drone goes through one gate, which refuses it once
    the safety monitor has acted. A late "go there" can never undo a landing;
  * from the moment of arming, any key and any fault cuts the motors;
  * ages and deadlines use the laptop's steady clock (time.monotonic), which
    never jumps; the date-and-time clock is only used to stamp the records;
  * Ctrl-C and the other signals do nothing by themselves: they leave a note
    that the safety monitor's own thread acts on (see _on_signal);
  * the safety monitor only takes Vicon's position for the drone's while it
    moves as a drone can (see _believed).
"""
import math
import os
import queue
import select
import signal
import sys
import threading
import time
from collections import deque

from . import drone as drone_tools
from .safety import (KILL, LAND, SafetyMonitor, Snapshot, angle_between,
                     follow_allowance)

SMOOTH_PEAK = 2.1875      # a smooth move's top speed is this times its average speed
EST_MM = ["stateEstimateZ.x", "stateEstimateZ.y", "stateEstimateZ.z"]
# Jog keys: (forward, left, up) in units of one step.
JOG_KEYS = {"up": (1, 0, 0), "down": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0),
            "w": (0, 0, 1), "s": (0, 0, -1)}
KEY_HELP = ("arrow keys = 10 cm forward / back / left / right     w, s = up, down\n"
            "    k = MOTORS OFF     any other key = land")


class PlanError(ValueError):
    """A step asks for something outside the flight box or the limits."""


class FlightAborted(RuntimeError):
    """The flight was ended early. The message says why."""


class FlightOver(Exception):
    """The person ended the flight with the land key during a jog. The drone
    has landed the normal way; whatever the plan had after the jog is not flown."""


# =============================================================================
# Keyboard: single key presses, without waiting for Enter
# =============================================================================

class Keys:
    """Reads the keyboard on its own thread.

    Every key ends the flight: `k` cuts the motors, anything else lands. The
    only exception is during manual jog, when the jog keys move the drone.

    `scripted` (a list such as ["up", "up", "w", "land"]) replaces the keyboard
    for tests and dry runs; it starts playing when begin() is called.
    """

    def __init__(self, scripted=None, spacing_s=1.8):
        self.scripted = list(scripted) if scripted is not None else None
        self.spacing_s = spacing_s
        # can keys be read at all? (not when the output is piped or in some IDEs)
        self.available = self.scripted is not None or sys.stdin.isatty()
        self.on_abort = None              # function(action, reason), set by LiveLink
        self.jogging = False
        self.land_pressed = False         # a non-jog key arrived during jog
        self._jog = queue.Queue()
        self._stop = threading.Event()
        self._begin = threading.Event()
        self._thread = None
        self._terminal = None             # saved terminal settings, to restore

    def start(self):
        if self.scripted is not None:
            self._thread = threading.Thread(target=self._play, daemon=True, name="Keys")
        elif sys.stdin.isatty():
            import termios                # Unix terminals only (macOS, Linux)
            import tty
            fd = sys.stdin.fileno()
            self._terminal = termios.tcgetattr(fd)
            tty.setcbreak(fd)             # keys arrive at once; Ctrl-C still works
            # Ctrl-S would freeze everything this program prints, Ctrl-Z
            # would suspend it in mid-air, Ctrl-\ would end it there, and
            # Ctrl-V, Ctrl-O and Ctrl-T are swallowed by the terminal. Switch
            # all of these off: they then arrive as ordinary keys, and any
            # key lands.
            try:
                settings = termios.tcgetattr(fd)
                settings[0] &= ~(termios.IXON | termios.IXOFF)
                off = bytes([os.fpathconf(fd, "PC_VDISABLE")])
                for name in ("VSUSP", "VDSUSP", "VQUIT", "VLNEXT", "VDISCARD", "VSTATUS"):
                    if hasattr(termios, name):
                        settings[6][getattr(termios, name)] = off
                termios.tcsetattr(fd, termios.TCSANOW, settings)
            except (termios.error, OSError, ValueError):
                pass                      # an unusual terminal: carry on without
            self._thread = threading.Thread(target=self._read, daemon=True, name="Keys")
        if self._thread is not None:
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._begin.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._terminal is not None:
            import termios
            terminal, self._terminal = self._terminal, None
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, terminal)
            except (termios.error, OSError, ValueError):
                pass                      # the terminal has gone: nothing to put back

    def begin(self):
        """Start playing the scripted keys (no effect on a real keyboard)."""
        self._begin.set()

    def _play(self):
        self._begin.wait()
        for key in self.scripted:
            if self._stop.wait(self.spacing_s):
                return
            self._press({"land": " ", "kill": "k"}.get(key, key))

    def _read(self):
        fd = sys.stdin.fileno()
        arrows = {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}
        while not self._stop.is_set():
            try:
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                byte = os.read(fd, 1)
            except (OSError, ValueError):
                byte = b""
            if byte == b"":
                # The terminal has gone (its window was closed). There is no
                # keyboard left to abort with, so land; and stop reading, or
                # this loop would spin as fast as it can.
                self.available = False
                if self.on_abort:
                    self.on_abort(LAND, "the keyboard has gone (terminal closed)")
                return
            if byte == b"\x1b":                   # an arrow key sends ESC [ A
                rest = b""
                while len(rest) < 2 and select.select([fd], [], [], 0.05)[0]:
                    rest += os.read(fd, 1)
                key = arrows.get(rest[1:2], "esc") if rest[:1] in (b"[", b"O") else "esc"
            else:
                key = byte.decode(errors="replace").lower()
            self._press(key)

    def _press(self, key):
        if key == "k":
            if self.on_abort:
                self.on_abort(KILL, "the k key")
        elif self.jogging and key in JOG_KEYS:
            self._jog.put(key)
        elif self.jogging:
            self.land_pressed = True              # jog ends; the script then lands
        elif self.on_abort:
            self.on_abort(LAND, "a key was pressed")

    def next_jog(self, timeout=0.1):
        """The next jog key, or None if none arrives in time."""
        try:
            return self._jog.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush_jog(self):
        """Forget jog keys pressed while the drone was still moving."""
        while not self._jog.empty():
            self._jog.get_nowait()


# =============================================================================
# The dead-man switch
# =============================================================================

class DeadMan:
    """Tells the drone "the laptop is alive and watching" ten times a second.

    The firmware has an emergency-stop watchdog: once it has received one such
    message it cuts the motors if the next does not come within 1 second. So if
    this script crashes, the laptop sleeps or the radio dies, the motors stop.

    `ok` is asked before every message. LiveLink passes "is the safety monitor
    still looking?", so a monitor that has died or hung also stops the motors:
    the message means "somebody is watching", not just "the program exists".

    Side effect (firmware 2026.08, read from its source): the watchdog cannot be
    switched off again. When the script ends, the drone goes to its "locked"
    state and must be power-cycled before the next run.
    """

    def __init__(self, cf, ok=None, period_s=0.1):
        self.cf, self.period_s = cf, period_s
        self.ok = ok or (lambda: True)
        self.sent = 0
        self.held_back = 0                # messages not sent because ok() said no
        self.started = False              # True for good once start() was called
        self._stop = threading.Event()
        self._thread = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        """Begin sending. Returns True once a message has gone out since this
        call, False if none has after 1 s (then do not arm)."""
        before = self.sent
        if self._thread is not None and self._stop.is_set():
            self._thread.join(timeout=1.0)        # one that was stopped: let it finish
        if not self.running:
            self._stop.clear()
            self.started = True
            self._thread = threading.Thread(target=self._run, name="DeadMan", daemon=True)
            self._thread.start()
        deadline = time.monotonic() + 1.0
        while self.sent == before and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.sent > before and self.running

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            try:
                if self.ok():
                    self.cf.supervisor.send_emergency_stop_watchdog()
                    self.sent += 1
                else:
                    self.held_back += 1
            except Exception:
                pass                      # a message that failed is a message missed:
            self._stop.wait(self.period_s)    # the drone decides what that means


class Told:
    """One commanded move: where the drone was told to be at each moment.

    The firmware flies a smooth move as a fixed curve from rest to rest (a
    7th-order polynomial), and a line_to at constant speed. The laptop can
    therefore work out the same curve, and compare it with where Vicon sees
    the drone. That comparison is the only check on Vicon that Vicon itself
    cannot fool.
    """

    def __init__(self, t0, duration, start, end, linear=False):
        self.t0, self.duration = t0, max(duration, 1e-3)
        self.start, self.end, self.linear = tuple(start), tuple(end), linear

    def at(self, t):
        """(position, speed) the drone should have at time t (steady clock)."""
        tau = min(max((t - self.t0) / self.duration, 0.0), 1.0)
        if self.linear:
            share, rate = tau, (1.0 if tau < 1.0 else 0.0)
        else:
            share = tau ** 4 * (35 - 84 * tau + 70 * tau ** 2 - 20 * tau ** 3)
            rate = 140 * tau ** 3 * (1 - tau) ** 3      # peaks at SMOOTH_PEAK
        position = tuple(a + share * (b - a) for a, b in zip(self.start, self.end))
        return position, rate * math.dist(self.start, self.end) / self.duration

    def finished(self, t):
        return t >= self.t0 + self.duration


# =============================================================================
# Links: what a Flight talks to
# =============================================================================

class PreviewLink:
    """Sends nothing. Lets a flight plan be walked through to check it against
    the flight box and to add up how long it takes."""
    interactive = False

    def __init__(self, start=((0.0, 0.0, 0.03), 0.0)):
        self._start, self.t = start, 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def position(self):
        return self._start

    def arm(self): pass
    def disarm(self): pass
    def takeoff(self, height, duration): pass
    def land(self, height, duration): pass
    def go_to(self, x, y, z, yaw_rad, duration, linear=False): pass
    def stop(self): pass
    def confirm_airborne(self, height): pass
    def stop_deadman(self): pass
    def withhold_positions(self): pass


class LiveLink:
    """A drone that is really there: on the radio, in CrazySim, or simulated.

    cf      the cflib Crazyflie object
    log     a running CfLogger with the "flight" preset (the monitor reads it)
    vicon   a ViconReader, or None when the drone positions itself (CrazySim)
    bridge  the running ViconBridge, or None
    """
    interactive = True

    def __init__(self, cf, log, vicon, bridge, limits, box, events, keys=None):
        self.cf, self.log, self.vicon, self.bridge = cf, log, vicon, bridge
        self.limits, self.events, self.keys = limits, events, keys
        fence = None
        if box is not None:               # the box, capped at the height limit; the
            from .arena import Box        # floor is not a wall, so the bottom is open
            fence = Box(box.x, box.y, (-1.0, min(box.z[1], limits.max_height_m)))
        self.fence = fence
        self.monitor = SafetyMonitor(self.snapshot, self._emergency_land, self._kill,
                                     limits, fence, on_event=events.add,
                                     on_blind=self._fly_blind)
        self.deadman = DeadMan(cf, ok=lambda: self.monitor.alive)
        self.ground_z = 0.0
        self._told = None                 # the move the drone was last told to make
        self._climb = None                # the take-off under way, for the climb check
        self._told_speeds = deque()       # (time, commanded speed) of the last second
        self._off_plan_since = None       # since when Vicon has it away from the plan
        self._rise_seen = 0.0             # the most Vicon has seen it rise in this take-off
        self._takeoff_t = None            # steady-clock time of the take-off
        self._checkin = None              # when the script last showed it is alive
        self._battery_low_since = None
        self._anchor = None               # (time, position): start of a 0.1 s stretch
        self._stretches = deque(maxlen=2) # velocity over each of the last two stretches
        self._still = None                # (Vicon position, since when it has not changed)
        self._seen_last = None            # (Vicon position, when): the last one looked at
        self._doubt_since = None          # since when Vicon's position is not believed
        self._agree_since = None          # ...and since when it has agreed with the drone's
        self._floor_since = None          # since when Vicon has it on the floor in flight
        self._old_handlers = {}
        self._interrupts = 0
        if keys is not None:
            keys.on_abort = self.monitor.request

    # --- start / stop ---------------------------------------------------------
    def open(self):
        self.monitor.start()
        # Ctrl-C, a closed terminal window (SIGHUP), `kill` (SIGTERM) and
        # Ctrl-\ (SIGQUIT) all land the drone instead of ending the program
        # in mid-air.
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"):
                number = getattr(signal, name, None)
                if number is not None:
                    self._old_handlers[number] = signal.signal(number, self._on_signal)
        return self

    def close(self):
        """End of the run. If the drone was armed at any point, its motors are
        commanded off once more, and the dead-man messages stop, so it locks."""
        for number, old in self._old_handlers.items():
            signal.signal(number, old)
        self._old_handlers = {}
        if self.deadman.started:
            self._motors_off()
        self.monitor.stop()
        self.deadman.stop()

    def _on_signal(self, number, _frame):
        """Runs in the middle of whatever the main thread was doing, so it
        does nothing itself: it leaves a note for the safety monitor, whose
        own thread acts on it within 20 ms (see SafetyMonitor.ask)."""
        on_ground = self.monitor.watching == "ground"
        if number == signal.SIGINT:
            self._interrupts += 1
            action = LAND if self._interrupts == 1 else KILL
            reason = f"Ctrl-C ({'once' if action == LAND else 'twice'})"
        else:
            action, reason = LAND, f"the program was told to stop ({signal.Signals(number).name})"
        self.monitor.ask(action, reason)
        if on_ground:                     # nothing is flying: end the script the usual way
            raise KeyboardInterrupt

    def say(self, text):
        """Print, without ever making the caller wait for the terminal."""
        self.monitor.reporter.say(text)

    # --- what the Flight calls -------------------------------------------------
    def now(self):
        return time.time()                # (the clock the records are stamped with)

    def sleep(self, seconds):
        """Wait, but stop waiting the moment the safety monitor has acted."""
        end = time.monotonic() + seconds
        while True:
            self._checkin = time.monotonic()
            self._raise_if_tripped()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.02, remaining))

    def _raise_if_tripped(self):
        if self.monitor.tripped is not None:
            action, reason = self.monitor.cause
            raise FlightAborted(f"{action}: {reason}")
        if not drone_tools.is_connected(self.cf):
            raise FlightAborted("the radio link to the drone is gone")
        if not self.monitor.alive:
            raise FlightAborted("the safety monitor has stopped looking, so the dead-man "
                                "switch is letting the drone cut its motors")

    def _gate(self, *phases):
        """The one gate every command passes, with the monitor's lock held:
        nothing is sent once the monitor has acted, or at the wrong moment.
        (Holding the lock means the monitor cannot act between this check and
        the command going out.)"""
        self._raise_if_tripped()
        if self.monitor.watching not in phases:
            raise FlightAborted(f"command not sent: the drone is '{self.monitor.watching}', "
                                f"and this needs {' or '.join(phases)}")
        self._checkin = time.monotonic()

    def position(self):
        """((x, y, z), heading in degrees) from Vicon, else the drone's estimate.

        On the ground this is the middle value of a quarter of a second of
        Vicon samples, so that one bad frame cannot set the floor height."""
        if self.vicon is not None:
            if self.monitor.watching == "ground":
                return self._settled_position()
            sample = self._good_sample(checked=True)
            if sample is not None:
                return sample.pos, sample.rpy_deg[2]
        latest = self.log.latest
        if not all(name in latest for name in EST_MM + ["stateEstimate.yaw"]):
            raise FlightAborted("No position: neither Vicon nor the drone's estimate.")
        return tuple(latest[n] / 1000.0 for n in EST_MM), latest["stateEstimate.yaw"]

    def _settled_position(self):
        samples, end = [], time.monotonic() + 0.25
        while time.monotonic() < end:
            sample = self._good_sample(checked=True)
            if sample is not None and (not samples or sample.seq != samples[-1].seq):
                samples.append(sample)
            time.sleep(0.005)
        if len(samples) < 5:
            raise FlightAborted("No steady Vicon position for the drone on the floor.")
        axes = [sorted(sample.pos[i] for sample in samples) for i in range(3)]
        spread = max(axis[-1] - axis[0] for axis in axes)
        if spread > 0.05:
            raise FlightAborted(f"Vicon's position for the drone moved {100 * spread:.0f} cm "
                                "in a quarter of a second while it should be still.")
        middle = len(samples) // 2
        return tuple(axis[middle] for axis in axes), samples[-1].rpy_deg[2]

    def arm(self):
        """Start the dead-man switch, then arm. On the Brushless, arming spins
        the propellers slowly. Raises FlightAborted if the drone refuses.

        From the arming request on, the monitor is in its "armed" state: any
        key, Ctrl-C or fault cuts the motors."""
        floor = self.position()[0][2]
        with self.monitor.lock:
            self._gate("ground")
            self.ground_z = floor
            if not self.deadman.start():
                self.deadman.stop()
                raise FlightAborted("The dead-man switch did not start, so the drone "
                                    "was not armed.")
            self.monitor.may_be_armed = True
            self.monitor.phase("armed")
            self.cf.supervisor.send_arming_request(True)
        self.events.add("phase", "armed")
        deadline = time.monotonic() + 4.0
        flags = ()
        while time.monotonic() < deadline:
            self._raise_if_tripped()
            flags = drone_tools.supervisor_flags(self.log.latest.get("supervisor.info", 0))
            if "can fly" in flags:
                self.events.add("armed")
                return
            time.sleep(0.05)
        self.monitor.request(KILL, "the drone did not become ready to fly within 4 s "
                                   "of the arming request")
        raise FlightAborted("The drone did not become ready to fly within 4 s of the "
                            f"arming request. It reports: {', '.join(flags) or 'nothing'}. "
                            "'locked' means it needs a power-cycle.")

    def disarm(self):
        """Disarm: after a landing, or from idling on the floor."""
        with self.monitor.lock:
            self._gate("landing", "armed")
            self.cf.supervisor.send_arming_request(False)
            self.monitor.phase("ground")
        self._told = self._climb = self._takeoff_t = None
        self.events.add("disarmed")
        self.events.add("phase", "ground")

    def takeoff(self, height, duration):
        (x, y, _), _ = self.position()
        with self.monitor.lock:
            self._gate("armed")
            now = time.monotonic()
            self._takeoff_t = now
            self._told = self._climb = Told(now, duration, (x, y, self.ground_z),
                                            (x, y, height))
            self._rise_seen = 0.0
            self.monitor.phase("flying")
            # yaw=None keeps the heading the drone has (the default, 0.0, would turn it)
            self.cf.high_level_commander.takeoff(height, duration, yaw=None)
        self.events.add("phase", "flying")

    def confirm_airborne(self, height):
        """After a take-off: is the drone really up there?"""
        z = self.position()[0][2]
        if z - self.ground_z < 0.5 * (height - self.ground_z):
            self.monitor.request(KILL, f"no lift-off: at {z:.2f} m after taking off "
                                       f"to {height:.2f} m")
            self._raise_if_tripped()

    def land(self, height, duration):
        with self.monitor.lock:
            self._gate("flying")
            now = time.monotonic()
            x, y, z = self._told.at(now)[0]
            self._told = Told(now, duration, (x, y, z), (x, y, height))
            # The monitor cuts the motors a little after the landing should be
            # over, even if this script never gets as far as doing it itself.
            self.monitor.phase("landing", landing_s=duration + 0.5)
            self.cf.high_level_commander.land(height, duration, yaw=None)
        self.events.add("phase", "landing")

    def go_to(self, x, y, z, yaw_rad, duration, linear=False):
        with self.monitor.lock:
            self._gate("flying")
            now = time.monotonic()
            self._told = Told(now, duration, self._told.at(now)[0], (x, y, z), linear)
            self.cf.high_level_commander.go_to(x, y, z, yaw_rad, duration, linear=linear)

    def stop(self):
        """Motors off, the normal way, after a landing. Not while Vicon still
        sees the drone in the air: the flight then ends as "ended early" and
        not as completed, and the safety monitor cuts the motors when the
        landing's time is up (see SafetyMonitor)."""
        with self.monitor.lock:
            self._gate("landing")
            snap = self.monitor.last
            up = snap.height_m if snap is not None else None
            if up is not None and up > self.limits.landed_m:
                self.monitor.request(LAND, "the landing ran its time and Vicon still has "
                                           f"the drone {up:.2f} m up")
                self._raise_if_tripped()
            self.cf.high_level_commander.stop()

    def stop_deadman(self):
        """Failsafe drill: stop telling the drone the laptop is alive. The
        firmware should cut the motors about 1 s later and lock."""
        self.deadman.stop()
        self.events.add("deadman_stopped")
        self.say("\n>> Dead-man messages stopped: the motors should cut in about 1 s.")

    def withhold_positions(self):
        """Failsafe drill: stop sending Vicon positions to the drone, as if
        Vicon had lost it. The safety monitor should land it."""
        if self.bridge is None:
            raise FlightAborted("There is no Vicon bridge to withhold positions from.")
        self.bridge.withhold = True
        self.events.add("positions_withheld")
        self.say("\n>> Positions withheld: the safety monitor should land the drone.")

    def end_now(self, reason):
        """Whatever the drone is doing, get it down and the motors off. Used
        when the script itself fails in mid-air."""
        self.monitor.request(LAND, reason)
        # The longest a landing can take (the slowest descent from the highest
        # point, and the wait after it), and 3 s more.
        limits = self.limits
        timeout = ((limits.max_height_m + limits.kill_margin_m)
                   / min(limits.land_speed_ms, limits.emergency_land_speed_ms)
                   + limits.landing_extra_s + 3.0)
        if not self.monitor.wait_ground(timeout):
            self.monitor.request(KILL, "the landing did not finish in time")

    # --- the actions the safety monitor can take ---------------------------------
    # (These run on the monitor's or the keyboard's thread. They never print.)
    def _emergency_land(self, reason):
        """Fly straight down on the drone's own estimate. Returns the seconds
        the descent takes (the monitor cuts the motors after that), or 0 if
        the drone is not in the air (the monitor then cuts them at once)."""
        now = time.monotonic()
        heights = []
        snap = self.monitor.last
        if snap is not None and snap.position is not None:
            heights.append(snap.position[2] - self.ground_z)
        if self._told is not None:                # Vicon may be the thing that is wrong:
            heights.append(self._told.at(now)[0][2] - self.ground_z)   # also ask the plan
        height = max(heights) if heights else self.limits.max_height_m
        if height < 0.05:
            return 0
        height = min(height, self.limits.max_height_m + self.limits.kill_margin_m)
        duration = max(1.0, height / self.limits.emergency_land_speed_ms)
        self._climb = None                # a take-off is over once a landing replaces it
        if self._told is not None:
            x, y, z = self._told.at(now)[0]
            self._told = Told(now, duration, (x, y, z), (x, y, self.ground_z))
        self.cf.high_level_commander.land(self.ground_z, duration, yaw=None)
        return duration

    def _fly_blind(self):
        """Vicon cannot be trusted: stop passing its positions on, so that the
        landing is flown on the drone's own sensors."""
        if self.bridge is not None:
            self.bridge.withhold = True

    def _kill(self, reason):
        """Motors off now."""
        self.deadman.stop()               # the drone's own watchdog then runs out too
        self._motors_off()

    def _motors_off(self):
        """Several independent ways, each tried even if the one before failed."""
        cf = self.cf
        for send in (lambda: cf.supervisor.send_emergency_stop(),         # latches until
                     lambda: cf.high_level_commander.stop(),              # power-cycle
                     lambda: cf.supervisor.send_arming_request(False),
                     lambda: cf.supervisor.send_emergency_stop()):        # twice: packets
            try:                                                          # get lost
                send()
            except Exception:
                pass

    # --- what the safety monitor sees -------------------------------------------
    def _good_sample(self, checked=False):
        """The newest Vicon sample, if it is tracked and fresh. With
        checked=True, the newest one that also passed the bridge's glitch test."""
        if self.vicon is None:
            return None
        sample = (self.bridge.good if checked and self.bridge is not None
                  else self.vicon.latest())
        if sample is None or not sample.valid or sample.age() > 0.1:
            return None
        return sample

    def snapshot(self):
        now = time.monotonic()
        latest = self.log.latest
        snap = Snapshot(uses_vicon=self.vicon is not None)
        snap.telemetry_age_s = self.log.age()
        watched = EST_MM + ["stateEstimate.roll", "stateEstimate.pitch",
                            "stateEstimate.yaw", "pm.vbat"]
        for name in watched:
            if name in latest and not math.isfinite(latest[name]):
                snap.nonsense = f"{name} = {latest[name]}"
                return snap               # nothing below can be trusted either
        if all(name in latest for name in EST_MM):
            snap.estimate = tuple(latest[name] / 1000.0 for name in EST_MM)
        snap.flags = tuple(drone_tools.supervisor_flags(latest.get("supervisor.info", 0)))
        own_tilt = None
        if "stateEstimate.roll" in latest and "stateEstimate.pitch" in latest:
            own_tilt = _tilt_deg(latest["stateEstimate.roll"], latest["stateEstimate.pitch"])
        raw = self._good_sample()
        # Has Vicon's answer stopped changing? A real drone never gives
        # exactly the same numbers twice; a stuck stream does.
        if raw is None:
            self._still = None
        else:
            if self._still is None or raw.pos != self._still[0]:
                self._still = (raw.pos, now)
            snap.vicon_frozen_s = now - self._still[1]
        sample = raw if self._believed(raw, snap.estimate, snap) else None
        if sample is not None:
            snap.position, snap.from_vicon = sample.pos, True
            snap.height_m = sample.pos[2] - self.ground_z
            roll, pitch, yaw = sample.rpy_deg
            # Both Vicon and the drone must agree it is tilted: one bad reading
            # from either must not cut the motors.
            seen_tilt = _tilt_deg(roll, pitch)
            snap.tilt_deg = seen_tilt if own_tilt is None else min(seen_tilt, own_tilt)
            if "stateEstimate.yaw" in latest:
                snap.yaw_error_deg = angle_between(latest["stateEstimate.yaw"], yaw)
            snap.speed_ms = self._sustained_speed(sample)
            self._compare_with_plan(snap, sample, now)
        else:
            snap.position = snap.estimate
            snap.tilt_deg = own_tilt
            self._anchor = self._off_plan_since = self._floor_since = None
            self._stretches.clear()
        if self.bridge is not None and self.bridge.last_sent_mono is not None:
            snap.position_age_s = now - self.bridge.last_sent_mono
        if "pm.vbat" in latest:
            snap.battery_v = latest["pm.vbat"]
            if snap.battery_v < self.limits.low_battery_v:
                self._battery_low_since = self._battery_low_since or now
                snap.battery_low_s = now - self._battery_low_since
            else:
                self._battery_low_since = None
        if self._takeoff_t is not None:
            snap.flight_s = now - self._takeoff_t
        if self._checkin is not None and self.monitor.watching == "flying":
            snap.script_silent_s = now - self._checkin
        return snap

    def _believed(self, sample, estimate, snap):
        """May the safety monitor take this Vicon sample for the drone's position?

        A real drone cannot jump. So the monitor stops believing Vicon, and
        goes by the drone's own estimate, when Vicon's position
          * jumps: it is further from the last one than a drone could have
            flown in the time between; or
          * comes back, after more than 0.1 s in which the monitor saw none,
            somewhere other than where the drone believes it is.
        Vicon is believed again once it has agreed with the drone's estimate
        (to estimate_error_m) for half a second. Without this, a few wild
        frames far outside the flight box cut the motors of a drone that was
        flying well.

        A pause alone is not a reason for doubt: a laptop that stalls for a
        moment, or a WiFi hiccup, leaves Vicon where the drone believes it is.
        (Doubting every pause refused take-offs and, twice in a row, landed a
        good flight without Vicon.)

        (The bridge has its own, stricter test for what is SENT to the drone.
        This one has to keep working when nothing is being sent, as in a
        landing without Vicon.)"""
        if sample is None:
            return False
        t = sample.t_mono if sample.t_mono is not None else time.monotonic()
        last = self._seen_last
        self._seen_last = (sample.pos, t)
        agrees = (estimate is None
                  or math.dist(sample.pos, estimate) <= self.limits.estimate_error_m)
        unseen = last is None or t - last[1] > 0.1
        jumped = (last is not None and math.dist(sample.pos, last[0])
                  > 0.15 + self.limits.max_speed_ms * max(t - last[1], 0.0))
        if jumped or (unseen and not agrees):
            self._doubt_since = self._doubt_since or t
            self._agree_since = None
        if self._doubt_since is not None:
            self._agree_since = (self._agree_since or t) if agrees else None
            if (self._agree_since is not None
                    and t - self._agree_since >= self.limits.vicon_believe_s):
                self._doubt_since = self._agree_since = None
        if self._doubt_since is not None:
            snap.vicon_doubted_s = t - self._doubt_since
        return self._doubt_since is None

    def _sustained_speed(self, sample):
        """Speed from Vicon, over stretches of 0.1 s (see sustained_speed)."""
        t = sample.t_mono if sample.t_mono is not None else sample.t_host
        if self._anchor is None:
            self._anchor = (t, sample.pos)
        elif t - self._anchor[0] >= 0.1:
            gap = t - self._anchor[0]
            self._stretches.append(tuple((a - b) / gap
                                         for a, b in zip(sample.pos, self._anchor[1])))
            self._anchor = (t, sample.pos)
        return sustained_speed(self._stretches)

    def _compare_with_plan(self, snap, sample, now):
        """Is Vicon seeing the drone do what it was told to do?"""
        told = self._told
        if told is None:
            return
        target, speed = told.at(now)
        snap.follow_error_m = math.dist(sample.pos, target)
        # The drone runs behind a moving target and coasts on after it stops,
        # so the allowance uses the fastest commanded speed of the last second.
        self._told_speeds.append((now, speed))
        while now - self._told_speeds[0][0] > 1.0:
            self._told_speeds.popleft()
        snap.commanded_speed_ms = max(v for _, v in self._told_speeds)
        if snap.follow_error_m > follow_allowance(self.limits, snap.commanded_speed_ms):
            self._off_plan_since = self._off_plan_since or now
            snap.follow_bad_s = now - self._off_plan_since
        else:
            self._off_plan_since = None
        climb = self._climb
        if climb is not None:
            # Compared with the order of a moment ago, because the drone runs
            # behind; and with the MOST Vicon has seen it rise, so that one
            # bad frame cannot make a good take-off look like none.
            earlier = now - self.limits.climb_lag_s
            self._rise_seen = max(self._rise_seen, sample.pos[2] - self.ground_z)
            snap.expected_rise_m = climb.at(earlier)[0][2] - self.ground_z
            snap.rise_m = self._rise_seen
            snap.climb_m = climb.end[2] - climb.start[2]
            if climb.finished(earlier):   # from here the checks around it take over
                self._climb = None
        # Later in the flight: is Vicon showing the drone on the floor while it
        # is ordered to fly? "Ordered" is the lower of the order now and the
        # order of a moment ago, so that neither a climb nor a descent in
        # progress counts. (During the take-off itself the check above does
        # this job, with an allowance for the motors spinning up.)
        ordered = min(target[2], told.at(now - self.limits.climb_lag_s)[0][2]) - self.ground_z
        if (self._climb is None and ordered >= self.limits.floor_ordered_m
                and sample.pos[2] - self.ground_z < self.limits.floor_seen_m):
            self._floor_since = self._floor_since or now
            snap.floor_s, snap.ordered_height_m = now - self._floor_since, ordered
        else:
            self._floor_since = None


def sustained_speed(stretches):
    """The speed that the last two stretches (velocity vectors, m/s) agree on:
    the slower of the two, and 0 if they point different ways. None until
    there are two. A Vicon glitch (a jump, or a jump there and back) therefore
    cannot look like speed, and cannot cut the motors."""
    if len(stretches) < 2:
        return None
    first, second = list(stretches)[-2:]
    if sum(a * b for a, b in zip(first, second)) <= 0.0:
        return 0.0
    return min(math.hypot(*first), math.hypot(*second))


def _tilt_deg(roll_deg, pitch_deg):
    """Angle between the drone's up axis and vertical."""
    c = math.cos(math.radians(roll_deg)) * math.cos(math.radians(pitch_deg))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# =============================================================================
# The Flight: steps an experiment is written in
# =============================================================================

class Flight:
    """One flight, as a list of steps. See the top of this file.

    box         the arena's flight box (arena.Box)
    limits      safety.Limits
    events      a recording.EventLog (steps are written to it), or None
    time_scale  multiplies every hold() time; --quick uses it to shorten dry runs
    """

    def __init__(self, link, box, limits, events=None, time_scale=1.0, keys=None,
                 jog_forward_deg=0.0):
        self.link, self.box, self.limits = link, box, limits
        self.events, self.time_scale, self.keys = events, time_scale, keys
        self.jog_forward_deg = jog_forward_deg
        (x, y, z), yaw = link.position()
        self.home = (x, y)                # where it took off from
        self.home_yaw = yaw               # the heading it took off with, degrees
        self.ground_z = z
        self.target = [x, y, z, yaw]      # where the drone has last been told to be
        self.airborne = False
        self.armed_on_ground = False      # armed with the motors idling, not flying
        self.steps = []                   # (kind, label, seconds, target) for --plan
        self.flight_s = 0.0               # planned time in the air so far

    # --- checks ---------------------------------------------------------------
    def _check_point(self, x, y, z, what):
        if self.box is None:
            raise PlanError("No flight box is set. Measure it with experiment E3 and "
                            "type it into windmap_hw/arena.py.")
        margin = self.limits.plan_margin_m - 1e-6      # (1e-6: rounding of 0.1 m steps)
        top = min(self.box.z[1], self.limits.max_height_m) - margin
        inside = (self.box.x[0] + margin <= x <= self.box.x[1] - margin
                  and self.box.y[0] + margin <= y <= self.box.y[1] - margin)
        if not inside or not self.limits.min_height_m - 1e-6 <= z <= top:
            raise PlanError(
                f"{what}: ({x:.2f}, {y:.2f}, {z:.2f}) is not allowed. Planned points must "
                f"be {self.limits.plan_margin_m:g} m inside the flight box x {self.box.x}, y {self.box.y}, "
                f"and between {self.limits.min_height_m:g} and {top:.2f} m high.")

    @staticmethod
    def _number(what, value, low=None, high=None):
        """A value in a plan must be an ordinary number inside its range.
        (A NaN compares False with everything, so it would slip past a plain
        range check and reach the drone.)"""
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise PlanError(f"{what} is {value!r}, which is not a number.") from None
        if not math.isfinite(value):
            raise PlanError(f"{what} is {value}, which is not a usable number.")
        if (low is not None and value < low) or (high is not None and value > high):
            raise PlanError(f"{what} = {value:g} is outside {low:g} to {high:g}.")
        return value

    def _need(self, airborne, what):
        if self.airborne != airborne:
            raise PlanError(f"{what} while the drone is "
                            f"{'flying' if self.airborne else 'on the ground'}.")

    def _run(self, kind, label, seconds, **info):
        """Wait `seconds` while the step happens, and write it to the events."""
        t0 = self.link.now()
        self.steps.append((kind, label, seconds, tuple(self.target)))
        if self.airborne:
            self.flight_s += seconds
        try:
            self.link.sleep(seconds)
        finally:
            if self.events is not None:
                x, y, z, yaw = self.target
                self.events.add(kind, label, t0=t0, t1=self.link.now(), x=round(x, 3),
                                y=round(y, 3), z=round(z, 3), yaw_deg=round(yaw, 1), **info)

    # --- steps ----------------------------------------------------------------
    def takeoff(self, height=1.0, settle_s=2.0):
        """Arm, climb straight up to `height` metres (in Vicon's z) and steady."""
        self._need(False, "takeoff()")
        height = self._number("take-off height", height)
        settle_s = self._number("take-off settle time", settle_s, 0.0, 30.0)
        x, y = self.target[0], self.target[1]
        self._check_point(x, y, height, "take-off")
        duration = max(2.0, (height - self.ground_z) / self.limits.land_speed_ms)
        if not self.armed_on_ground:
            self.link.arm()
        self.armed_on_ground = False
        self.link.takeoff(height, duration)
        self.airborne = True
        self.target[2] = height
        self._run("takeoff", "", duration + settle_s, climb_s=round(duration, 2))
        self.link.confirm_airborne(height)

    def land(self):
        """Descend where it is, then motors off and disarm."""
        if self.armed_on_ground:
            self.disarm_on_ground()
        if not self.airborne:
            return
        duration = max(2.0, (self.target[2] - self.ground_z) / self.limits.land_speed_ms)
        self.link.land(self.ground_z, duration)
        self.target[2] = self.ground_z
        self._run("land", "", duration + 0.5)
        self.link.stop()
        self.link.disarm()
        self.airborne = False

    def move_to(self, x=None, y=None, z=None, yaw_deg=None, speed=0.3, turn_dps=45.0,
                settle_s=1.0, label=""):
        """A smooth move that starts and ends at rest. Give only what changes.
        `speed` is the top speed on the way (m/s), `turn_dps` the top turn rate."""
        self._need(True, "move_to()")
        x0, y0, z0, yaw0 = self.target
        x, y, z = (self._number(f"move_to {name}", old if new is None else new)
                   for name, old, new in (("x", x0, x), ("y", y0, y), ("z", z0, z)))
        yaw = yaw0 if yaw_deg is None else yaw0 + angle_between(
            self._number("move_to yaw_deg", yaw_deg), yaw0)
        turn_dps = self._number("move_to turn_dps", turn_dps, 1.0, self.limits.max_turn_dps)
        settle_s = self._number("move_to settle_s", settle_s, 0.0, 60.0)
        self._check_point(x, y, z, "move_to")
        self._check_speed(speed)
        distance = math.dist((x, y, z), (x0, y0, z0))
        duration = max(1.0, SMOOTH_PEAK * distance / speed,
                       SMOOTH_PEAK * abs(yaw - yaw0) / turn_dps)
        self.link.go_to(x, y, z, math.radians(yaw), duration)
        self.target = [x, y, z, yaw]
        self._run("move", label, duration + settle_s, speed=speed)

    def line_to(self, x, y, speed, label=""):
        """A straight pass at constant speed, at the present height and
        heading. The drone lags behind and coasts on at the end, so follow it
        with a hold()."""
        self._need(True, "line_to()")
        x0, y0, z0, yaw0 = self.target
        x, y = self._number("line_to x", x), self._number("line_to y", y)
        self._check_point(x, y, z0, "line_to")
        self._check_speed(speed)
        distance = math.dist((x, y), (x0, y0))
        if distance < 0.05:
            raise PlanError("line_to: the pass is shorter than 5 cm.")
        duration = distance / speed
        self.link.go_to(x, y, z0, math.radians(yaw0), duration, linear=True)
        self.target = [x, y, z0, yaw0]
        self._run("line", label, duration, speed=speed, x0=round(x0, 3), y0=round(y0, 3))

    def hold(self, seconds, label="", **info):
        """Stay put. `label` names this stretch of data for the analysis."""
        self._need(True, "hold()")
        seconds = self._number("hold seconds", seconds, 0.0, self.limits.max_flight_s)
        self._run("hold", label, seconds * self.time_scale, **info)

    # --- ground tests and failsafe drills (experiment E4) ------------------------
    def arm_on_ground(self):
        """Arm without taking off: the propellers idle on the floor. From here
        any key, and anything the safety monitor finds, cuts the motors."""
        self._need(False, "arm_on_ground()")
        if self.box is None:
            raise PlanError("No flight box is set. Measure it with experiment E3 and "
                            "type it into windmap_hw/arena.py.")
        self.link.arm()
        self.armed_on_ground = True

    def disarm_on_ground(self):
        self.link.disarm()
        self.armed_on_ground = False

    def wait(self, seconds, label=""):
        """Keep going as it is (hovering, or idling on the ground) for `seconds`.
        Unlike hold(), --quick does not shorten this."""
        if not (self.airborne or self.armed_on_ground):
            raise PlanError("wait() needs the drone armed.")
        seconds = self._number("wait seconds", seconds, 0.0, self.limits.max_flight_s)
        self._run("hold" if self.airborne else "ground", label, seconds)

    def wait_for_key(self, seconds, message, label="wait_for_key"):
        """A failsafe drill: wait up to `seconds` for the person to press a key.
        The key ends the flight through the safety monitor, so this only
        returns if NO key came."""
        if self.keys is not None:
            self.keys.begin()             # (starts the scripted keys of a dry run)
        if self.link.interactive:
            self.link.say(f"\n>> {message}  (within {seconds:.0f} s)")
        self.wait(seconds, label)

    def stop_deadman(self):
        """A failsafe drill: stop the dead-man messages (see LiveLink)."""
        self.link.stop_deadman()

    def withhold_positions(self):
        """A failsafe drill: stop sending Vicon positions (see LiveLink)."""
        self.link.withhold_positions()

    def _check_speed(self, speed):
        self._number("speed (m/s)", speed, 0.02, self.limits.max_plan_speed_ms)

    # --- manual jog -------------------------------------------------------------
    def jog(self, step_m=0.10, max_s=60.0):
        """Move the hovering drone by hand from the keyboard until a non-jog key
        is pressed or `max_s` has passed. A non-jog key lands the drone at once
        and ends the flight (nothing after jog() is flown); when the time runs
        out instead, the plan carries on.

        Each key press moves the target 10 cm. The target can never leave the
        flight box (less the usual margin): a press that would is refused. A
        press only counts once the previous step has finished, so holding a key
        down moves the drone at about 0.07 m/s.
        """
        self._need(True, "jog()")
        step_m = self._number("jog step (m)", step_m, 0.02, 0.25)
        max_s = self._number("jog max_s", max_s, 0.0, self.limits.max_flight_s)
        if not self.link.interactive or self.keys is None:
            self._run("jog", "", max_s)           # preview: count the time, nothing else
            return 0
        say = self.link.say                       # (printing that never blocks the flight)
        say("\nJOG  " + KEY_HELP)
        forward = math.radians(self.jog_forward_deg)
        keys, moved = self.keys, 0
        keys.land_pressed, keys.jogging = False, True
        keys.flush_jog()
        keys.begin()
        t_start = self.link.now()
        try:
            while self.link.now() - t_start < max_s and not keys.land_pressed:
                self.link.sleep(0.0)              # lets a safety action end the jog
                key = keys.next_jog(timeout=0.05)
                if key is None:
                    continue
                ahead, left, up = (step_m * k for k in JOG_KEYS[key])
                x0, y0, z0, yaw0 = self.target
                x = x0 + ahead * math.cos(forward) - left * math.sin(forward)
                y = y0 + ahead * math.sin(forward) + left * math.cos(forward)
                try:
                    self._check_point(x, y, z0 + up, "jog")
                except PlanError:
                    say(f"  {key}: refused, that is the edge of the flight box")
                    if self.events is not None:
                        self.events.add("jog_refused", key)
                    continue
                self.link.go_to(x, y, z0 + up, math.radians(yaw0), 1.0)
                self.target = [x, y, z0 + up, yaw0]
                say(f"  {key}: target ({x:.2f}, {y:.2f}, {z0 + up:.2f})")
                self._jog_wait(1.4, key)
                moved += 1
                keys.flush_jog()
        finally:
            keys.jogging = False
            self.flight_s += self.link.now() - t_start
        say("Jog ended: " + ("a key was pressed" if keys.land_pressed else "time is up"))
        if keys.land_pressed:
            # The key means "land", whatever the plan had in mind next: land
            # here and now, and fly none of the steps that would have followed.
            self.land()
            raise FlightOver("a key was pressed during the jog: landed, and the rest of "
                             "the plan (if any) was not flown")
        return moved

    def _jog_wait(self, seconds, key):
        """Like _run(), but a land key ends the wait at once."""
        t0 = self.link.now()
        try:
            while self.link.now() - t0 < seconds and not self.keys.land_pressed:
                self.link.sleep(0.02)
        finally:
            if self.events is not None:
                x, y, z, yaw = self.target
                self.events.add("jog_step", key, t0=t0, t1=self.link.now(), x=round(x, 3),
                                y=round(y, 3), z=round(z, 3), yaw_deg=round(yaw, 1))

    # --- describing a plan --------------------------------------------------------
    def describe(self):
        """The steps taken so far as lines of text (for --plan)."""
        lines, t = [], 0.0
        for kind, label, seconds, (x, y, z, yaw) in self.steps:
            lines.append(f"  {t:6.1f} s  {kind:8s} {seconds:5.1f} s  -> x {x:5.2f}  y {y:5.2f}  "
                         f"z {z:4.2f}  heading {yaw:6.1f}  {label}")
            t += seconds
        lines.append(f"  total {t:.0f} s, of which {self.flight_s:.0f} s in the air")
        return lines


def preview(sequence, box, limits, start=((0.0, 0.0, 0.03), 0.0), time_scale=1.0):
    """Walk through sequence(flight) without sending anything. Returns the
    Flight, whose .describe() and .flight_s tell what the plan would do.
    Raises PlanError if any step is not allowed."""
    flight = Flight(PreviewLink(start), box, limits, time_scale=time_scale)
    sequence(flight)
    flight.land()                         # as Session.fly() does after the sequence
    if flight.flight_s > limits.max_flight_s - 20.0:
        raise PlanError(f"The plan is {flight.flight_s:.0f} s in the air; the limit is "
                        f"{limits.max_flight_s - 20.0:.0f} s (one battery, with a reserve).")
    return flight


# =============================================================================
# Pre-flight checks
# =============================================================================

def preflight(link, room, limits, warmup_s, keys_needed=True, watch_s=3.0, real=False):
    """Look at the drone for a few seconds and decide whether it may be armed.

    Returns a list of (name, passed, detail). Nothing is sent to the drone.
    `real` is True for a flight on hardware: some things a simulated run may
    do without (Vicon, a take-off spot) are then required.
    """
    checks = []

    def check(name, passed, detail):
        checks.append((name, bool(passed), detail))

    box = room.box
    check("flight box", box is not None,
          "set" if box is not None else "not set in arena.py (run E3 first)")
    changed = limits.changed()
    if changed:                               # never a surprise: say so, every time
        check("limits for this run", True, "; ".join(changed))
    if real and (link.vicon is None or link.bridge is None):
        check("Vicon positions to the drone", False,
              "this run was opened without Vicon or without the bridge: not flying")
    if link.keys is not None or keys_needed:
        ready = link.keys is not None and link.keys.available
        check("keyboard", ready or not keys_needed,
              "abort keys ready" if ready else
              "not a terminal: abort keys do not work" + ("" if keys_needed else
                                                          " (allowed in a simulated run)"))

    log, vicon, bridge = link.log, link.vicon, link.bridge
    first = link.snapshot()
    yaw_first = log.latest.get("stateEstimate.yaw")
    invalid_first = vicon.invalid if vicon is not None else 0
    skipped_first = bridge.skipped if bridge is not None else 0
    time.sleep(watch_s)
    snap = link.snapshot()
    # One look can miss Vicon (a frame that came late). Before calling it
    # "not tracked", keep looking for up to a second.
    looked_again = False
    if vicon is not None and not snap.from_vicon:
        deadline = time.monotonic() + 1.0
        while not snap.from_vicon and time.monotonic() < deadline:
            time.sleep(0.05)
            snap = link.snapshot()
        looked_again = snap.from_vicon
    latest = log.latest

    age = log.latest_tick_ms / 1000.0 if log.latest_tick_ms is not None else None
    check("warm-up", age is not None and age >= warmup_s,
          "unknown" if age is None else f"powered on {age:.0f} s ago (needs {warmup_s:.0f} s)")
    check("telemetry", snap.telemetry_age_s is not None and snap.telemetry_age_s < 0.2
          and snap.nonsense is None,
          f"the drone reports {snap.nonsense}" if snap.nonsense is not None else
          "nothing from the drone" if snap.telemetry_age_s is None else
          "arriving" if snap.telemetry_age_s < 0.2 else
          f"part of it stopped {snap.telemetry_age_s:.1f} s ago")
    volts = snap.battery_v
    if volts is None and not real and "pm.vbat" not in log.variables:
        check("battery", True, "this simulated firmware reports no battery voltage")
    else:
        check("battery", volts is not None and volts >= limits.min_battery_v,
              "unknown" if volts is None else
              f"{volts:.2f} V (needs {limits.min_battery_v:.2f} V)")
    bad = [f for f in ("tumbled", "crashed", "locked", "armed") if f in snap.flags]
    check("drone state", "can be armed" in snap.flags and not bad,
          ", ".join(snap.flags) or "no status from the drone")

    if vicon is not None:
        lost = vicon.invalid - invalid_first
        stuck = snap.vicon_frozen_s > limits.vicon_frozen_s
        check("Vicon tracking", snap.from_vicon and lost == 0 and not stuck,
              "the object is not tracked, or its position jumped and has not settled"
              if not snap.from_vicon else
              f"its position has not changed at all for {snap.vicon_frozen_s:.1f} s: "
              "the stream is stuck" if stuck else f"{lost} frames lost in {watch_s:g} s"
              + (" (missing at one look, back at the next)" if looked_again else ""))
        newest = vicon.latest()
        if newest is not None:
            from . import config
            check("Vicon delay", newest.latency <= config.VICON_MAX_LATENCY_S,
                  f"{1000 * newest.latency:.0f} ms, as Vicon reports it "
                  f"(limit {1000 * config.VICON_MAX_LATENCY_S:.0f})")
        if bridge is not None:
            skipped = bridge.skipped - skipped_first
            echo = bridge.echo_error()
            check("positions reach the drone",
                  not bridge.lost and skipped == 0 and echo is not None and echo < 0.05,
                  "bridge stopped" if bridge.lost else
                  f"{skipped} not sent; drone echoes them within "
                  f"{'?' if echo is None else f'{100 * echo:.1f}'} cm")
    if vicon is None and not real:
        # A simulator that positions the drone itself (CrazySim): no Vicon to
        # compare with, so the drone's own estimate is all there is.
        check("position", snap.position is not None,
              "the drone's own estimate (this simulator has no Vicon)"
              if snap.position is not None else "the drone reports no position")
    if vicon is not None or not real:
        if snap.position is not None:
            if vicon is not None and snap.estimate is not None:
                error = math.dist(snap.position, snap.estimate)
                check("position estimate", error < limits.start_error_m,
                      f"{100 * error:.1f} cm from Vicon (limit {100 * limits.start_error_m:g})")
            elif vicon is not None:
                check("position estimate", False, "the drone reports no position")
            if snap.yaw_error_deg is not None:
                check("heading estimate", abs(snap.yaw_error_deg) < limits.start_yaw_error_deg,
                      f"{snap.yaw_error_deg:+.1f} deg from Vicon "
                      f"(limit {limits.start_yaw_error_deg:g})")
            sample = link._good_sample()
            tilt = _tilt_deg(*sample.rpy_deg[:2]) if sample is not None else None
            if vicon is None:
                tilt = snap.tilt_deg              # the drone's own tilt
            moved = (math.dist(snap.position, first.position)
                     if first.position is not None else None)
            still = moved is not None and moved / watch_s < limits.start_speed_ms
            check("level and still",
                  tilt is not None and tilt < limits.start_tilt_deg and still,
                  f"tilt {'?' if tilt is None else f'{tilt:.1f}'} deg, moved "
                  f"{'?' if moved is None else f'{1000 * moved:.0f}'} mm in {watch_s:g} s")
            if box is not None:
                x, y, _ = snap.position
                margin = limits.plan_margin_m
                inside = (box.x[0] + margin <= x <= box.x[1] - margin
                          and box.y[0] + margin <= y <= box.y[1] - margin)
                check("inside the flight box", inside,
                      f"at ({x:.2f}, {y:.2f}), needs {margin:g} m from every side")
            if room.takeoff_spot is not None:
                off = math.dist(snap.position[:2], room.takeoff_spot)
                check("on the take-off spot", off < 0.3, f"{100 * off:.0f} cm away")
            elif real:
                check("on the take-off spot", False,
                      "no take-off spot is set in arena.py (E3 recommends one)")
    if yaw_first is not None and "stateEstimate.yaw" in latest:
        drift = abs(angle_between(latest["stateEstimate.yaw"], yaw_first)) / watch_s
        check("heading steady", drift < limits.max_yaw_drift_dps,
              f"creeping {drift:.2f} deg/s (limit {limits.max_yaw_drift_dps:g}); if high, "
              "power-cycle with the drone left still")
    return checks


def print_checks(checks):
    """Print the pre-flight table. Returns True if every check passed."""
    for name, passed, detail in checks:
        print(f"  [{'ok' if passed else 'NO'}]  {name:26s} {detail}")
    return all(passed for _, passed, _ in checks)
