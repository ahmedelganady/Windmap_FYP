"""The safety limits, and the monitor that watches a flight and ends it.

Two actions exist:

    LAND   the drone flies itself straight down and switches off
    KILL   the motors are cut at once (the drone drops)

The monitor runs on its own thread, about 50 times a second, separate from the
experiment's own code. So a bug or a long wait in an experiment cannot stop it.
What it looks at, and what it does about it, is the table in decide() below.

The firmware does NOT do any of this by itself: with the onboard trajectory
commands this project uses, it keeps flying if the laptop dies, never lands on
a low battery, and does not notice Vicon going away. See README, "Safety".

Two rules the code below keeps to, because breaking either once left a
simulated drone flying with every safety action frozen:
  * act first, report afterwards: the command goes to the drone before
    anything is printed or written to a file;
  * the threads that act never print. Messages go into a queue that a
    separate thread (Reporter) empties, so a stuck or closed terminal cannot
    hold up a landing.
"""
import math
import queue
import threading
import time
from collections import deque, namedtuple
from dataclasses import dataclass

LAND, KILL = "LAND", "KILL"
# What decide() returns. `sure` is True for things the drone itself reports
# (acted on at once); False for things worked out from measurements, which
# must be seen on several looks in a row so one bad sample cannot end a flight.
# `blind` is True when the finding means Vicon itself cannot be trusted: the
# landing is then flown without Vicon positions, on the drone's own estimate.
Finding = namedtuple("Finding", "action reason sure blind", defaults=(False,))


@dataclass(frozen=True)
class Limits:
    """Every number the safety layer uses. Starting values, chosen before any
    flight: tighten them once the first flights have shown what is normal."""
    # --- in flight ---
    vicon_lost_s: float = 0.3         # no position sent to the drone for this long -> LAND
    estimate_error_m: float = 0.3     # drone's own position vs Vicon -> LAND
    yaw_error_deg: float = 20.0       # drone's own heading vs Vicon -> LAND
    kill_margin_m: float = 0.5        # this far outside the flight box -> KILL
    max_tilt_deg: float = 45.0        # -> KILL
    max_speed_ms: float = 4.0         # -> KILL
    low_battery_v: float = 3.5        # below this for low_battery_s -> LAND
    low_battery_s: float = 2.0
    max_flight_s: float = 240.0       # -> LAND
    telemetry_lost_s: float = 0.5     # nothing heard from the drone -> LAND
    max_height_m: float = 1.5         # the flight box is capped at this height
    # Climbs and descents: AVERAGE speed. The firmware flies them as a smooth
    # curve whose peak is 2.19 times the average, so 0.45 keeps the peak just
    # under the 1 m/s the stock controller allows (it could not follow faster).
    land_speed_ms: float = 0.45       # take-off and normal landing
    emergency_land_speed_ms: float = 0.45
    landing_extra_s: float = 1.0      # after the descent should be over, motors off
    landed_m: float = 0.10            # "down" = Vicon sees it no higher than this above the
                                      # floor. Higher than that at the end of a landing is
                                      # reported, and the flight does not count as completed
    confirm_looks: int = 3            # looks in a row (about 60 ms) before acting
    # Is Vicon really looking at the drone? (The drone's own position estimate
    # is steered by Vicon, so it cannot answer that. What the drone was TOLD
    # to do can.)
    climb_lag_s: float = 0.4          # the drone runs about this far behind its orders, so:
    climb_check_m: float = 0.3        # once it should have risen this much 0.4 s ago (or
    climb_check_share: float = 0.6    # this share of a take-off lower than 0.5 m)...
    climb_seen: float = 0.25          # ...Vicon must have seen this fraction of it -> else KILL
    floor_seen_m: float = 0.08        # Vicon has it this close to the floor...
    floor_ordered_m: float = 0.2      # ...while it is ordered to be this high or higher...
    floor_confirm_s: float = 0.3      # ...for this long -> KILL (down, or not the drone)
    vicon_believe_s: float = 0.5      # after a jump or a gap, Vicon's position is believed
                                      # again once it has agreed with the drone's for this long
    vicon_doubt_s: float = 1.0        # ...and if it has not after this long -> LAND
    follow_error_m: float = 0.5       # Vicon position vs where it was told to be...
    follow_lag_s: float = 0.5         # ...plus this many seconds of the commanded speed...
    follow_confirm_s: float = 0.5     # ...for this long -> LAND. (A sudden jump is the
                                      # bridge's business; this is for steady wrongness.)
    vicon_frozen_s: float = 0.3       # Vicon position not changing AT ALL in flight -> LAND
    script_silent_s: float = 5.0      # the experiment script stuck for this long -> LAND
    # --- before take-off ---
    warmup_s: float = 120.0           # minimum time since power-on (E1 measures the real value)
    min_battery_v: float = 3.9        # at rest
    vicon_steady_s: float = 2.0       # tracked without a gap for this long
    start_error_m: float = 0.03       # estimate vs Vicon
    start_yaw_error_deg: float = 5.0
    start_tilt_deg: float = 3.0       # "level"
    start_speed_ms: float = 0.02      # "still"
    max_yaw_drift_dps: float = 0.3    # heading estimate creeping while still
    # --- what a flight plan may ask for ---
    plan_margin_m: float = 0.3        # planned points stay this far inside the box
    max_plan_speed_ms: float = 1.0    # the stock firmware limit (read from its source)
    min_height_m: float = 0.3         # lowest planned hover
    max_turn_dps: float = 180.0       # fastest planned turn

    # The most each of these may be set to. (Raising a limit far enough
    # switches the protection behind it off, without anything looking wrong.)
    _MOST = {"vicon_lost_s": 1.0, "estimate_error_m": 1.0, "yaw_error_deg": 90.0,
             "kill_margin_m": 2.0, "max_tilt_deg": 80.0, "max_speed_ms": 10.0,
             "low_battery_s": 10.0, "max_flight_s": 600.0, "telemetry_lost_s": 2.0,
             "max_height_m": 3.0, "land_speed_ms": 0.6, "emergency_land_speed_ms": 0.6,
             "landing_extra_s": 5.0, "landed_m": 0.3, "confirm_looks": 10,
             "climb_lag_s": 1.0, "climb_check_m": 0.5, "climb_check_share": 0.9,
             "climb_seen": 0.9, "floor_seen_m": 0.15, "floor_confirm_s": 1.0,
             "vicon_believe_s": 2.0, "vicon_doubt_s": 5.0, "follow_error_m": 1.0, "follow_lag_s": 1.0,
             "follow_confirm_s": 2.0, "vicon_frozen_s": 1.0, "script_silent_s": 30.0,
             "max_plan_speed_ms": 1.0}

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            # (0 is a real choice for two of them: no warm-up wait, no extra wait)
            least = 0.0 if name in ("warmup_s", "landing_extra_s") else 1e-9
            most = self._MOST.get(name, math.inf)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not least <= value <= most):
                raise ValueError(f"Safety limit {name} = {value!r} is not allowed: it must "
                                 f"be a number {'of at least' if least == 0.0 else 'above'} 0"
                                 + ("." if most == math.inf else f" and at most {most:g}."))
        if self.confirm_looks != int(self.confirm_looks):
            raise ValueError("Safety limit confirm_looks must be a whole number.")

    def changed(self):
        """The limits that differ from the standard ones, as text (for the
        pre-flight table, so a raised limit is never a surprise)."""
        standard = Limits()
        return [f"{name} = {getattr(self, name):g} (standard {getattr(standard, name):g})"
                for name in self.__dataclass_fields__
                if getattr(self, name) != getattr(standard, name)]


@dataclass
class Snapshot:
    """Everything the monitor knows at one instant. None = not known."""
    position: tuple = None            # best position: Vicon if tracked, else the estimate
    estimate: tuple = None            # the drone's own position
    speed_ms: float = None            # from Vicon
    tilt_deg: float = None            # from Vicon, else from the drone
    yaw_error_deg: float = None       # drone's heading minus Vicon's
    position_age_s: float = None      # since a position was last sent to the drone
    telemetry_age_s: float = None     # since the drone was last heard from
    battery_v: float = None
    battery_low_s: float = 0.0        # how long the battery has been under the limit
    flight_s: float = 0.0             # since take-off
    flags: tuple = ()                 # supervisor flags, see drone.SUPERVISOR_BITS
    uses_vicon: bool = True
    # --- is Vicon watching the drone do what it was told? ---
    follow_error_m: float = None      # Vicon position vs where the drone was told to be now
    commanded_speed_ms: float = 0.0   # the fastest it was told to move in the last second
    follow_bad_s: float = 0.0         # how long that error has been over its allowance
    expected_rise_m: float = None     # during a take-off: how far it should have risen
                                      # (as commanded a little earlier, see climb_lag_s)...
    rise_m: float = None              # ...and how far Vicon has seen it rise
    climb_m: float = None             # the whole rise this take-off was told to make
    from_vicon: bool = False          # True if `position` is Vicon's (and believed)
    height_m: float = None            # Vicon's height above the floor it took off from
    floor_s: float = 0.0              # how long Vicon has had it on the floor while it
    ordered_height_m: float = None    # was ordered to be this high above it
    vicon_doubted_s: float = 0.0      # how long Vicon's position has not been believed
    vicon_frozen_s: float = 0.0       # how long Vicon's position has not changed at all
    nonsense: str = None              # a value from the drone that is not a number
    script_silent_s: float = 0.0      # since the experiment script last showed it is alive


def decide(snap, limits, box):
    """The safety table. Returns a Finding, or None if all is well.

    The worst finding wins, so KILL conditions are checked first.
    """
    pos = snap.position
    # --- motors off -----------------------------------------------------------
    for flag in ("tumbled", "crashed", "locked"):
        if flag in snap.flags:
            return Finding(KILL, f"the drone reports '{flag}'", True)
    if pos is not None and box is not None and box.outside_by(pos) > limits.kill_margin_m:
        return Finding(KILL, f"{box.outside_by(pos):.2f} m outside the flight box at "
                             f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})", False)
    if snap.tilt_deg is not None and snap.tilt_deg > limits.max_tilt_deg:
        return Finding(KILL, f"tilted {snap.tilt_deg:.0f} deg", False)
    if snap.speed_ms is not None and snap.speed_ms > limits.max_speed_ms:
        return Finding(KILL, f"moving at {snap.speed_ms:.1f} m/s", False)
    # A take-off that Vicon does not see: Vicon is not looking at the drone
    # (hat left on the floor, wrong object). The drone is then flying blind
    # and climbing hard, so there is nothing to land with.
    enough = limits.climb_check_m
    if snap.climb_m is not None:      # a low take-off never reaches 0.3 m: use a share of it
        enough = min(enough, limits.climb_check_share * snap.climb_m)
    if (snap.expected_rise_m is not None and snap.rise_m is not None
            and snap.expected_rise_m >= enough
            and snap.rise_m < limits.climb_seen * snap.expected_rise_m):
        return Finding(KILL, f"no lift-off seen: Vicon has it {max(snap.rise_m, 0.0):.2f} m up "
                             f"when it should be {snap.expected_rise_m:.2f} m up. Either it did "
                             "not take off, or Vicon is not looking at the drone (hat on it?)",
                       False)
    # The same question later in the flight: Vicon has the drone on the floor
    # while it is ordered to fly. Either it has come down (then motors off is
    # right), or Vicon is following something else (the hat has come off): the
    # drone then believes it is on the floor and climbs as hard as it can, and
    # the sooner the motors stop, the less far it falls.
    if snap.floor_s > limits.floor_confirm_s:
        return Finding(KILL, f"Vicon has had it on the floor for {snap.floor_s:.1f} s while "
                             f"it is ordered to be {snap.ordered_height_m:.2f} m up. Either it "
                             "has come down, or Vicon is not looking at the drone (hat on it?)",
                       False)
    # --- land -----------------------------------------------------------------
    if snap.telemetry_age_s is None or snap.telemetry_age_s > limits.telemetry_lost_s:
        age = "yet" if snap.telemetry_age_s is None else f"for {snap.telemetry_age_s:.1f} s"
        return Finding(LAND, f"nothing heard from the drone {age}", False)
    if snap.nonsense is not None:
        return Finding(LAND, f"the drone reports {snap.nonsense}", False)
    if snap.uses_vicon:
        if snap.position_age_s is None or snap.position_age_s > limits.vicon_lost_s:
            age = "yet" if snap.position_age_s is None else f"for {snap.position_age_s:.2f} s"
            return Finding(LAND, f"no Vicon position sent to the drone {age}", False)
        if snap.vicon_frozen_s > limits.vicon_frozen_s:
            return Finding(LAND, "Vicon's position has not changed at all for "
                                 f"{snap.vicon_frozen_s:.2f} s: its stream is stuck", False, True)
        if snap.vicon_doubted_s > limits.vicon_doubt_s:
            return Finding(LAND, f"Vicon's position jumped {snap.vicon_doubted_s:.1f} s ago and "
                                 "has not agreed with the drone's own since", False, True)
        if (snap.follow_error_m is not None and snap.follow_bad_s > limits.follow_confirm_s
                and snap.follow_error_m > follow_allowance(limits, snap.commanded_speed_ms)):
            return Finding(LAND, f"for {snap.follow_bad_s:.1f} s Vicon has had it "
                                 f"{snap.follow_error_m:.2f} m from where it was told to be",
                           False, True)
        if pos is not None and snap.estimate is not None:
            error = math.dist(pos, snap.estimate)
            if error > limits.estimate_error_m:
                return Finding(LAND, "the drone's position estimate is "
                                     f"{error:.2f} m from Vicon", False)
        if snap.yaw_error_deg is not None and abs(snap.yaw_error_deg) > limits.yaw_error_deg:
            return Finding(LAND, f"the drone's heading is {snap.yaw_error_deg:.0f} deg "
                                 "from Vicon", False)
    if pos is not None and box is not None and box.outside_by(pos) > 0.0:
        return Finding(LAND, f"outside the flight box at ({pos[0]:.2f}, {pos[1]:.2f}, "
                             f"{pos[2]:.2f})", False)
    if snap.battery_low_s > limits.low_battery_s:
        return Finding(LAND, f"battery at {snap.battery_v:.2f} V", False)
    if snap.flight_s > limits.max_flight_s:
        return Finding(LAND, f"flight time over {limits.max_flight_s:.0f} s", False)
    if snap.script_silent_s > limits.script_silent_s:
        return Finding(LAND, "the experiment script has been stuck for "
                             f"{snap.script_silent_s:.0f} s", False)
    return None


def follow_allowance(limits, commanded_speed_ms):
    """How far from its commanded position the drone may be seen, in metres.
    It runs behind a moving target, so the allowance grows with the speed."""
    return limits.follow_error_m + limits.follow_lag_s * commanded_speed_ms


def angle_between(a_deg, b_deg):
    """a minus b in degrees, brought into -180..180."""
    return (a_deg - b_deg + 180.0) % 360.0 - 180.0


class Reporter:
    """Prints messages and writes events on a thread of its own.

    The safety monitor, the keyboard thread and the Ctrl-C handler hand their
    messages to say() and carry on at once. If the terminal is stuck (Ctrl-S,
    a stalled pipe) or gone, only this thread waits or fails: no safety action
    ever does.
    """

    def __init__(self, on_event=None):
        self._on_event = on_event
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="Reporter", daemon=True)
        self._thread.start()

    def say(self, text=None, event=None):
        """Queue a line to print and/or an event (kind, label, info) to record."""
        self._queue.put((text, event, time.time()))

    def _run(self):
        while True:
            text, event, t = self._queue.get()
            try:
                if event is not None and self._on_event is not None:
                    kind, label, info = event
                    self._on_event(kind, label, t0=t, **info)
            except Exception:
                pass                              # a full disk must not stop the rest
            try:
                if text is not None:
                    print(text, flush=True)
            except Exception:
                pass                              # the terminal has gone: nothing to tell
            self._queue.task_done()

    def flush(self, timeout=1.0):
        """Wait (briefly) until everything queued so far has been written."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)


class SafetyMonitor:
    """Watches one flight. Give it the two actions as functions:

        monitor = SafetyMonitor(snapshot, land, kill, limits, box)
        monitor.start()
        ...
        monitor.tripped        # None, or (LAND or KILL, reason)

    `snapshot()` returns a Snapshot. `land(reason)` must start a landing and
    return how many seconds the descent takes (0 or None if the drone is not
    in the air: the motors are then cut instead); `kill(reason)` cuts the
    motors. `on_blind()`, if given, is called before a landing that must not
    use Vicon.

    What it does depends on `watching`, which the flight sets with phase():
        "ground"   not armed. Nothing to stop; but a key or Ctrl-C is
                   remembered, and nothing can be started afterwards
        "armed"    armed, on the floor. Any key and any finding: motors off
        "flying"   every finding is acted on
        "landing"  a landing is under way: only KILL findings act, and the
                   motors are cut at a fixed time whether or not it is down.
                   (If Vicon still sees it in the air then, the reason says
                   how high. Giving it more time was tried: a drone landing
                   without Vicon drifts sideways faster the longer it flies,
                   and in the simulator the extra seconds took it out of the
                   flight box.)

    How many looks before acting: a KILL finding needs confirm_looks KILL
    looks in a row. A landing needs confirm_looks looks in a row with any
    finding at all. (One bad sample can therefore never cut the motors, also
    not when something else is already wrong.)
    """

    def __init__(self, snapshot, land, kill, limits, box, on_event=None, period_s=0.02,
                 on_blind=None):
        self._snapshot, self._land, self._kill = snapshot, land, kill
        self._on_blind = on_blind
        self.limits, self.box = limits, box
        self.reporter = Reporter(on_event)
        self.period_s = period_s
        self.watching = "ground"          # "ground", "armed", "flying" or "landing"
        self.tripped = None               # (action, reason) once it has acted
        self.cause = None                 # the first (action, reason): why the flight ended
        self.last = None                  # the newest Snapshot
        self.finding = None               # what decide() says right now
        self.heartbeat = None             # time.monotonic() of the last completed look
        self.may_be_armed = False         # set once the drone has been armed in this run
        self._looks = {LAND: 0, KILL: 0}  # looks in a row: with any finding, with a KILL one
        self._last_land = None            # the newest LAND finding of that row of looks
        self._motors_off_at = None        # time.monotonic() by which a landing must be over
        self._asked = deque()             # requests waiting for the monitor's thread (ask)
        self.lock = threading.RLock()     # held while acting, and while sending a command
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.heartbeat = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="SafetyMonitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.reporter.flush()

    @property
    def alive(self):
        """True while the monitor is running and has looked in the last 0.5 s.
        The dead-man switch only tells the drone "all is well" while this holds."""
        return (self._thread is not None and self._thread.is_alive()
                and self.heartbeat is not None and time.monotonic() - self.heartbeat < 0.5)

    def phase(self, name, landing_s=None):
        """The flight says what the drone is doing now. For a normal landing
        give `landing_s`, the time it should take: the motors are cut a little
        after that even if the script never gets round to it."""
        with self.lock:
            self.watching = name
            self._looks, self._last_land = {LAND: 0, KILL: 0}, None
            self._motors_off_at = None
            if name == "landing" and landing_s is not None:
                self._motors_off_at = time.monotonic() + landing_s + self.limits.landing_extra_s

    def ask(self, action, reason):
        """Like request(), for a signal handler (Ctrl-C, a closed terminal).

        A signal handler runs in the middle of whatever the main thread was
        doing, which may be sending a command to the drone with a lock held.
        Acting from inside it once sent a landing that the interrupted command
        then undid, and once waited for ever on a lock its own thread held. So
        the handler only leaves a note here; the monitor's own thread carries
        it out at its next look, within 20 ms."""
        self._asked.append((action, reason))

    def request(self, action, reason):
        """Ask for a landing or a motor cut (a key press, a script error).
        Carried out here and now, on the caller's thread. Never call this from
        a signal handler: use ask()."""
        with self.lock:
            if self.watching == "ground":
                # Nothing is flying, so there is nothing to land. If the drone
                # has been armed in this run, make sure its motors are off. And
                # the person wanted to stop: remember it, so nothing starts.
                if self.may_be_armed:
                    try:
                        self._kill(reason)
                    except Exception:
                        pass
                if self.tripped is None:
                    self.tripped = self.cause = (action, reason)
                    self.reporter.say(f"\n!! STOP ({reason}): nothing more will be started",
                                      ("safety", action, {"reason": reason}))
            elif action == LAND and self.watching == "landing":
                self._hurry(reason)
            else:
                self._act(action, reason)

    def check_now(self):
        """One look, on the caller's thread. Used by the tests."""
        self._answer()
        self._look()

    def _run(self):
        while not self._stop.is_set():
            try:
                self._answer()
                self._look()
                self.heartbeat = time.monotonic()
            except Exception as e:            # the monitor must never die quietly
                try:
                    self._failed(e)
                    self.heartbeat = time.monotonic()
                except Exception:
                    pass                      # no heartbeat: the dead-man switch runs out
            time.sleep(self.period_s)

    def _answer(self):
        """Carry out what signal handlers have asked for (see ask)."""
        while self._asked:
            self.request(*self._asked.popleft())

    def _failed(self, error):
        """A look itself went wrong (a bug). The monitor can no longer judge
        the flight, so the flight ends: with a landing if the drone is
        flying, which the clock below still finishes."""
        reason = f"the safety monitor itself failed: {type(error).__name__}: {error}"
        if self.watching == "flying":
            self._act(LAND, reason)
        elif self.watching == "armed":
            self._act(KILL, reason)
        elif self.watching == "landing":
            deadline = self._motors_off_at
            if deadline is None or time.monotonic() >= deadline:
                self._act(KILL, reason)

    def _look(self):
        snap = self.last = self._snapshot()
        finding = self.finding = decide(snap, self.limits, self.box)
        watching = self.watching
        if watching == "ground":
            self._looks, self._last_land = {LAND: 0, KILL: 0}, None
            return
        if finding is None:
            self._looks, self._last_land = {LAND: 0, KILL: 0}, None
        else:
            need = 1 if finding.sure else self.limits.confirm_looks
            self._looks[LAND] += 1
            self._looks[KILL] = self._looks[KILL] + 1 if finding.action == KILL else 0
            if finding.action == LAND:
                self._last_land = finding
            if finding.action == KILL and self._looks[KILL] >= need:
                self._act(KILL, finding.reason)
            elif self._looks[LAND] >= need and watching in ("flying", "armed"):
                # Something has been wrong for long enough to land. (If this
                # very look says KILL but that is not confirmed yet, land for
                # the reason seen just before it.)
                chosen = finding if finding.action == LAND else self._last_land or finding
                self._act(LAND, chosen.reason, chosen.blind)
        deadline = self._motors_off_at
        if deadline is not None and time.monotonic() >= deadline:
            up = snap.height_m
            still_up = up is not None and up > self.limits.landed_m
            self._act(KILL, "end of the landing: motors off"
                      + (f", with Vicon still seeing the drone {up:.2f} m up" if still_up else ""))

    def _hurry(self, reason):
        """A landing is already under way and something wants the flight over.
        The landing carries on; its motor-off time is already set."""
        if self.tripped is None:
            self.tripped = self.cause = (LAND, reason)
            if self._motors_off_at is None:
                self._motors_off_at = (time.monotonic() + self.limits.landing_extra_s
                                       + self.limits.max_height_m / self.limits.land_speed_ms)
            self.reporter.say(f"\n!! SAFETY {LAND} (already landing): {reason}",
                              ("safety", LAND, {"reason": reason}))

    def _act(self, action, reason, blind=False):
        """Do it. The command goes out first; reporting comes last and cannot
        hold anything up."""
        with self.lock:
            if self.watching == "ground":
                return
            if self.tripped is not None and self.tripped[0] == KILL:
                return
            if action == LAND and self.watching == "landing":
                return                        # a landing is already under way
            if action == LAND and self.watching == "armed":
                action = KILL                 # on the floor there is nothing to land
            problem = None
            if action == LAND:
                try:
                    if blind and self._on_blind is not None:
                        self._on_blind()
                    descent_s = self._land(reason)
                except Exception as e:
                    descent_s, problem = None, f"the landing command failed ({e})"
                if descent_s:
                    self.watching = "landing"
                    # (a fresh count: what led to this landing must not count
                    # towards cutting the motors during it)
                    self._looks, self._last_land = {LAND: 0, KILL: 0}, None
                    self._motors_off_at = (time.monotonic() + descent_s
                                           + self.limits.landing_extra_s)
                else:
                    action = KILL             # not in the air, or no landing possible
            if action == KILL:
                try:
                    self._kill(reason)
                except Exception as e:
                    problem = f"the motor-off command failed ({e})"
                self.watching = "ground"
                self._motors_off_at = None
            first = self.tripped is None
            self.cause = self.cause or (action, reason)
            self.tripped = (action, reason) if first or action == KILL else self.tripped
            self.reporter.say(f"\n!! SAFETY {action}: {reason}"
                              + (f"\n!! {problem}" if problem else ""),
                              ("safety", action, {"reason": reason}))

    def wait_ground(self, timeout):
        """Block until the monitor has nothing left to watch. True if it got there."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.watching == "ground":
                return True
            time.sleep(0.02)
        return self.watching == "ground"
