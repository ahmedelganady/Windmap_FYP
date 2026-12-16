"""Feed the drone's Vicon position into its onboard Kalman filter.

    with ViconBridge(cf, vicon) as bridge:
        bridge.wait_converged()
        ...

Starting switches the drone to the Kalman estimator and begins sending
positions; stopping (also on an error or Ctrl-C) restores the estimator that
was selected before. Position only by default; full_pose=True also sends the
orientation.

Safety rules, enforced here:
  * refuses to start on an armed drone, or without a live Vicon object
  * never sends a stale or untracked sample, one Vicon itself reports as
    badly delayed, or one whose frame number has not moved on
  * never sends a sample that has jumped further than the drone could have
    moved (a Vicon glitch); it counts as not tracked
  * if nothing could be sent for `lost_timeout_s` it stops for good, sets
    .lost and calls on_lost()

What this cannot know is whether Vicon is looking at the right thing. A steady,
believable, wrong position passes every rule here; flight.py checks that one
against what the drone was told to do.
"""
import math
import threading
import time
from collections import deque

from . import config, drone
from .cflog import CfLogger

KALMAN = "2"
_ESTIMATE = ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"]
_ECHO = ["ext_pos.X", "ext_pos.Y", "ext_pos.Z"]      # the position the drone says it got


class BridgeError(RuntimeError):
    pass


class ViconBridge:
    def __init__(self, cf, vicon, full_pose=False, rate_hz=None, on_lost=None,
                 lost_timeout_s=None, jump_m=0.15, max_speed_ms=1.5, turn_ms=0.5):
        self.cf = cf
        self.vicon = vicon
        self.full_pose = full_pose
        self.period_s = 1.0 / (rate_hz or config.BRIDGE_RATE_HZ)
        self.on_lost = on_lost
        self.lost_timeout_s = (config.VICON_LOST_TIMEOUT_S if lost_timeout_s is None
                               else lost_timeout_s)
        self.jump_m = jump_m             # a sample further than this from where the drone
        self.max_speed_ms = max_speed_ms # could be by now is a glitch: see _jumped for how
        self.turn_ms = turn_ms           # the two speeds are used
        self.sent = 0                    # positions sent to the drone
        self.skipped = 0                 # frames not sent: untracked, stale or jumped
        self.jumps = 0                   # of those, how many were jumps
        self.lost = False                # True once the object was lost
        self.withhold = False            # True = send nothing (a failsafe drill)
        self.last_sent_t = None          # laptop time of the last position sent
        self.last_sent_mono = None       # the same, on the steady clock
        self.last_sent_pos = None
        self.good = None                 # newest sample that passed every check
        self.active = False
        self.estimator_restored = None   # set by stop()
        self._previous_estimator = None
        self._monitor = None
        self._thread = None
        self._stop = threading.Event()
        self._sent_times = deque(maxlen=1000)
        self._recent = deque()           # (time, position) of the good samples of
                                         # the last 0.1 s, oldest first
        self._velocity = (0.0, 0.0, 0.0) # how the drone was moving over that 0.1 s, m/s
        self._last_frame = None          # Vicon frame number of the last good sample

    # --- start / stop ------------------------------------------------------
    def start(self):
        if drone.is_armed(self.cf):
            raise BridgeError("The drone reports ARMED. The bridge only starts "
                              "on a disarmed drone.")
        sample = self.vicon.require_object()
        self._previous_estimator = drone.get_param(self.cf, "stabilizer.estimator")
        try:
            if config.EXT_POS_STD_DEV is not None:
                drone.set_param(self.cf, "locSrv.extPosStdDev", config.EXT_POS_STD_DEV)
            if self.full_pose and config.EXT_QUAT_STD_DEV is not None:
                drone.set_param(self.cf, "locSrv.extQuatStdDev", config.EXT_QUAT_STD_DEV)
            # Start the filter where the drone really is, heading included,
            # so it does not have to be booted facing Vicon +X.
            for axis, value in zip("XYZ", sample.pos):
                drone.set_param(self.cf, f"kalman.initial{axis}", value)
            yaw_deg = sample.rpy_deg[2]
            drone.set_param(self.cf, "kalman.initialYaw", math.radians(yaw_deg))
            drone.set_param(self.cf, "stabilizer.estimator", KALMAN)
            self._monitor = CfLogger(self.cf, _ESTIMATE + _ECHO, rate_hz=10,
                                     quiet=True).start()
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="ViconBridge",
                                            daemon=True)
            self._thread.start()
            time.sleep(0.1)              # positions are flowing; now reset
            self.cf.param.set_value("kalman.resetEstimation", "1")
            time.sleep(0.1)
            self.cf.param.set_value("kalman.resetEstimation", "0")
        except Exception:
            self.stop()
            raise
        self.active = True
        return self

    def reset(self):
        """Restart the drone's filter at the present Vicon position and
        heading. Do this with the drone still and level, just before a flight:
        the filter takes "level" to be whatever the drone's attitude is now."""
        if drone.is_armed(self.cf):
            raise BridgeError("The drone reports ARMED: the filter is not reset.")
        sample = self.vicon.require_object()
        for axis, value in zip("XYZ", sample.pos):
            drone.set_param(self.cf, f"kalman.initial{axis}", value)
        drone.set_param(self.cf, "kalman.initialYaw", math.radians(sample.rpy_deg[2]))
        self.cf.param.set_value("kalman.resetEstimation", "1")
        time.sleep(0.1)
        self.cf.param.set_value("kalman.resetEstimation", "0")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._monitor is not None:
            self._monitor.stop()
            self._monitor = None
        if self._previous_estimator is not None:
            previous, self._previous_estimator = self._previous_estimator, None
            try:
                if not drone.is_connected(self.cf):
                    raise drone.DroneError("radio link is down")
                drone.set_param(self.cf, "stabilizer.estimator", previous)
                self.estimator_restored = True
            except Exception as e:
                self.estimator_restored = False
                print(f"!! Could not restore the estimator ({e}). Power-cycle the "
                      "drone to return it to its default.")
        self.active = False

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # --- the sending loop --------------------------------------------------
    def _run(self):
        seq = -1
        last_sent = 0.0
        last_valid = time.monotonic()
        while not self._stop.is_set():
            sample = self.vicon.wait_new(seq, timeout=0.05)
            now = time.monotonic()
            if sample is not None:
                seq = sample.seq
                usable = (sample.valid and not self.withhold
                          and sample.age() <= config.VICON_MAX_AGE_S
                          and sample.latency <= config.VICON_MAX_LATENCY_S
                          and (self._last_frame is None or sample.frame > self._last_frame))
                if usable and self._jumped(sample):
                    self.jumps += 1
                    usable = False
                if usable:
                    last_valid = now
                    self._accept(sample)
                    if now - last_sent >= 0.9 * self.period_s:
                        self._send(sample)
                        last_sent = now
                else:
                    self.skipped += 1
            if now - last_valid > self.lost_timeout_s:
                self.lost = True              # first the facts, then the message:
                if self.on_lost is not None:  # a stuck terminal must not delay either
                    self.on_lost()
                try:
                    print(f"\n!! Vicon object '{self.vicon.object_name}' lost for more than "
                          f"{self.lost_timeout_s} s. Bridge stopped; nothing more "
                          "is sent to the drone.")
                except Exception:
                    pass
                return

    @staticmethod
    def _when(sample):
        """When a sample arrived, on the steady clock (which cannot be set
        back in mid-flight, as the laptop's date can)."""
        return sample.t_mono if sample.t_mono is not None else sample.t_host

    def _accept(self, sample):
        """Remember a sample that passed every check."""
        t = self._when(sample)
        self._last_frame = sample.frame
        self._recent.append((t, sample.pos))
        while t - self._recent[0][0] > 0.1:
            self._recent.popleft()
        # How the drone is moving: the middle of the newer half of the last
        # 0.1 s against the middle of the older half. (Averages, so that one
        # odd frame hardly changes it. After a gap the older figure is kept.)
        half = len(self._recent) // 2
        if half >= 2:
            older, newer = list(self._recent)[:half], list(self._recent)[-half:]
            dt = sum(t for t, _ in newer) / half - sum(t for t, _ in older) / half
            if dt >= 0.02:
                self._velocity = tuple(
                    (sum(p[i] for _, p in newer) - sum(p[i] for _, p in older)) / half / dt
                    for i in range(3))
        self.good = sample

    def _jumped(self, sample):
        """True if this sample is not where the drone could be by now.

        It is believed if it passes either of two tests.

        1. Near where the drone was. Within jump_m of the last good sample,
           plus what the drone could fly in the time between them; and the
           same against the OLDEST good sample of the last 0.1 s (without
           that, a run of small steps could walk the position away at
           30 m/s). The time allowance stops growing after 0.1 s (30 cm in
           all with the defaults): a position that jumps and stays wrong is
           not believed however long it stays.

        2. Near where the drone would be if it had carried on as it was
           moving. This is what bridges a short gap in Vicon during a fast
           pass: after 0.2 s at 1 m/s the drone really is 20 cm further on,
           and test 1 alone would refuse it from then on. Within jump_m of
           that point, plus turn_ms for every second of the gap (it may have
           slowed or turned meanwhile); and not further from the oldest good
           sample than the fastest flight allows.
        """
        if not self._recent:
            return False
        t = self._when(sample)
        (t_old, old), (t_last, last) = self._recent[0], self._recent[-1]
        if all(math.dist(sample.pos, pos)
               <= self.jump_m + self.max_speed_ms * min(max(t - t_then, 0.0), 0.1)
               for t_then, pos in ((t_last, last), (t_old, old))):
            return False
        gap = min(max(t - t_last, 0.0), self.lost_timeout_s)
        expected = tuple(p + v * gap for p, v in zip(last, self._velocity))
        since = min(max(t - t_old, 0.0), self.lost_timeout_s + 0.1)
        return (math.dist(sample.pos, expected) > self.jump_m + self.turn_ms * gap
                or math.dist(sample.pos, old) > self.jump_m + self.max_speed_ms * since)

    def _send(self, sample):
        x, y, z = sample.pos
        if self.full_pose:
            self.cf.extpos.send_extpose(x, y, z, *sample.quat)   # qx, qy, qz, qw
        else:
            self.cf.extpos.send_extpos(x, y, z)
        self.sent += 1
        self.last_sent_t = time.time()
        self.last_sent_mono = time.monotonic()
        self.last_sent_pos = sample.pos
        self._sent_times.append(sample.t_host)

    # --- checking it works -------------------------------------------------
    @property
    def send_rate_hz(self):
        """Positions sent during the last second."""
        cutoff = time.time() - 1.0
        return float(sum(1 for t in self._sent_times if t > cutoff))

    def error(self):
        """(dx, dy, dz) in metres: the drone's estimate minus Vicon, from the
        newest value of each. None until both exist. While the drone moves,
        the radio delay adds a few centimetres to this."""
        sample = self.vicon.latest()
        if self._monitor is None or sample is None or not sample.valid:
            return None
        latest = self._monitor.latest
        if not all(name in latest for name in _ESTIMATE):
            return None
        return tuple(latest[name] - p for name, p in zip(_ESTIMATE, sample.pos))

    def echo_error(self):
        """Distance in metres between the last position sent and the position
        the drone reports having received. Small (a few cm while still) proves
        the positions are arriving. None until both exist."""
        latest = self._monitor.latest if self._monitor is not None else {}
        if self.last_sent_pos is None or not all(name in latest for name in _ECHO):
            return None
        return math.dist([latest[name] for name in _ECHO], self.last_sent_pos)

    def wait_converged(self, timeout=None, tolerance=None):
        """True once the estimate has stayed within `tolerance` of Vicon for
        half a second; False on timeout or if the object is lost."""
        timeout = config.CONVERGE_TIMEOUT_S if timeout is None else timeout
        tolerance = config.CONVERGE_TOL_M if tolerance is None else tolerance
        deadline = time.monotonic() + timeout
        good_since = None
        while time.monotonic() < deadline and not self.lost:
            err = self.error()
            if err is not None and max(abs(e) for e in err) < tolerance:
                good_since = good_since or time.monotonic()
                if time.monotonic() - good_since >= 0.5:
                    return True
            else:
                good_since = None
            time.sleep(0.05)
        return False
