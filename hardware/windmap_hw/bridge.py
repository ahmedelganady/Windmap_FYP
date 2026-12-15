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
  * never sends a stale or untracked sample
  * if no valid sample arrives for VICON_LOST_TIMEOUT_S it stops for good,
    sets .lost and calls on_lost() - the place to trigger a landing later
"""
import math
import threading
import time
from collections import deque

from . import config, drone
from .cflog import CfLogger

KALMAN = "2"
_ESTIMATE = ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"]


class BridgeError(RuntimeError):
    pass


class ViconBridge:
    def __init__(self, cf, vicon, full_pose=False, rate_hz=None, on_lost=None):
        self.cf = cf
        self.vicon = vicon
        self.full_pose = full_pose
        self.period_s = 1.0 / (rate_hz or config.BRIDGE_RATE_HZ)
        self.on_lost = on_lost
        self.sent = 0                    # positions sent to the drone
        self.skipped = 0                 # frames not sent: untracked or stale
        self.lost = False                # True once the object was lost
        self.active = False
        self.estimator_restored = None   # set by stop()
        self._previous_estimator = None
        self._monitor = None
        self._thread = None
        self._stop = threading.Event()
        self._sent_times = deque(maxlen=1000)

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
            self._monitor = CfLogger(self.cf, _ESTIMATE, rate_hz=10, quiet=True).start()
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
        last_valid = time.time()
        while not self._stop.is_set():
            sample = self.vicon.wait_new(seq, timeout=0.05)
            now = time.time()
            if sample is not None:
                seq = sample.seq
                if sample.valid and sample.age(now) <= config.VICON_MAX_AGE_S:
                    last_valid = now
                    if now - last_sent >= 0.9 * self.period_s:
                        self._send(sample)
                        last_sent = now
                else:
                    self.skipped += 1
            if now - last_valid > config.VICON_LOST_TIMEOUT_S:
                self.lost = True
                print(f"\n!! Vicon object '{self.vicon.object_name}' lost for more than "
                      f"{config.VICON_LOST_TIMEOUT_S} s. Bridge stopped; nothing more "
                      "is sent to the drone.")
                if self.on_lost is not None:
                    self.on_lost()
                return

    def _send(self, sample):
        x, y, z = sample.pos
        if self.full_pose:
            self.cf.extpos.send_extpose(x, y, z, *sample.quat)   # qx, qy, qz, qw
        else:
            self.cf.extpos.send_extpos(x, y, z)
        self.sent += 1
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

    def wait_converged(self, timeout=None, tolerance=None):
        """True once the estimate has stayed within `tolerance` of Vicon for
        half a second; False on timeout or if the object is lost."""
        timeout = config.CONVERGE_TIMEOUT_S if timeout is None else timeout
        tolerance = config.CONVERGE_TOL_M if tolerance is None else tolerance
        deadline = time.time() + timeout
        good_since = None
        while time.time() < deadline and not self.lost:
            err = self.error()
            if err is not None and max(abs(e) for e in err) < tolerance:
                good_since = good_since or time.time()
                if time.time() - good_since >= 0.5:
                    return True
            else:
                good_since = None
            time.sleep(0.05)
        return False
