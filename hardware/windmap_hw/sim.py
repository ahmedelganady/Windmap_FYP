"""A simulated drone that can fly, and the simulated Vicon that watches it.

Used by --dry-run and by the tests, so every experiment script and every
safety reaction can be exercised with no hardware.

    world = World()                      # the "truth": where the drone really is
    cf = SimCrazyflie(world)             # looks like cflib's Crazyflie object
    ViconReader(fake={"pose_source": world.shared})

WHAT THIS IS, AND IS NOT. It tests logic: that scripts run, that the safety
monitor reacts, that the analysis recovers numbers it was given. The physics
is deliberately simple (a point mass with drag, a firmware-like controller,
made-up sensor errors). The drag, offsets and noise below are placeholders
written into SimParams, NOT measurements of the real drone. Never read a
dry-run result as a prediction of what the real drone will do.

The real cflib classes build every command packet; the simulated drone decodes
those packets. So a wrong argument order or unit in flight.py shows up here.
"""
import math
import multiprocessing
import random
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

from cflib.crazyflie.high_level_commander import HighLevelCommander
from cflib.crazyflie.supervisor import (CMD_ARM_SYSTEM, CMD_EMERGENCY_STOP,
                                        CMD_EMERGENCY_STOP_WATCHDOG, Supervisor)
from cflib.crtp.crtpstack import CRTPPort

from . import cflog, config, recording
from .fakes import FakeCrazyflie, _Forbidden, reference_log_types

G = 9.81
GROUND_Z = 0.03          # height of the Vicon object's centre when the drone sits on the floor


# =============================================================================
# The numbers the simulated drone is built from
# =============================================================================

@dataclass
class SimParams:
    """Everything here is made up for testing. The analysis scripts are checked
    by seeing whether they recover these values from simulated data."""
    # --- airframe ---
    drag: tuple = (0.60, 0.66, 0.30)      # 1/s: drag deceleration per m/s of airspeed,
                                          # along body x, y, z, at hover rotor speed
    drag_quadratic: float = 0.0           # 1/m: extra drag growing with speed squared
    wind: tuple = (0.0, 0.0, 0.0)         # m/s: air movement in the room
    hover_rpm: float = 16000.0
    max_thrust_g: float = 1.8             # most the motors can lift, in drone weights
    # --- sensors ---
    imu_tilt_deg: tuple = (-0.42, 0.16)   # roll, pitch the IMU reads when truly level
    hat_tilt_deg: tuple = (0.80, -0.50)   # roll, pitch of the Vicon hat on the drone
    gyro_bias_dps: tuple = (0.02, -0.03, 0.04)
    acc_noise_g: float = 0.0012           # each sample, motors off
    gyro_noise_dps: float = 0.15
    vibration: float = 8.0                # noise grows by this factor with motors running
    att_noise_deg: float = 0.02           # noise on the drone's own attitude estimate
    # The firmware's filter is expected to under-read steady tilt in flight. This
    # is the fraction it reports (1.0 = no under-reading). A guess to exercise
    # the analysis, see e06_speed_passes.
    kalman_tilt_gain: float = 0.85
    kalman_tilt_offset_deg: tuple = (0.25, -0.15)   # its constant error in flight
    yaw_drift_dps: float = 0.02           # heading error growth with position-only Vicon
    warmup_s: float = 25.0                # time constant of the settling after power-on
    warmup_error_deg: tuple = (1.2, -0.8, 0.0)      # attitude error at power-on
    desk_slope_deg: tuple = (0.08, -0.05) # tilt of the surface it rests on (world x, y)
    # --- air and control ---
    gust_ms2: float = 0.06                # random pushes on the drone in flight
    gust_tau_s: float = 0.4
    # --- battery ---
    battery_v: float = 4.15               # at rest, fully charged
    battery_sag_v: float = 0.35           # drop while hovering
    battery_drain_v_per_s: float = 0.0012 # further drop per second of hovering
    # --- Vicon ---
    vicon_noise_m: float = 0.0002
    vicon_latency_s: float = 0.014        # what Vicon reports
    vicon_extra_delay_s: float = 0.006    # delay it does not report
    # Vicon loses the object outside this region (None = sees it everywhere).
    vicon_volume: tuple = None            # ((x lo, x hi), (y lo, y hi), (z lo, z hi))
    # m/s^2: how the drone's position estimate runs away once it stops getting
    # positions in flight. Negative z means it believes it is lower than it is.
    # INVENTED numbers: nobody has measured this on the real drone. E4's two
    # Vicon drills do. Height is given less drift than sideways because the
    # firmware scales the accelerometer against gravity at power-on.
    dead_reckoning_drift: tuple = (0.25, -0.15, -0.04)
    boot_age_s: float = 600.0             # how long ago the drone was powered on


def _smooth(tau):
    """Rest-to-rest 7th-order curve from 0 to 1, and its slope, as the
    firmware's go_to uses. Its peak slope is 2.1875 (in the middle)."""
    t3 = tau * tau * tau
    s = t3 * tau * (35 - 84 * tau + 70 * tau * tau - 20 * t3)
    ds = t3 * (140 - 420 * tau + 420 * tau * tau - 140 * t3)
    return s, ds


class Move:
    """One commanded move: where the drone is told to be at each instant."""

    def __init__(self, t0, duration, p0, p1, yaw0, yaw1, linear=False):
        self.t0, self.T = t0, max(duration, 1e-3)
        self.p0, self.p1 = tuple(p0), tuple(p1)
        self.yaw0, self.yaw1 = yaw0, yaw1
        self.linear = linear

    def ref(self, t):
        """(position, velocity, yaw) the drone should have at time t."""
        tau = min(max((t - self.t0) / self.T, 0.0), 1.0)
        if self.linear:
            s, ds = tau, (1.0 if 0.0 < tau < 1.0 else 0.0)
        else:
            s, ds = _smooth(tau)
        p = tuple(a + s * (b - a) for a, b in zip(self.p0, self.p1))
        v = tuple(ds / self.T * (b - a) for a, b in zip(self.p0, self.p1))
        return p, v, self.yaw0 + s * (self.yaw1 - self.yaw0)

    def finished(self, t):
        return t >= self.t0 + self.T


def euler_to_quat_wxyz(roll, pitch, yaw):
    """Roll, pitch, yaw (rad, right-handed, yaw-pitch-roll order) -> (w, x, y, z)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _wrap(angle):
    """An angle in radians brought into -pi..pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


# =============================================================================
# The world: truth, the drone's sensors, and the firmware's behaviour
# =============================================================================

class World:
    """Step it with step(dt); read any log variable with read(name)."""

    def __init__(self, params=None, pos=(0.0, 0.0, GROUND_Z), yaw_deg=0.0, seed=1):
        self.params = params or SimParams()
        self.rng = random.Random(seed)
        self.t = 0.0                           # seconds since this World was made
        # --- truth ---
        self.p = list(pos)                     # position, m
        self.v = [0.0, 0.0, 0.0]               # velocity, m/s
        self.roll = self.pitch = 0.0           # rad, right-handed
        self.yaw = math.radians(yaw_deg)
        self.rates = [0.0, 0.0, 0.0]           # roll, pitch, yaw rate, rad/s
        self._attitude_before = (0.0, 0.0, self.yaw)   # at the end of the last step
        self.thrust_g = 0.0                    # thrust in drone weights
        self.script = None                     # f(t) -> (pos, (roll, pitch, yaw)) when carried
        # --- firmware state ---
        self.estimator = "1"                   # "1" complementary, "2" Kalman
        self.armed = False
        self.arm_t = None
        self.locked = self.crashed = self.tumbled = False
        self.move = None                       # the current Move, or None
        self.hl_stopped = True                 # high-level commander not producing setpoints
        self.wdt_last = None                   # time of the last watchdog packet
        self.idle_since = None
        self.tilted_since = None
        self.takeoff_t = None                  # time of the first take-off command
        # What the laptop sent, as (simulated time, laptop time, name), so the
        # tests can check that a landing or a motor cut was really commanded
        # and did not merely happen because the dead-man switch ran out.
        self.received = []
        self.top_z = pos[2]                    # the highest the drone has truly been
        # Each time the motors stopped: (true height above the floor, true
        # speed downwards) at that moment. A landing ends low and slow; a
        # drop, or motors cut in mid-air, does not.
        self.motor_stops = []
        self._was_thrusting = False
        self.watchdog_cut_t = None             # when the dead-man switch cut the motors
        # --- the drone's own estimate ---
        self.est = list(pos)
        self.est_bias_v = [0.0, 0.0, 0.0]      # m/s: how fast the estimate is drifting
        self.ext = [0.0, 0.0, 0.0]             # last external position received
        self.ext_t = None
        self.yaw_err = 0.0                     # rad: estimate minus truth
        self.kal_lp = [0.0, 0.0]               # slow part of the true tilt (see _attitude)
        self.kal_ref = [0.0, 0.0]              # true tilt when the filter was last reset
        self.comp_yaw = 0.0                    # heading from the gyro alone
        self.int_v = [0.0, 0.0, 0.0]           # controller integrators
        self.gust = [0.0, 0.0, 0.0]
        self.load_s = 0.0                      # seconds of hover-equivalent battery use
        # --- faults that tests and --fault can switch on ---
        self.vicon_visible = True
        self.vicon_offset = [0.0, 0.0, 0.0]    # added to the reported position
        self.vicon_sees = None                 # a pose Vicon reports INSTEAD of the drone's
        self.vicon_repeats = None              # exact numbers Vicon keeps repeating
        self.radio_down = False
        self.no_liftoff = False
        self.ignore_land = False               # the drone takes no notice of "land"
        self.ignore_go_to = False              # ...or of being told to move
        self.land_durations = []               # seconds each "land" it received was to take
        self.hat_fell_t = None                 # when the marker hat came off in the air
        self._hat_from = None                  # ...and the pose it had then
        self.refuse_arming = False
        self.ignore_extpos = False             # the drone stops using the positions it is sent
        self.flipped = False                   # lying upside down
        self.flew = False                      # has produced thrust since it was armed
        self.internal_positioning = False      # True: no Vicon needed (like CrazySim)
        self._schedule = []                    # (seconds after take-off, function)
        self._history = deque()                # (t, pose) for the Vicon delay
        # shared memory the simulated Vicon PC reads: x y z, qw qx qy qz, visible,
        # and the delay Vicon reports for its own data
        self.shared = multiprocessing.get_context("spawn").Array("d", 9)
        self._publish()

    # --- controls for tests and dry runs -------------------------------------
    def place(self, x=None, y=None, z=None, yaw_deg=None):
        """Put the (resting) drone somewhere else, as a person would."""
        for i, value in enumerate((x, y, z)):
            if value is not None:
                self.p[i] = value
        if yaw_deg is not None:
            self.yaw = math.radians(yaw_deg)
        self.v = [0.0, 0.0, 0.0]

    def carry(self, script, duration=None, blend_s=1.5):
        """From now on the drone is moved by hand: script(seconds since now)
        returns ((x, y, z), (roll, pitch, yaw) in rad). None lets go of it.

        The hand moves smoothly from wherever the drone is now to where the
        script wants it, over `blend_s`. After `duration` seconds it lets go.
        """
        if script is None:
            self.script = None
            return
        t0, p0, a0 = self.t, tuple(self.p), (self.roll, self.pitch, self.yaw)

        def carried(t):
            if duration is not None and t - t0 >= duration:
                return None
            pos, att = script(t - t0)
            w = min((t - t0) / blend_s, 1.0) if blend_s > 0 else 1.0
            return (tuple(a + w * (b - a) for a, b in zip(p0, pos)),
                    tuple(a + w * _wrap(b - a) for a, b in zip(a0, att)))
        self.script = carried

    def after_takeoff(self, seconds, action):
        """Run action(world) this many seconds after the first take-off command."""
        self._schedule.append((seconds, action))

    FAULTS = {
        "vicon_dropout": lambda w: setattr(w, "vicon_visible", False),
        "vicon_jump": lambda w: setattr(w, "vicon_offset", [0.6, 0.0, 0.0]),
        # Vicon tracks something that is not the drone (the hat lying where
        # the drone started): a steady, believable, wrong position
        "hat_off": lambda w: setattr(w, "vicon_sees", w._true_pose()),
        # Vicon's stream is stuck: new frames, exactly the same numbers
        "vicon_stuck": lambda w: setattr(w, "vicon_repeats", w.vicon_pose()[0]),
        # Vicon says its own data is 0.3 s old
        "vicon_late": lambda w: setattr(w.params, "vicon_latency_s", 0.3),
        "radio_loss": lambda w: setattr(w, "radio_down", True),
        "low_battery": lambda w: setattr(w.params, "battery_v", 3.75),
        "flyaway": lambda w: setattr(w, "ignore_extpos", True),
        "tumble": lambda w: w._flip(),
        "yaw_drift": lambda w: setattr(w.params, "yaw_drift_dps", 6.0),
        "no_liftoff": lambda w: setattr(w, "no_liftoff", True),
        # the hat comes off in the air and falls to the floor: Vicon follows
        # it down smoothly, and goes on seeing it lie there
        "hat_falls": lambda w: setattr(w, "hat_fell_t", w.t),
        "land_ignored": lambda w: setattr(w, "ignore_land", True),
        "refuse_arming": lambda w: setattr(w, "refuse_arming", True),
    }

    def add_fault(self, text):
        """'vicon_dropout@6' = that fault 6 s after take-off. Without '@' it is
        on from the start."""
        name, _, when = text.partition("@")
        if name not in self.FAULTS:
            raise ValueError(f"Unknown fault '{name}'. Known: {', '.join(sorted(self.FAULTS))}")
        if when:
            self.after_takeoff(float(when), self.FAULTS[name])
        else:
            self.FAULTS[name](self)

    def _flip(self):
        self.roll, self.flipped = math.radians(170.0), True

    # --- commands, as the firmware receives them -----------------------------
    def note(self, name):
        """Remember that the laptop sent this command."""
        self.received.append((self.t, time.time(), name))

    def cmd_arm(self, on):
        if not on:
            self.armed = False
            return
        if self.locked or self.crashed or self.tumbled or self.refuse_arming:
            return                               # the request is ignored, as on the drone
        if not self.armed:
            self.armed, self.arm_t, self.flew = True, self.t, False

    def cmd_watchdog(self):
        self.wdt_last = self.t

    def cmd_emergency_stop(self):
        self.armed, self.locked = False, True
        self.move, self.hl_stopped = None, True

    def _start(self):
        """(position, yaw) a new move starts from."""
        if self.move is not None:
            p, _, yaw = self.move.ref(self.t)
            return p, yaw
        return tuple(self.est), self._est_yaw()

    def cmd_takeoff(self, height, duration, yaw=None):
        if self.takeoff_t is None:
            self.takeoff_t = self.t
        p, yaw0 = self._start()
        yaw1 = yaw0 if yaw is None else yaw0 + _wrap(yaw - yaw0)
        self.move = Move(self.t, duration, p, (p[0], p[1], height), yaw0, yaw1)
        self.hl_stopped = False

    def cmd_land(self, height, duration, yaw=None):
        self.land_durations.append(duration)
        if self.ignore_land:
            return
        p, yaw0 = self._start()
        yaw1 = yaw0 if yaw is None else yaw0 + _wrap(yaw - yaw0)
        self.move = Move(self.t, duration, p, (p[0], p[1], height), yaw0, yaw1)
        self.hl_stopped = False

    def cmd_go_to(self, x, y, z, yaw, duration, relative=False, linear=False):
        if self.ignore_go_to:
            return
        p, yaw0 = self._start()
        target = (p[0] + x, p[1] + y, p[2] + z) if relative else (x, y, z)
        yaw1 = yaw0 + (yaw if relative else _wrap(yaw - yaw0))
        self.move = Move(self.t, duration, p, target, yaw0, yaw1, linear)
        self.hl_stopped = False

    def cmd_stop(self):
        self.move, self.hl_stopped = None, True

    def cmd_extpos(self, pos):
        self.ext, self.ext_t = list(pos), self.t

    def cmd_reset_estimator(self, initial, initial_yaw):
        """kalman.resetEstimation: the filter restarts at the given position
        and heading, and assumes the drone is level at this moment."""
        self.est = list(initial)
        self.est_bias_v = [0.0, 0.0, 0.0]
        self.yaw_err = _wrap(initial_yaw - self.yaw)
        self.kal_ref = [self.roll, self.pitch]
        self.kal_lp = [0.0, 0.0]

    # --- state the firmware reports ------------------------------------------
    @property
    def can_fly(self):
        return self.armed and self.arm_t is not None and self.t - self.arm_t > 0.3

    @property
    def thrusting(self):
        return self.can_fly and not self.hl_stopped and self.move is not None

    @property
    def on_ground(self):
        return self.p[2] <= GROUND_Z + 1e-4

    def supervisor_info(self):
        ok = not (self.locked or self.crashed or self.tumbled)
        bits = [ok and not self.armed, self.armed, False, self.can_fly, self.thrusting,
                self.tumbled, self.locked, self.crashed,
                self.move is not None and not self.move.finished(self.t),
                self.move is None or self.move.finished(self.t), self.hl_stopped]
        return sum(1 << i for i, bit in enumerate(bits) if bit)

    def _est_yaw(self):
        if self.estimator == "2":
            return self.yaw + self.yaw_err
        return self.comp_yaw

    # --- one time step --------------------------------------------------------
    def step(self, dt):
        self.t += dt
        if self.takeoff_t is not None and self._schedule:
            due = [s for s in self._schedule if self.t - self.takeoff_t >= s[0]]
            for item in due:
                self._schedule.remove(item)
                item[1](self)
        self._supervise(dt)
        if self._was_thrusting and not self.thrusting:
            self.motor_stops.append((self.p[2] - GROUND_Z, -self.v[2]))
        self._was_thrusting = self.thrusting
        # Compared with the END of the last step, so that a drone turned by hand
        # between steps (place()) is felt by the gyro, as it would be.
        old = self._attitude_before
        if self.script is not None:
            self._carried(dt)
        elif self.thrusting and not self.no_liftoff and not self.flipped:
            self.flew = True
            self._fly(dt)
        else:
            self._fall(dt)
        self._attitude_before = (self.roll, self.pitch, self.yaw)
        self.rates = [_wrap(new - was) / dt for new, was in
                      zip(self._attitude_before, old)]
        self._estimate(dt)
        self.top_z = max(self.top_z, self.p[2])
        self._history.append((self.t, self._true_pose()))
        self._publish()

    def _supervise(self, dt):
        if self.wdt_last is not None and self.t - self.wdt_last > 1.0 and not self.locked:
            self.watchdog_cut_t = self.t
            self.cmd_emergency_stop()            # the dead-man switch ran out
        tilt = math.degrees(math.acos(max(-1.0, min(1.0,
                            math.cos(self.roll) * math.cos(self.pitch)))))
        if tilt > 60.0:                          # acc.z below 0.5 g
            self.tilted_since = self.tilted_since if self.tilted_since is not None else self.t
            if self.t - self.tilted_since > 0.1 and tilt > 100.0 or \
                    self.t - self.tilted_since > 1.0:
                self.tumbled = True
                if self.thrusting:
                    self.crashed = True
                self.armed, self.move, self.hl_stopped = False, None, True
        else:
            self.tilted_since, self.tumbled = None, False
        if self.armed and not self.thrusting:    # armed but idle: the firmware disarms
            self.idle_since = self.idle_since if self.idle_since is not None else self.t
            limit = 3.0 if self.flew else 30.0       # landed / never took off
            if self.t - self.idle_since > limit:
                self.armed = False
        else:
            self.idle_since = None

    def _carried(self, dt):
        pose = self.script(self.t)
        if pose is None:                         # the hand has let go
            self.script = None
            self.v = [0.0, 0.0, 0.0]
            return
        pos, (roll, pitch, yaw) = pose
        self.v = [(b - a) / dt for a, b in zip(self.p, pos)]
        self.p = list(pos)
        self.roll, self.pitch, self.yaw = roll, pitch, yaw
        self.thrust_g = 0.0

    def _fall(self, dt):
        """No thrust: sit on the ground, or drop to it."""
        self.thrust_g = 0.0
        self.int_v = [0.0, 0.0, 0.0]
        if self.on_ground:
            self.p[2] = GROUND_Z
            self.v = [0.0, 0.0, 0.0]
            if not self.flipped:
                sx, sy = (math.radians(a) for a in self.params.desk_slope_deg)
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                # the surface's slope, seen in the drone's own axes
                self.roll, self.pitch = c * sx + s * sy, -s * sx + c * sy
            return
        self.v[2] -= G * dt
        self.v = [v * (1.0 - 0.5 * dt) for v in self.v]
        self.p = [p + v * dt for p, v in zip(self.p, self.v)]
        if self.p[2] <= GROUND_Z:
            self.p[2] = GROUND_Z

    def _axes(self):
        """The drone's x, y and z axes as vectors in the world."""
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        return ((cy * cp, sy * cp, -sp),
                (cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr),
                (cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr))

    def _air_speed_body(self):
        """Speed through the air along the drone's own x, y, z axes."""
        air = [v - w for v, w in zip(self.v, self.params.wind)]
        return [sum(a * b for a, b in zip(axis, air)) for axis in self._axes()]

    def _drag_body(self):
        """Drag acceleration along the drone's own axes, m/s^2."""
        p = self.params
        spin = math.sqrt(max(self.thrust_g, 0.0))      # rotor speed relative to hover
        u = self._air_speed_body()
        return [-(c * (spin if i < 2 else 1.0) * ui + p.drag_quadratic * abs(ui) * ui)
                for i, (c, ui) in enumerate(zip(p.drag, u))]

    def _fly(self, dt):
        """Firmware-like control, then the physics.

        Position error -> wanted speed (limited to 1.1 m/s, as the firmware
        does) -> wanted tilt (limited to 20 deg) -> the drone tilts with a
        short delay -> thrust and drag move it."""
        p = self.params
        ref_p, _, ref_yaw = self.move.ref(self.t)
        want_a = []
        for i in range(3):
            want_v = max(-1.1, min(1.1, 2.0 * (ref_p[i] - self.est[i])))
            err = want_v - self.v[i]
            self.int_v[i] = max(-2.0, min(2.0, self.int_v[i] + err * dt))
            gain_p, gain_i = (4.3, 1.0) if i < 2 else (6.0, 4.0)
            want_a.append(gain_p * err + gain_i * self.int_v[i])
        # wanted thrust direction, in axes turned with the heading the drone
        # believes it has (a wrong heading estimate sends it the wrong way)
        believed = self._est_yaw()
        c, s = math.cos(believed), math.sin(believed)
        ax, ay = c * want_a[0] + s * want_a[1], -s * want_a[0] + c * want_a[1]
        limit = math.radians(20.0)
        want_pitch = max(-limit, min(limit, math.atan2(ax, G)))
        want_roll = max(-limit, min(limit, -math.atan2(ay, G)))
        blend = 1.0 - math.exp(-dt / 0.08)
        self.roll += blend * (want_roll - self.roll)
        self.pitch += blend * (want_pitch - self.pitch)
        self.yaw += (1.0 - math.exp(-dt / 0.25)) * _wrap(ref_yaw - self._est_yaw())
        upright = max(math.cos(self.roll) * math.cos(self.pitch), 0.3)
        self.thrust_g = max(0.0, min(p.max_thrust_g, (G + want_a[2]) / G / upright))
        # random pushes from the air, slowly varying
        keep = math.exp(-dt / p.gust_tau_s)
        kick = p.gust_ms2 * math.sqrt(1.0 - keep * keep)
        self.gust = [keep * g + kick * self.rng.gauss(0.0, 1.0) for g in self.gust]
        b1, b2, b3 = self._axes()
        drag = self._drag_body()
        acc = [self.thrust_g * G * b3[i] + drag[0] * b1[i] + drag[1] * b2[i]
               + drag[2] * b3[i] + self.gust[i] for i in range(3)]
        acc[2] -= G
        self.v = [v + a * dt for v, a in zip(self.v, acc)]
        self.p = [x + v * dt for x, v in zip(self.p, self.v)]
        if self.p[2] < GROUND_Z:                 # resting on the floor, motors turning
            self.p[2] = GROUND_Z
            self.v = [0.0, 0.0, max(self.v[2], 0.0)]
        self.load_s += self.thrust_g * dt

    def _estimate(self, dt):
        """The drone's own idea of where it is and which way it points."""
        p = self.params
        self.comp_yaw += (self.rates[2] + math.radians(p.gyro_bias_dps[2])) * dt
        if self.estimator != "2":
            return
        if self.internal_positioning:            # CrazySim-like: the estimate is the truth
            self.est = list(self.p)
            return
        fresh = (self.ext_t is not None and self.t - self.ext_t < 0.1
                 and not self.ignore_extpos)
        if fresh:                                # pulled towards what Vicon says
            gain = 1.0 - math.exp(-dt / 0.05)
            self.est = [e + gain * (x - e) for e, x in zip(self.est, self.ext)]
            self.est_bias_v = [0.0, 0.0, 0.0]
        elif self.thrusting:                     # dead reckoning: the error grows
            self.est_bias_v = [b + a * dt for b, a in
                               zip(self.est_bias_v, p.dead_reckoning_drift)]
        self.est = [e + (v + b) * dt for e, v, b in zip(self.est, self.v, self.est_bias_v)]
        self.yaw_err += math.radians(p.yaw_drift_dps) * dt
        keep = math.exp(-dt / 2.0)               # the slow part of the true tilt
        self.kal_lp = [keep * lp + (1.0 - keep) * (true - ref) for lp, true, ref in
                       zip(self.kal_lp, (self.roll, self.pitch), self.kal_ref)]

    # --- what the sensors and logs say ----------------------------------------
    def _attitude_estimate(self):
        """Roll, pitch, yaw (deg, right-handed) as the drone itself estimates."""
        p = self.params
        noise = [self.rng.gauss(0.0, p.att_noise_deg) for _ in range(3)]
        if self.estimator == "2":
            # Follows quick changes exactly; reports only a fraction of steady tilt.
            lost = 1.0 - p.kalman_tilt_gain
            flying = 1.0 if self.thrusting else 0.0
            roll = math.degrees(self.roll - self.kal_ref[0] - lost * self.kal_lp[0]) \
                + flying * p.kalman_tilt_offset_deg[0]
            pitch = math.degrees(self.pitch - self.kal_ref[1] - lost * self.kal_lp[1]) \
                + flying * p.kalman_tilt_offset_deg[1]
            yaw = math.degrees(_wrap(self.yaw + self.yaw_err))
        else:
            settle = math.exp(-(p.boot_age_s + self.t) / p.warmup_s)
            roll = math.degrees(self.roll) + p.imu_tilt_deg[0] + settle * p.warmup_error_deg[0]
            pitch = math.degrees(self.pitch) + p.imu_tilt_deg[1] + settle * p.warmup_error_deg[1]
            yaw = math.degrees(_wrap(self.comp_yaw))
        return roll + noise[0], pitch + noise[1], yaw + noise[2]

    def _accelerometer(self):
        """What the accelerometer reads, in g, along the drone's own axes."""
        p = self.params
        if self.thrusting and not self.no_liftoff and not self.on_ground:
            drag = self._drag_body()               # thrust acts along z only, so x and y
            f = [drag[0] / G, drag[1] / G, self.thrust_g + drag[2] / G]   # read pure drag
        else:                                      # resting: it reads gravity's reaction
            f = [-math.sin(self.pitch), math.cos(self.pitch) * math.sin(self.roll),
                 math.cos(self.pitch) * math.cos(self.roll)]
        off_roll, off_pitch = (math.radians(a) for a in p.imu_tilt_deg)
        f[0] -= off_pitch * f[2]                   # the IMU sits slightly tilted in the drone
        f[1] += off_roll * f[2]
        sigma = p.acc_noise_g * (p.vibration if self.thrust_g > 0.1 else 1.0)
        return [value + self.rng.gauss(0.0, sigma) for value in f]

    def read(self, name):
        """Current value of one log variable (anything unknown reads 0)."""
        p = self.params
        group, _, item = name.partition(".")
        if group == "acc" and item in "xyz":
            return self._accelerometer()["xyz".index(item)]
        if group == "gyro" and item in "xyz":
            i = "xyz".index(item)
            sigma = p.gyro_noise_dps * (p.vibration if self.thrust_g > 0.1 else 1.0)
            return (math.degrees(self.rates[i]) + p.gyro_bias_dps[i]
                    + self.rng.gauss(0.0, sigma))
        if name in ("stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw"):
            roll, pitch, yaw = self._attitude_estimate()
            return {"roll": roll, "pitch": -pitch, "yaw": yaw}[item]   # CF pitch is flipped
        kalman = self.estimator == "2"
        if group in ("stateEstimate", "stateEstimateZ") and item in ("x", "y", "z"):
            value = self.est["xyz".index(item)] if kalman else 0.0
            return 1000.0 * value if group.endswith("Z") else value
        if group in ("stateEstimate", "stateEstimateZ") and item in ("vx", "vy", "vz"):
            value = self.v["xyz".index(item[1])] if kalman else 0.0
            return 1000.0 * value if group.endswith("Z") else value
        if group == "ext_pos":
            return self.ext["XYZ".index(item)]
        if group == "ctrltarget" and item in "xyz":
            return self.move.ref(self.t)[0]["xyz".index(item)] if self.move else 0.0
        if name.startswith("kalman.varP"):
            return 1e-4
        if group == "motor":
            rpm = self._rpm()
            if item.endswith("_rpm"):
                return rpm + (self.rng.gauss(0.0, 30.0) if rpm else 0.0)
            full = 21000.0 * self._vbat() / 4.2    # speed at full command falls with voltage
            return min(65535.0, 65535.0 * (rpm / full) ** 2)
        if name == "pm.vbat":
            return self._vbat() + self.rng.gauss(0.0, 0.005)
        if name == "pm.state":
            return 3 if self._vbat() < 3.35 else 0
        if name == "pm.batteryLevel":
            return max(0.0, min(100.0, (self._vbat() - 3.0) / 1.2 * 100.0))
        if name == "supervisor.info":
            return self.supervisor_info()
        if name == "stabilizer.thrust":
            return 36000.0 * self.thrust_g
        if name == "radio.rssi":
            return 45
        return 0.0

    def _rpm(self):
        if self.thrusting and not self.no_liftoff:
            return self.params.hover_rpm * math.sqrt(max(self.thrust_g, 0.02))
        return 2500.0 if self.armed else 0.0       # armed motors idle

    def _vbat(self):
        p = self.params
        load = self.thrust_g if self.thrusting else (0.05 if self.armed else 0.0)
        return p.battery_v - p.battery_sag_v * load - p.battery_drain_v_per_s * self.load_s

    # --- what Vicon sees ------------------------------------------------------
    def _true_pose(self):
        """(x, y, z, qw, qx, qy, qz) of the Vicon hat right now."""
        hat_roll, hat_pitch = (math.radians(a) for a in self.params.hat_tilt_deg)
        quat = euler_to_quat_wxyz(self.roll + hat_roll, self.pitch + hat_pitch, self.yaw)
        return (*self.p, *quat)

    def vicon_pose(self):
        """(pose, visible) as Vicon reports it now: a little late and noisy."""
        p = self.params
        if self.vicon_repeats is not None:
            return tuple(self.vicon_repeats), self.vicon_visible
        delay = p.vicon_latency_s + p.vicon_extra_delay_s
        while len(self._history) > 1 and self._history[1][0] <= self.t - delay:
            self._history.popleft()
        pose = self._history[0][1] if self._history else self._true_pose()
        if self.vicon_sees is not None:
            pose = self.vicon_sees
        if self.hat_fell_t is not None:          # the hat alone, falling and then lying still
            if self._hat_from is None:
                self._hat_from = pose
            fallen = 0.5 * G * (self.t - self.hat_fell_t) ** 2
            pose = (*self._hat_from[:2], max(GROUND_Z, self._hat_from[2] - fallen),
                    *self._hat_from[3:])
        pos = [x + o + self.rng.gauss(0.0, p.vicon_noise_m)
               for x, o in zip(pose[:3], self.vicon_offset)]
        visible = self.vicon_visible
        if visible and p.vicon_volume is not None:
            visible = all(low <= x <= high for x, (low, high) in zip(pos, p.vicon_volume))
        return (*pos, *pose[3:]), visible

    def _publish(self):
        pose, visible = self.vicon_pose()
        with self.shared.get_lock():
            self.shared[0:7] = pose
            self.shared[7] = 1.0 if visible else 0.0
            self.shared[8] = self.params.vicon_latency_s


# =============================================================================
# The simulated drone, as cflib sees it
# =============================================================================

class SimCrazyflie(FakeCrazyflie):
    """A FakeCrazyflie whose sensors come from a World and which accepts flight
    commands. cflib's real HighLevelCommander and Supervisor objects build the
    packets; send_packet() below decodes them, as the firmware would."""

    STEP_S = 0.004                               # physics step (250 Hz)

    def __init__(self, world=None, **kwargs):
        super().__init__(**kwargs)
        self.world = world or World()
        self.high_level_commander = HighLevelCommander(self)
        self.supervisor = Supervisor(self)
        self.commander = _Forbidden("cf.commander")      # streamed setpoints: never used
        self.link_uri = "fake://dry-run-flying"
        self.param.values["stabilizer"]["estimator"] = self.world.estimator
        for name, value in (("xVelMax", "1.0"), ("yVelMax", "1.0"), ("zVelMax", "1.0")):
            self.param.values["posCtlPid"][name] = value
        self.boot_tick_ms = int(1000 * self.world.params.boot_age_s)

    def send_packet(self, pk, expected_reply=(), resend=False, timeout=0.2):
        if self.link is None or self.world.radio_down:
            return
        data = bytes(pk.data)
        self.packets.append((pk.port, pk.channel, data))
        w = self.world
        if pk.port == CRTPPort.LOGGING and pk.channel == 1:
            self._inbox.put(data)
        elif pk.port == CRTPPort.SUPERVISOR and pk.channel == 1:
            if data[0] == CMD_ARM_SYSTEM:
                w.note("arm" if data[1] else "disarm")
                w.cmd_arm(bool(data[1]))
            elif data[0] == CMD_EMERGENCY_STOP:
                w.note("emergency_stop")
                w.cmd_emergency_stop()
            elif data[0] == CMD_EMERGENCY_STOP_WATCHDOG:
                w.cmd_watchdog()
        elif pk.port == CRTPPort.SETPOINT_HL:
            self._high_level(data)
        elif pk.port in (CRTPPort.COMMANDER, CRTPPort.COMMANDER_GENERIC):
            raise AssertionError("a streamed setpoint was sent; windmap_hw only uses "
                                 "the high-level commander")

    def _high_level(self, data):
        w, command = self.world, data[0]
        hl = HighLevelCommander
        if command == hl.COMMAND_TAKEOFF_2:
            _, _, height, yaw, keep_yaw, duration = struct.unpack("<BBff?f", data)
            w.note("takeoff")
            w.cmd_takeoff(height, duration, None if keep_yaw else yaw)
        elif command == hl.COMMAND_LAND_2:
            _, _, height, yaw, keep_yaw, duration = struct.unpack("<BBff?f", data)
            w.note("land")
            w.cmd_land(height, duration, None if keep_yaw else yaw)
        elif command == hl.COMMAND_GO_TO_2:
            _, _, relative, linear, x, y, z, yaw, duration = struct.unpack("<BBBBfffff", data)
            w.note("go_to")
            w.cmd_go_to(x, y, z, yaw, duration, bool(relative), bool(linear))
        elif command == hl.COMMAND_STOP:
            w.note("stop")
            w.cmd_stop()
        else:
            raise AssertionError(f"high-level command {command} is not simulated")

    def _external_position(self, pos, quat):
        if self.world.radio_down:
            return
        self.extpos_sent.append((time.time(), pos, quat))
        self.world.cmd_extpos(pos)

    def _param_changed(self, name, text):
        w = self.world
        if name == "stabilizer.estimator":
            w.estimator = text
        elif name == "kalman.resetEstimation" and text == "1":
            kalman = self.param.values["kalman"]
            w.cmd_reset_estimator([float(kalman[k]) for k in ("initialX", "initialY", "initialZ")],
                                  float(kalman["initialYaw"]))

    def _signal(self, name, t):
        return self.world.read(name)

    def _run(self):
        last = time.perf_counter()
        t0 = last - self.world.t
        while not self._stop.is_set():
            now = time.perf_counter()
            while now - last >= self.STEP_S:     # catch up in fixed steps
                self.world.step(self.STEP_S)
                last += self.STEP_S
            tick = self.boot_tick_ms + int((now - t0) * 1000)
            self._handle_inbox(tick)
            if not self.world.radio_down:
                for block_id, state in list(self._running.items()):
                    period, due, sent = state
                    if tick < due:
                        continue
                    state[1] = due + period
                    state[2] = sent + 1
                    block = self.log._find_block(block_id)
                    if block is not None:
                        self._emit(block, due, now - t0)
            time.sleep(0.0005)


# =============================================================================
# Offline: fly a plan in simulated time and write the same files, fast
# =============================================================================

class OfflineLink:
    """Stands where flight.LiveLink does, but talks straight to a World and
    lets simulated time run as fast as the computer can. It writes cf.csv,
    cf_slow.csv and vicon.csv in the format the real loggers use, so analysis
    code can be tested on minutes of 'flight' produced in seconds.

    No safety monitor runs here: nothing can go wrong that it would catch.
    """

    STEP_S = 0.004
    interactive = False

    def __init__(self, world, folder, t_host0=1_800_000_000.0, drone_name="simulated",
                 vicon=True, bridge=True):
        self.world = world
        self.folder = folder
        self.bridge = vicon and bridge            # are positions sent to the drone?
        self._t0 = t_host0 - world.t
        self._types = reference_log_types()
        self._logs = [self._open("cf.csv", config.PRESETS["flight"], 10),
                      self._open("cf_slow.csv", config.PRESETS["flight_slow"], 100)]
        self._vicon = None
        if vicon:
            self._vicon = recording.CsvLog(
                folder / "vicon.csv",
                ["t_host", "frame", "latency_s", "valid", "x", "y", "z", "qx", "qy", "qz", "qw"],
                {"file": "WindMap Vicon log, one row per Vicon frame", "vicon": "simulated",
                 "object": drone_name, "notes": recording.notes_for(folder / "x")})
        self._frame = 0
        self._ms = int(round(world.t * 1000))     # simulated milliseconds written so far
        if self.bridge:
            world.estimator = "2"
            self.reset()

    def reset(self):
        """What the bridge does before a flight: restart the drone's filter at
        the Vicon position and heading."""
        self.world.cmd_reset_estimator(self.world.p, self.world.yaw)

    def _open(self, filename, names, period_ms):
        blocks = cflog.pack_blocks(names, self._types)
        meta = {"file": "WindMap drone log, one row per radio packet", "uri": "simulated",
                "rate_hz": f"{1000 / period_ms:g}", "period_ms": period_ms,
                "blocks": len(blocks)}
        meta.update({f"block{i}": " ".join(b) for i, b in enumerate(blocks)})
        meta["types"] = " ".join(f"{n}:{self._types[n]}" for n in names)
        meta["notes"] = recording.notes_for(self.folder / "x")
        log = recording.CsvLog(self.folder / filename, ["t_host", "tick_ms", "block"] + names, meta)
        column = {name: 3 + i for i, name in enumerate(names)}
        whole = {name: self._types[name] != "float" for name in names}
        return log, names, blocks, period_ms, column, whole

    # --- the same calls flight.Flight makes on a live link --------------------
    def now(self):
        return self._t0 + self.world.t

    def position(self):
        return tuple(self.world.p), math.degrees(self.world.yaw)

    def sleep(self, seconds):
        w = self.world
        tick0 = int(1000 * w.params.boot_age_s)
        for _ in range(int(round(seconds / self.STEP_S))):
            if self.bridge:                           # the bridge, every step
                pose, visible = w.vicon_pose()
                if visible:
                    w.cmd_extpos(pose[:3])
            w.step(self.STEP_S)
            ms = int(round(w.t * 1000))
            while self._ms < ms:
                self._ms += 1
                self._write(self._ms, tick0)

    def _write(self, ms, tick0):
        w, t_host = self.world, self._t0 + ms / 1000.0
        for log, names, blocks, period, column, whole in self._logs:
            if ms % period:
                continue
            for index, block in enumerate(blocks):
                row = [f"{t_host:.6f}", tick0 + ms, index] + [""] * len(names)
                for name in block:
                    value = w.read(name)
                    row[column[name]] = int(round(value)) if whole[name] else f"{value:.9g}"
                log.write(row)
        if self._vicon is not None and ms % 5 == 0:   # Vicon at 200 Hz
            pose, visible = w.vicon_pose()
            self._frame += 1
            latency = w.params.vicon_latency_s
            head = [f"{t_host:.6f}", self._frame, f"{latency:.6f}"]
            if visible:
                x, y, z, qw, qx, qy, qz = pose
                self._vicon.write(head + [1] + [f"{v:.6f}" for v in (x, y, z)]
                                  + [f"{v:.7f}" for v in (qx, qy, qz, qw)])
            else:
                self._vicon.write(head + [0] + [""] * 7)

    def arm(self):
        self.world.cmd_arm(True)
        self.sleep(0.5)

    def disarm(self):
        self.world.cmd_arm(False)

    def takeoff(self, height, duration):
        self.world.cmd_takeoff(height, duration)

    def land(self, height, duration):
        self.world.cmd_land(height, duration)

    def go_to(self, x, y, z, yaw_rad, duration, linear=False):
        self.world.cmd_go_to(x, y, z, yaw_rad, duration, linear=linear)

    def stop(self):
        self.world.cmd_stop()

    def confirm_airborne(self, height):
        pass

    def stop_deadman(self):
        pass

    def withhold_positions(self):
        pass

    def close(self):
        for log, *_ in self._logs:
            log.close()
        if self._vicon is not None:
            self._vicon.close()


class OfflineSession:
    """Stands where session.Session does, in simulated time. An experiment's
    steps (operator, record, fly) run on it unchanged and leave a run folder
    that the analysis reads like any other. Minutes of experiment take seconds,
    which is what lets the tests run whole experiments.

        with OfflineSession("e05_hover_baseline", folder) as s:
            s.fly(sequence)
    """
    mode = "dry-run"
    simulated = True

    def __init__(self, experiment, folder, world=None, vicon=True, bridge=True,
                 limits=None, time_scale=1.0, battery="", hat_fit="", notes=""):
        import json
        from datetime import datetime
        from dataclasses import asdict
        from . import arena, drones
        from .safety import Limits
        folder.mkdir(parents=True, exist_ok=True)
        self.experiment, self.run = experiment, folder
        self.world = world or World()
        self.drone, self.room = drones.get(), arena.SIM_ARENA
        self.limits = limits or Limits()
        self.time_scale = time_scale
        self.link = OfflineLink(self.world, folder, drone_name=self.drone.name,
                                vicon=vicon, bridge=bridge)
        self.events = recording.EventLog(folder / "events.csv", {"file": "WindMap events"})
        self.meta = {"experiment": experiment, "run": f"{folder.parent.name}/{folder.name}",
                     "started": datetime.now().isoformat(timespec="seconds"),
                     "mode": "offline simulation", "simulated": True, "battery": battery,
                     "hat_fit": hat_fit, "notes": notes, "drone": self.drone.describe(),
                     "arena": self.room.name, "flight_box": asdict(self.room.box),
                     "limits": asdict(self.limits), "outcome": "completed"}
        self._json = json

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.link.close()
        self.events.close()
        (self.run / "run.json").write_text(self._json.dumps(self.meta, indent=2) + "\n")

    def operator(self, message, sim=None):
        if sim is not None:
            sim(self.world)
        self.link.sleep(0.3)
        self.events.add("operator", message, t0=self.link.now())

    def record(self, seconds, label, kind="rest", **info):
        t0 = self.link.now()
        self.link.sleep(seconds * self.time_scale)
        self.events.add(kind, label, t0=t0, t1=self.link.now(), **info)

    def saved(self, key, default):
        return default

    def fly(self, sequence):
        from .flight import Flight
        if self.link.bridge:
            self.link.reset()
        flight = Flight(self.link, self.room.box, self.limits, self.events, self.time_scale)
        sequence(flight)
        flight.land()
        return True
