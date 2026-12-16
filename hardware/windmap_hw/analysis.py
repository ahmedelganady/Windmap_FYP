"""Tools shared by the analyse.py scripts of the experiments.

    run = analysis.load(folder)          # tables, events and run.json of one run
    hold = analysis.cut(run.cf, t0, t1)  # the rows between two times

Signs and frames used everywhere in the analysis (read this once):

  * World = Vicon's axes, z up. Body = the drone's own axes: x forward, y to
    its left, z up.
  * Roll and pitch signs are easy to get wrong, and the Crazyflie logs pitch
    with the opposite sign to Vicon. So the analysis works with LEAN instead:
    which way the top of the drone is tipped, as two small angles in degrees.
        lean_x > 0   tipped towards its own front (nose down)
        lean_y > 0   tipped towards its own left
    From the drone's log:  lean_x = -stateEstimate.pitch   lean_y = -stateEstimate.roll
    From Vicon:            lean_x = +pitch                 lean_y = -roll
  * A drone flying forward through still air leans forward (lean_x > 0), and
    so does one hovering in a wind that blows from its front.
  * The accelerometer (acc.x, acc.y, acc.z) is logged in g, the gyro in deg/s.

Needs numpy and pandas (the recording side of the package does not).
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, recording

G = 9.81
# Thrust coefficient of one Crazyflie Brushless rotor, from Folk (2026, arXiv
# 2604.00343; their drone weighed 57 g). Not yet checked on this drone: E5 does.
# thrust = K_ETA * (rotor speed in rad/s) ** 2, in newtons.
K_ETA = 4.26e-8
# The firmware reports 65535 rev/min when a motor controller gives it no
# reading. Real rotor speeds are far below that (the hover is expected near
# 16,000; not measured yet), so anything from 50,000 up is "no reading".
RPM_NO_READING = 50000.0
RPM_TO_RAD_S = 2.0 * math.pi / 60.0
RPM = ["motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm"]


# =============================================================================
# Loading a run
# =============================================================================

@dataclass
class Run:
    folder: Path
    cf: pd.DataFrame = None          # fast drone log, one row per 10 ms, column t = laptop time
    slow: pd.DataFrame = None        # slow drone log
    vicon: pd.DataFrame = None       # tracked Vicon frames (None if the run had no Vicon)
    vicon_raw: pd.DataFrame = None   # every Vicon frame, untracked ones included
    events: pd.DataFrame = None      # what the script did, with t0 and t1
    meta: dict = field(default_factory=dict)
    vicon_late_s: float = 0.0        # the time correction applied to Vicon (from E2)
    rpm_note: str = ""               # what was odd about the motor speeds, if anything
    stand_in: bool = False           # True: no Vicon; the drone's own estimate is used instead

    @property
    def has_rpm(self):
        """False if this recording has no usable motor speeds at all."""
        return bool(self.cf["rpm_sum"].notna().any())

    @property
    def simulated(self):
        """False for the real drone, True for our own simulator, "crazysim" for
        CrazySim. (handoff.py keeps a separate file of saved values for each.)"""
        if self.meta.get("mode") == "crazysim":
            return "crazysim"
        return bool(self.meta.get("simulated"))

    @property
    def drone_name(self):
        return self.meta.get("drone", {}).get("name", "unknown")

    @property
    def mass_kg(self):
        return float(self.meta.get("drone", {}).get("mass_kg", "nan"))

    def steps(self, kind=None, label=None):
        """Rows of events.csv, filtered by kind and/or label (a list of dicts)."""
        rows = self.events
        if kind is not None:
            rows = rows[rows.kind == kind]
        if label is not None:
            rows = rows[rows.label == label]
        return rows.to_dict("records")


def find_run(given, experiment, simulated=False):
    """The run folder to analyse: the one named on the command line, or the
    newest run of this experiment."""
    if given:
        folder = Path(given)
        if not (folder / "run.json").exists():
            raise SystemExit(f"{folder} is not a run folder (no run.json in it).")
        try:
            recorded = json.loads((folder / "run.json").read_text()).get("experiment")
        except ValueError:
            raise SystemExit(f"{folder}/run.json cannot be read (cut off?).") from None
        if recorded != experiment:
            raise SystemExit(f"{folder} is a run of '{recorded}', not of '{experiment}'. "
                             "Use that experiment's own analyse.py.")
        return folder
    found = find_runs(experiment, simulated)
    if not found:
        raise SystemExit(f"No {experiment} run found" + (" among the simulated runs."
                         if simulated else ". Give the run folder, or add --dry-run to "
                         "look among the simulated runs."))
    return found[-1]


def find_runs(experiment, simulated=False):
    """Every recorded run of one experiment, oldest first."""
    root = config.DATA_DIR / "_dry_run" if simulated else config.DATA_DIR
    def experiment_of(folder):
        try:
            return json.loads((folder / "run.json").read_text()).get("experiment")
        except (OSError, ValueError):
            return None                       # no run.json, or one that was cut off
    return sorted(p for p in root.glob("20*/*") if experiment_of(p) == experiment)


def load(folder, quiet=False, align=True, need_vicon=False):
    """Read a run folder and add the columns the analysis uses.

    align: shift Vicon's time stamps by the lag experiment E2 measured and
    saved, so that Vicon and the drone's log line up. (E2 itself passes False.)
    need_vicon: stop with one clear sentence if Vicon never tracked the drone.

    A recording that is incomplete (a file missing, empty or cut off) ends in
    one sentence saying which, not in a page of Python.
    """
    from . import handoff
    folder = Path(folder)
    try:
        data = recording.load_run(folder)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, KeyError) as e:
        raise SystemExit(f"{folder} cannot be read: one of its files is empty or cut off "
                         f"({type(e).__name__}: {e}).") from None
    run = Run(folder, cf=data.get("cf"), slow=data.get("slow"), vicon=data.get("vicon"),
              events=data.get("events"), meta=data.get("meta", {}))
    if run.cf is None or run.cf.empty:
        raise SystemExit(f"{folder} has no drone log (cf.csv missing or empty).")
    if run.events is None:
        raise SystemExit(f"{folder} has no events.csv, so the analysis cannot tell which "
                         "part of the recording is which.")
    cf = run.cf
    # Motor speeds. 65535 is the firmware's "no reading"; a simulated firmware
    # may not have the variables at all. Both become "missing", never a number.
    missing = [name for name in RPM if name not in cf]
    for name in missing:
        cf[name] = np.nan
    unread = int((cf[RPM] >= RPM_NO_READING).to_numpy().sum())
    if unread:
        cf[RPM] = cf[RPM].mask(cf[RPM] >= RPM_NO_READING).interpolate(limit=20,
                                                                    limit_area="inside")
    left = int(cf[RPM].isna().to_numpy().sum())
    run.rpm_note = (
        "this firmware does not log motor speeds" if missing else
        "" if not unread else
        "every motor-speed reading in this recording is 'no reading' (65535)"
        if left == cf[RPM].size else
        f"{unread} motor-speed readings were 'no reading' (65535). Gaps of up to 0.2 s were "
        f"filled in from their neighbours; {left} readings stay missing")
    if "stateEstimate.pitch" in cf:
        cf["roll"] = cf["stateEstimate.roll"]
        cf["pitch_rh"] = -cf["stateEstimate.pitch"]          # make it right-handed
        cf["yaw"] = cf["stateEstimate.yaw"]
        cf["lean_x"], cf["lean_y"] = cf["pitch_rh"], -cf["roll"]
    cf["rpm_sum"] = cf[RPM].sum(axis=1, skipna=False)        # missing if any motor is
    if "acc.x" in cf:
        cf["acc_lean_x"], cf["acc_lean_y"] = lean_from_acc(cf["acc.x"], cf["acc.y"], cf["acc.z"])
    if run.vicon is not None and not run.vicon.empty:
        late = handoff.get(run.drone_name, "e02.vicon_late_s", 0.0, run.simulated) if align else 0.0
        run.vicon = run.vicon.drop_duplicates("frame").reset_index(drop=True)
        run.vicon["t"] = frame_times(run.vicon["frame"], run.vicon["t"]) - late
        run.vicon_late_s = late
        run.vicon_raw = run.vicon
        v = run.vicon = run.vicon[run.vicon.valid == 1].reset_index(drop=True)
        v["lean_x"], v["lean_y"] = v["pitch"], -v["roll"]
        add_velocity(v)
    else:
        run.vicon = None
    # A simulator that positions the drone itself (CrazySim) has no Vicon. Its
    # runs are still worth analysing, so the drone's own estimate stands in.
    options = run.meta.get("options", {})
    if run.vicon is None and (run.meta.get("mode") == "crazysim" or options.get("like_crazysim")):
        run.vicon = run.vicon_raw = _own_estimate_as_vicon(cf)
        run.stand_in = run.vicon is not None
    if need_vicon and (run.vicon is None or len(run.vicon) < 10):
        raise SystemExit(f"{folder} has no tracked Vicon frames, and this analysis needs "
                         "Vicon to know where the drone really was.")
    if not quiet:
        m = run.meta
        print(f"Run {m.get('run', folder.name)}   {m.get('experiment', '?')}   "
              f"drone {run.drone_name}   battery '{m.get('battery', '')}'   "
              f"hat fit '{m.get('hat_fit', '')}'   outcome: {m.get('outcome', '?')}")
        if run.simulated:
            print("*** SIMULATED DATA (dry run): these numbers test the code, they say "
                  "nothing about the real drone. ***")
        if run.vicon_late_s:
            print(f"Vicon time stamps moved {1000 * run.vicon_late_s:+.1f} ms earlier "
                  "(the lag measured in E2).")
        if run.rpm_note:
            print(f"Note: {run.rpm_note}.")
        if run.stand_in:
            print("Note: NO VICON in this run (the simulator positions the drone itself). "
                  "The drone's own\n  estimate stands in for Vicon below, so every line that "
                  "compares the drone WITH Vicon\n  compares it with itself and proves nothing. "
                  "Timings, motor and status checks still count.")
    return run


def _own_estimate_as_vicon(cf):
    """The drone's own position and attitude, laid out like a Vicon table.
    None if the recording does not have them."""
    needed = [f"stateEstimateZ.{a}" for a in "xyz"] + ["roll", "pitch_rh", "yaw"]
    if not all(name in cf for name in needed):
        return None
    v = pd.DataFrame({"t": cf.t.to_numpy(), "frame": np.arange(len(cf)), "valid": 1,
                      "x": cf["stateEstimateZ.x"].to_numpy() / 1000.0,      # mm -> m
                      "y": cf["stateEstimateZ.y"].to_numpy() / 1000.0,
                      "z": cf["stateEstimateZ.z"].to_numpy() / 1000.0,
                      "roll": cf.roll.to_numpy(), "pitch": cf.pitch_rh.to_numpy(),
                      "yaw": cf.yaw.to_numpy()})
    v["lean_x"], v["lean_y"] = v["pitch"], -v["roll"]
    add_velocity(v)
    return v


def frame_times(frame, t_arrived):
    """A steady clock for the Vicon frames.

    The cameras take frames at an exactly even rate, but each frame reaches the
    laptop after a network delay that varies by a few milliseconds. Timing the
    frames by arrival would make speeds worked out from them jump about. So
    the frame NUMBER sets the spacing, and the arrival times only set where
    that even clock starts (the same idea as recording.tick_to_host_time).
    """
    frame = np.asarray(frame, dtype=float) - float(np.asarray(frame)[0])
    t_arrived = np.asarray(t_arrived, dtype=float)
    if len(frame) < 10 or frame[-1] <= 0:
        return t_arrived
    period_ms = 1000.0 * (t_arrived[-1] - t_arrived[0]) / frame[-1]
    return recording.tick_to_host_time(frame * period_ms, t_arrived)


def cut(table, t0, t1, skip_start=0.0, skip_end=0.0):
    """Rows of `table` with t between t0 + skip_start and t1 - skip_end."""
    return table[(table.t >= t0 + skip_start) & (table.t <= t1 - skip_end)]


def step_data(run, step, skip_start=0.0, skip_end=0.0):
    """(drone rows, Vicon rows) recorded during one step of events.csv."""
    cf = cut(run.cf, step["t0"], step["t1"], skip_start, skip_end)
    vicon = None if run.vicon is None else cut(run.vicon, step["t0"], step["t1"],
                                               skip_start, skip_end)
    return cf, vicon


# =============================================================================
# Geometry
# =============================================================================

def lean_from_acc(ax, ay, az):
    """Lean (deg) worked out from the accelerometer alone. At rest this is the
    true lean; in steady flight it is the lean that balances the drag."""
    ax, ay, az = (np.asarray(a, dtype=float) for a in (ax, ay, az))
    lean_x = np.degrees(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))    # = pitch_rh
    lean_y = -np.degrees(np.arctan2(ay, az))                            # = -roll
    return lean_x, lean_y


def to_body(x, y, yaw_deg):
    """A world vector (x, y) seen along the drone's forward and left axes."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return c * x + s * y, -s * x + c * y


def to_world(forward, left, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return c * forward - s * left, s * forward + c * left


def add_velocity(vicon, window_s=0.1):
    """Add vx, vy, vz (m/s), ax, ay (m/s^2) and yaw_rate (deg/s) to a Vicon
    table, from positions smoothed over `window_s`."""
    t = vicon.t.to_numpy()
    if len(t) < 5:
        for name in ("vx", "vy", "vz", "ax", "ay", "yaw_rate"):
            vicon[name] = 0.0
        return vicon
    width = max(3, int(round(window_s / np.median(np.diff(t)))) | 1)     # odd
    kernel = np.ones(width) / width

    def smooth(values):
        padded = np.pad(values, width // 2, mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    for axis in "xyz":
        vicon[f"v{axis}"] = np.gradient(smooth(vicon[axis].to_numpy()), t)
    for axis in "xy":
        vicon[f"a{axis}"] = np.gradient(vicon[f"v{axis}"].to_numpy(), t)
    yaw = np.degrees(np.unwrap(np.radians(vicon.yaw.to_numpy())))
    vicon["yaw_rate"] = np.gradient(smooth(yaw), t)
    return vicon


def up_in_body(roll_deg, pitch_deg):
    """The world's "up" direction along the drone's x, y, z axes, for
    right-handed roll and pitch in degrees. A resting accelerometer reads this."""
    r, p = np.radians(roll_deg), np.radians(pitch_deg)
    return -np.sin(p), np.cos(p) * np.sin(r), np.cos(p) * np.cos(r)


def complementary_lean(cf, tau_s=2.0, start=None):
    """Lean worked out from the gyro and accelerometer alone: no Vicon and not
    the firmware's filter. Returns (lean_x, lean_y) in degrees per row of cf.

    The gyro is integrated to follow fast changes, and the result is pulled
    slowly (time constant tau_s) towards what the accelerometer says. This is
    the classic "complementary filter"; it is what an onboard-only attitude
    estimate without any position help looks like.
    """
    t = cf.t.to_numpy()
    gyro = np.radians(cf[["gyro.x", "gyro.y", "gyro.z"]].to_numpy(dtype=float))
    acc = cf[["acc.x", "acc.y", "acc.z"]].to_numpy(dtype=float)
    norm = np.linalg.norm(acc, axis=1)
    norm[norm == 0] = 1.0
    acc = acc / norm[:, None]
    up = np.array(acc[0] if start is None else start, dtype=float)   # "up" in body axes
    out = np.empty((len(t), 3))
    out[0] = up
    for i in range(1, len(t)):
        dt = min(max(t[i] - t[i - 1], 0.0), 0.1)
        wx, wy, wz = gyro[i]
        # a vector fixed in the world, seen from the turning drone: d(up)/dt = up x w
        up = up + dt * np.array([up[1] * wz - up[2] * wy,
                                 up[2] * wx - up[0] * wz,
                                 up[0] * wy - up[1] * wx])
        if np.isfinite(acc[i]).all():
            up = up + (dt / tau_s) * (acc[i] - up)
        up = up / np.linalg.norm(up)
        out[i] = up
    return lean_from_acc(out[:, 0], out[:, 1], out[:, 2])


def onto(t, table, column, max_gap_s=0.05):
    """Values of table[column] at the times t (straight-line interpolation).

    A time further than `max_gap_s` from the nearest row of the table gets NaN
    ("no value"), not a value drawn across the gap: when Vicon loses the drone
    for 15 s, there is nothing to say about those 15 s. None switches this off.
    """
    t = np.asarray(t, dtype=float)
    rows = table.t.to_numpy()
    if len(rows) == 0:
        return np.full(len(t), np.nan)
    values = np.interp(t, rows, table[column].to_numpy())
    if max_gap_s is not None:
        after = np.clip(np.searchsorted(rows, t), 0, len(rows) - 1)
        before = np.clip(after - 1, 0, len(rows) - 1)
        nearest = np.minimum(np.abs(rows[after] - t), np.abs(t - rows[before]))
        values = np.where(nearest > max_gap_s, np.nan, values)
    return values


def mean_angle(deg):
    """Mean of angles in degrees that may wrap at +-180."""
    rad = np.radians(np.asarray(deg, dtype=float))
    return float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))


def angle_diff(a_deg, b_deg):
    """a - b, brought into -180..180."""
    return (np.asarray(a_deg, dtype=float) - b_deg + 180.0) % 360.0 - 180.0


# =============================================================================
# Statistics
# =============================================================================

def noise(values, rate_hz):
    """How noisy a steady signal is.

    std        spread of the individual samples
    std_1s     spread of 1-second averages (what a 1 s wind estimate would see)
    corr_s     for how long the noise stays similar to itself (correlation time)
    n_eff_1s   how many independent samples one second really contains
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    out = {"mean": float("nan"), "std": float("nan"), "std_1s": float("nan"),
           "corr_s": float("nan"), "n_eff_1s": float("nan"), "n": len(x)}
    if len(x) < 10:
        return out
    out["mean"], out["std"] = float(x.mean()), float(x.std(ddof=1))
    per = int(round(rate_hz))
    blocks = len(x) // per
    if blocks >= 3:
        means = x[:blocks * per].reshape(blocks, per).mean(axis=1)
        out["std_1s"] = float(means.std(ddof=1))
    # correlation time: area under the autocorrelation up to its first zero
    d = x - x.mean()
    limit = min(len(d) // 2, int(5 * rate_hz))
    var = float(np.dot(d, d)) / len(d)
    if var > 0 and limit > 2:
        area = 0.5
        for lag in range(1, limit):
            rho = float(np.dot(d[:-lag], d[lag:])) / (len(d) - lag) / var
            if rho <= 0:
                break
            area += rho
        out["corr_s"] = 2.0 * area / rate_hz
        out["n_eff_1s"] = max(1.0, 1.0 / out["corr_s"])
    return out


def block_means(t, values, seconds=1.0):
    """Averages over consecutive blocks of `seconds`. Returns (block mid-times, means)."""
    t, values = np.asarray(t, dtype=float), np.asarray(values, dtype=float)
    if len(t) == 0:
        return np.array([]), np.array([])
    index = ((t - t[0]) // seconds).astype(int)
    keep = np.bincount(index) >= 0.5 * np.bincount(index).max()      # drop a short last block
    sums_t = np.bincount(index, weights=t) / np.maximum(np.bincount(index), 1)
    sums_v = np.bincount(index, weights=values) / np.maximum(np.bincount(index), 1)
    return sums_t[keep], sums_v[keep]


def standard_error(t, values, block_s=2.0):
    """How uncertain the average of a noisy, slowly wandering signal is.
    Samples a few milliseconds apart are not independent, so the spread of
    2-second averages is used, divided by the square root of how many there are."""
    _, means = block_means(t, values, block_s)
    return float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) >= 3 else float("nan")


def fit(columns, y):
    """Least-squares fit of y = sum(coefficient * column). Returns
    (coefficients, their standard errors, spread of what is left over)."""
    X = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    y = np.asarray(y, dtype=float)
    good = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[good], y[good]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    left = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    sigma = float(np.sqrt(left @ left / dof))
    try:
        errors = sigma * np.sqrt(np.diag(np.linalg.inv(X.T @ X)))
    except np.linalg.LinAlgError:
        errors = np.full(X.shape[1], np.nan)
    return coef, errors, sigma


def fit_line(x, y):
    """y = slope * x + intercept. Returns a dict with both, their standard
    errors, and the spread of the points around the line."""
    x = np.asarray(x, dtype=float)
    # The fit is done on x measured from its own average. Fitting raw values
    # such as "minutes since 1970" (30 million, all nearly equal) makes the
    # arithmetic lose the slope altogether and return 0.
    middle = float(np.nanmean(x)) if len(x) else 0.0
    (slope, level), (slope_se, level_se), sigma = fit([x - middle, np.ones_like(x)], y)
    return {"slope": float(slope), "intercept": float(level - slope * middle),
            "slope_se": float(slope_se),
            "intercept_se": float(math.hypot(level_se, middle * slope_se)),
            "scatter": sigma, "n": int(len(x))}


def split_headings(headings_deg, x, y):
    """Separate what turns with the drone from what stays fixed in the room.

    Give one (x, y) pair, measured along the drone's own forward and left
    axes, for each heading it was turned to. Something fixed to the drone (a
    sensor offset) reads the same at every heading; something fixed in the
    room (a sloping floor, a draught) swings round as the drone turns.

    Returns (body_x, body_y, room_x, room_y, leftover): the part fixed to the
    drone, the part fixed in the room (in world axes), and the spread of the
    measurements around that explanation. Needs 3 or more different headings.
    """
    psi = np.radians(np.asarray(headings_deg, dtype=float))
    c, s = np.cos(psi), np.sin(psi)
    one, zero = np.ones_like(psi), np.zeros_like(psi)
    # measured_x =  body_x + cos*room_x + sin*room_y
    # measured_y =  body_y - sin*room_x + cos*room_y
    columns = [np.concatenate([one, zero]), np.concatenate([zero, one]),
               np.concatenate([c, -s]), np.concatenate([s, c])]
    values = np.concatenate([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    coef, _, sigma = fit(columns, values)
    return (*(float(v) for v in coef), sigma)


def time_shift(t_a, a, t_b, b, max_shift_s=0.25, step_s=0.002):
    """By how many seconds signal b lags behind signal a (positive = b is
    late), found by sliding one over the other. Returns (shift, correlation).

    How the answer is picked. Sliding gives a match figure (correlation, +1 =
    identical, -1 = identical but upside down) for every shift tried.
      * Only a PEAK inside the range counts. If the figure is still rising at
        the edge of the range, the true shift is outside it: the shift is then
        NaN ("not found").
      * A back-and-forth motion matches itself upside down half a cycle away,
        so a peak of each kind is usually present. The right-way-up one wins
        unless the upside-down one is clearly better (by more than 0.1).
      * A clearly negative figure therefore means the two signals really do
        run opposite ways (a mirrored axis), or that the true shift is so
        large that only the half-cycle-away match fell inside the range.
    """
    if len(t_a) < 2 or len(t_b) < 2:
        return float("nan"), float("nan")
    lo, hi = max(t_a[0], t_b[0]) + max_shift_s, min(t_a[-1], t_b[-1]) - max_shift_s
    if hi - lo < 2.0:
        return float("nan"), float("nan")
    grid = np.arange(lo, hi, 0.005)
    base = np.interp(grid, t_a, a)
    base = base - base.mean()
    shifts = np.arange(-max_shift_s, max_shift_s + step_s / 2, step_s)
    match = np.zeros(len(shifts))
    for i, shift in enumerate(shifts):
        other = np.interp(grid + shift, t_b, b)
        other = other - other.mean()
        denom = math.sqrt(float(base @ base) * float(other @ other))
        match[i] = float(base @ other) / denom if denom > 0 else 0.0

    def peak(values):
        """Index of the highest point that is a peak inside the range, or None."""
        inside = np.flatnonzero((values[1:-1] >= values[:-2])
                                & (values[1:-1] >= values[2:])) + 1
        inside = inside[values[inside] > 0]
        return int(inside[np.argmax(values[inside])]) if len(inside) else None

    same, opposite = peak(match), peak(-match)
    pick = same
    if same is None or (opposite is not None and -match[opposite] > match[same] + 0.1):
        pick = opposite
    largest = int(np.argmax(np.abs(match)))
    if pick is None or abs(match[pick]) < abs(match[largest]) - 0.1:
        return float("nan"), float(match[largest])      # the best match is at the edge
    return float(shifts[pick]), float(match[pick])


# =============================================================================
# Physics checks
# =============================================================================

def thrust_from_rpm(rpm_per_motor, k_eta=K_ETA):
    """Total thrust in newtons from the four rotor speeds in rev/min."""
    omega = np.asarray(rpm_per_motor, dtype=float) * RPM_TO_RAD_S       # rad/s
    return float(k_eta * np.sum(omega ** 2))


def hover_thrust_check(rpm_per_motor, mass_kg, k_eta=K_ETA, tolerance=0.10):
    """Does the measured hover rotor speed carry the drone's weight?

    In a hover the thrust equals the weight:  m g = k_eta * sum(omega^2).
    Returns a dict; `ok` is False if thrust and weight differ by more than
    `tolerance` (10 %), which points at a wrong mass, a wrong k_eta for these
    propellers, or rotor speeds that are not what the log claims.
    """
    thrust = thrust_from_rpm(rpm_per_motor, k_eta)
    weight = mass_kg * G
    omega_expected = math.sqrt(weight / (4.0 * k_eta))                  # rad/s per rotor
    return {"thrust_n": thrust, "weight_n": weight, "ratio": thrust / weight,
            "rpm_mean": float(np.mean(rpm_per_motor)),
            "rpm_expected": omega_expected / RPM_TO_RAD_S,
            "ok": abs(thrust / weight - 1.0) <= tolerance}


# =============================================================================
# Drag: how the drone responds to airspeed (E6, E7)
# =============================================================================
#
# The model, per body axis (x = forward, y = left):
#
#     signal = k * airspeed * spin + offset          (+ q * airspeed * |airspeed|)
#
#   airspeed  speed through the air along that axis, m/s. In still air this is
#             the ground speed, which Vicon measures.
#   spin      rotor speed relative to hover (drag on a rotor grows with its speed)
#   k         drag per unit mass at hover rotor speed, 1/s. THE number E6 is after.
#   signal    in m/s^2, measured one of four ways, see WAYS below.
#
# Where each signal comes from. A drone tilts for two reasons: to push against
# drag, and to speed up or slow down. So
#     g x tan(tilt) = drag per unit mass + acceleration.
# For the two ways that use Vicon, the acceleration Vicon measured is taken
# off, leaving the drag. The accelerometer needs no such correction: thrust
# acts straight along the drone's z axis, so along x and y it feels only the
# drag, whether the drone is accelerating or not. The "imu" way has no Vicon
# at all, so nothing can be taken off: it is only right in steady flight, and
# after every speed change it is wrong for a few seconds (it cannot tell
# acceleration from tilt).

WAYS = {
    "vicon":   "tilt from Vicon, less Vicon's acceleration (the reference; arena only)",
    "onboard": "tilt from the drone's own filter (which gets Vicon positions), less Vicon's acceleration",
    "imu":     "tilt recomputed from gyro and accelerometer only, no Vicon at all",
    "acc":     "accelerometer only, no attitude and no Vicon",
}


def add_drag_signals(run):
    """Add to run.cf, per row: the body-frame airspeed (u_x, u_y, from Vicon,
    valid in still air), the four signals for each axis as sig_<way>_x /
    sig_<way>_y in m/s^2, and yaw_error: the drone's own heading minus
    Vicon's, in degrees."""
    cf, vicon = run.cf, run.vicon
    yaw = np.degrees(np.unwrap(np.radians(vicon.yaw.to_numpy())))
    yaw_cf = np.interp(cf.t, vicon.t, yaw)
    vx, vy = onto(cf.t, vicon, "vx"), onto(cf.t, vicon, "vy")
    cf["u_x"], cf["u_y"] = to_body(vx, vy, yaw_cf)
    cf["speed"] = np.hypot(vx, vy)
    # How far the heading the drone believes is from the one Vicon sees (no
    # value where Vicon had lost the drone, as for the speeds above).
    cf["yaw_error"] = np.where(np.isfinite(vx), angle_diff(cf.yaw.to_numpy(), yaw_cf), np.nan)
    # the drone's acceleration along its own axes, from Vicon
    acc_x, acc_y = to_body(onto(cf.t, vicon, "ax"), onto(cf.t, vicon, "ay"), yaw_cf)
    imu_x, imu_y = complementary_lean(cf)
    leans = {"vicon": (onto(cf.t, vicon, "lean_x"), onto(cf.t, vicon, "lean_y"), 1.0),
             "onboard": (cf.lean_x.to_numpy(), cf.lean_y.to_numpy(), 1.0),
             "imu": (imu_x, imu_y, 0.0)}             # no Vicon: nothing taken off
    for way, (lean_x, lean_y, vicon_helps) in leans.items():
        cf[f"sig_{way}_x"] = G * np.tan(np.radians(lean_x)) - vicon_helps * acc_x
        cf[f"sig_{way}_y"] = G * np.tan(np.radians(lean_y)) - vicon_helps * acc_y
    cf["sig_acc_x"] = -G * cf["acc.x"]          # drag pushes back: forward flight reads acc.x < 0
    cf["sig_acc_y"] = -G * cf["acc.y"]
    return cf


def steady_part(rows, speed_ms, tolerance=0.10, floor_ms=0.04, min_s=0.4):
    """The longest unbroken stretch of `rows` in which the speed stays within
    `tolerance` (10 %, and never tighter than floor_ms) of the commanded speed.
    Returns those rows, or None if the stretch is shorter than min_s."""
    allowed = max(tolerance * speed_ms, floor_ms)
    good = (np.abs(rows.speed.to_numpy() - speed_ms) <= allowed).astype(int)
    if not good.any():
        return None
    edges = np.diff(np.concatenate([[0], good, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    longest = int(np.argmax(ends - starts))
    part = rows.iloc[starts[longest]:ends[longest]]
    if len(part) < 2 or part.t.iloc[-1] - part.t.iloc[0] < min_s:
        return None
    return part


def drag_points(run, steps, hover_rpm_sum, window_s=None):
    """One row per steady stretch of each step in `steps` (events of kind
    "line" or "hold"): mean airspeed, spin, signals and heading error. With
    window_s, each stretch is cut into pieces of that length instead (one row
    per piece). A step with no steady stretch gets a row with seconds = 0 and
    no values.

    hover_rpm_sum is the sum of the four motor speeds in the hover: "spin" is
    measured against it. Give None when the recording has no motor speeds:
    spin is then taken as 1 (hover rotor speed) throughout.
    """
    names = ["label", "speed_cmd", "t", "seconds", "u_x", "u_y", "spin", "vbat", "yaw_error"]
    names += [f"{way}_{axis}" for way in WAYS for axis in "xy"]
    rows = []
    for step in steps:
        cf = cut(run.cf, step["t0"], step["t1"])
        speed = float(step["info"].get("speed", 0.0)) if step["kind"] == "line" else 0.0
        part = steady_part(cf, speed) if step["kind"] == "line" else cf
        if part is None or len(part) < 5:
            rows.append({"label": step["label"], "speed_cmd": speed, "seconds": 0.0})
            continue
        pieces = [part]
        if window_s:
            n = int((part.t.iloc[-1] - part.t.iloc[0]) // window_s)
            per = int(round(window_s * 100))
            pieces = [part.iloc[i * per:(i + 1) * per] for i in range(n)]
        for piece in pieces:
            row = {"label": step["label"], "speed_cmd": speed, "t": float(piece.t.mean()),
                   "seconds": float(piece.t.iloc[-1] - piece.t.iloc[0]),
                   "u_x": float(piece.u_x.mean()), "u_y": float(piece.u_y.mean()),
                   "spin": (1.0 if hover_rpm_sum is None
                            else float(piece.rpm_sum.mean()) / hover_rpm_sum),
                   "vbat": float(piece["pm.vbat"].mean()),
                   "yaw_error": float(piece.yaw_error.mean())}
            for way in WAYS:
                for axis in "xy":
                    row[f"{way}_{axis}"] = float(piece[f"sig_{way}_{axis}"].mean())
            rows.append(row)
    # The same columns whatever was found, so an empty table can still be used.
    table = pd.DataFrame(rows, columns=names)
    table[names[1:]] = table[names[1:]].astype(float)
    return table


def leave_one_out(columns, y):
    """Standard errors for a least-squares fit whose points are NOT equally noisy.

    The usual formula (in fit() above) takes every point to have the same
    scatter. Speed passes do not: a fast pass is short, so its average is
    noisier than a slow one's, and the fast passes are the ones that pin the
    slope down. The usual formula then quotes too small an error.

    Here each point is left out in turn and the fit repeated. How far the
    coefficients move shows how much they hang on single points, whatever the
    noise of each (this is called the jackknife). It still takes the points to
    be independent of each other. Returns one standard error per coefficient,
    or NaN when there are fewer than two more points than coefficients.
    """
    X = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < X.shape[1] + 2:
        return np.full(X.shape[1], np.nan)
    fits = np.array([np.linalg.lstsq(np.delete(X, i, axis=0), np.delete(y, i), rcond=None)[0]
                     for i in range(n)])
    return np.sqrt((n - 1) / n * np.sum((fits - fits.mean(axis=0)) ** 2, axis=0))


def fit_drag(u, spin, signal):
    """Fit signal = k * u * spin + offset, and again with an added q * u * |u|.

    Give one point per steady pass and per hover. Points without a value are
    left out. Returns a dict:
      k, k_se, offset, offset_se     the straight-line fit and its standard errors
      scatter                        spread of the points around it, m/s^2
      rmse_ms                        the same spread as an airspeed error, m/s
      q, q_se, q_t                   the curved term, its standard error and their
                                     ratio: a large |q_t| means the response is
                                     measurably NOT a straight line in this range
      k_curved, scatter_curved       the fit with the curved term included
      speed_min, speed_max, n        the airspeeds the fit covers, and how many points

    The standard errors come from leave_one_out() above, because the passes
    are not equally noisy. Anything that cannot be worked out is NaN: all of
    it with fewer than 3 points or a single speed, the standard errors with
    fewer than 4 points (5 for the curved term).
    """
    u, spin, signal = (np.asarray(a, dtype=float) for a in (u, spin, signal))
    good = np.isfinite(u) & np.isfinite(spin) & np.isfinite(signal)
    u, spin, signal = u[good], spin[good], signal[good]
    out = {name: float("nan") for name in (
        "k", "k_se", "offset", "offset_se", "scatter", "rmse_ms", "q", "q_se", "q_t",
        "k_curved", "offset_curved", "scatter_curved", "speed_min", "speed_max")}
    out["n"] = int(len(u))
    if len(u) < 3 or np.ptp(u * spin) == 0:
        return out
    one = np.ones_like(u)
    (k, c), _, scatter = fit([u * spin, one], signal)
    k_se, c_se = leave_one_out([u * spin, one], signal)
    out.update(k=float(k), k_se=float(k_se), offset=float(c), offset_se=float(c_se),
               scatter=scatter, speed_min=float(np.min(np.abs(u))),
               speed_max=float(np.max(np.abs(u))))
    if k != 0:
        estimate = (signal - c) / (k * spin)
        out["rmse_ms"] = float(np.sqrt(np.mean((estimate - u) ** 2)))
    if len(u) >= 4:
        curved = [u * spin, u * np.abs(u), one]
        (k2, q, c2), _, scatter2 = fit(curved, signal)
        q_se = float(leave_one_out(curved, signal)[1])
        out.update(q=float(q), q_se=q_se, q_t=float(q / q_se) if q_se > 0 else float("nan"),
                   k_curved=float(k2), offset_curved=float(c2), scatter_curved=scatter2)
    return out


def airspeed_from(signal, spin, k, offset):
    """Turn a signal back into airspeed along one axis (the straight-line model)."""
    return (np.asarray(signal, dtype=float) - offset) / (k * np.asarray(spin, dtype=float))


def rmse(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else float("nan")


# =============================================================================
# Hover summary (used by E4, E5 and later)
# =============================================================================

def hover_stats(run, step, skip_start=3.0, skip_end=0.5):
    """Averages over one hold: where the drone was, how it leaned, what the
    sensors and motors read. Lean values are in degrees along the drone's own
    forward (x) and left (y) axes."""
    cf, vicon = step_data(run, step, skip_start, skip_end)
    if len(cf) < 50:
        return None                       # under half a second of data: nothing to average
    out = {"label": step["label"], "seconds": float(len(cf)) / 100.0, "t_mid": float(cf.t.mean())}
    target = step["info"]
    for name in ("yaw_error_deg", "hold_rms_m", "height_error_m", "estimate_rms_m", "speed_ms",
                 "vicon_lean_x", "vicon_lean_y", "vicon_lean_x_se", "vicon_lean_y_se",
                 "x", "y", "z"):
        out[name] = float("nan")          # stays so if Vicon did not see this stretch
    for name in ("lean_x", "lean_y", "acc_lean_x", "acc_lean_y", "acc.x", "acc.y", "acc.z",
                 "gyro.x", "gyro.y", "gyro.z", "rpm_sum", "pm.vbat"):
        if name in cf:
            out[name] = float(cf[name].mean())
    for name in ("lean_x", "lean_y", "acc_lean_x", "acc_lean_y"):
        out[name + "_se"] = standard_error(cf.t, cf[name])
    out["rpm"] = [float(cf[name].mean()) for name in RPM]
    out["motor_cmd"] = float(cf[["motor.m1", "motor.m2", "motor.m3", "motor.m4"]].mean().mean())
    out["own_yaw"] = mean_angle(cf.yaw)
    if vicon is not None and len(vicon) > 10:
        out["yaw"] = mean_angle(vicon.yaw)
        out["vicon_lean_x"], out["vicon_lean_y"] = float(vicon.lean_x.mean()), float(vicon.lean_y.mean())
        out["vicon_lean_x_se"] = standard_error(vicon.t, vicon.lean_x)
        out["vicon_lean_y_se"] = standard_error(vicon.t, vicon.lean_y)
        out["x"], out["y"], out["z"] = (float(vicon[a].mean()) for a in "xyz")
        dx, dy = vicon.x - target.get("x", out["x"]), vicon.y - target.get("y", out["y"])
        out["hold_rms_m"] = float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))
        out["height_error_m"] = out["z"] - target.get("z", out["z"])
        out["speed_ms"] = float(np.hypot(vicon.vx, vicon.vy).mean())
        est = [onto(vicon.t, cf, f"stateEstimateZ.{a}") / 1000.0 for a in "xyz"]
        out["estimate_rms_m"] = float(np.sqrt(np.nanmean(sum((e - vicon[a]) ** 2
                                                             for e, a in zip(est, "xyz")))))
        out["yaw_error_deg"] = float(angle_diff(out["own_yaw"], out["yaw"]))
    else:
        out["yaw"] = out["own_yaw"]
    return out


# =============================================================================
# What happened when (used by the E4 checks)
# =============================================================================

def flag(cf, name):
    """One of the drone's status flags (see drone.SUPERVISOR_BITS) as a
    True/False column, e.g. flag(cf, "armed")."""
    from .drone import SUPERVISOR_BITS
    bit = SUPERVISOR_BITS.index(name)
    return (cf["supervisor.info"].fillna(0).astype(int).to_numpy() >> bit) & 1 == 1


def motors_off_after(cf, t, below_rpm=300.0):
    """The first time at or after `t` at which all four motors are (nearly)
    stopped. NaN if they never are."""
    later = cf[cf.t >= t]
    if later[RPM].notna().any().any():
        stopped = later[RPM].max(axis=1) < below_rpm
    else:                                 # no motor speeds logged: use the commands
        stopped = later[["motor.m1", "motor.m2", "motor.m3", "motor.m4"]].max(axis=1) <= 0
    return float(later.t[stopped].iloc[0]) if stopped.any() else float("nan")


def settle_time(t, error, band):
    """Seconds from t[0] until |error| stays inside `band` for good. 0 if it
    is inside from the start; NaN if it is still outside at the end."""
    t, outside = np.asarray(t, dtype=float), np.abs(np.asarray(error, dtype=float)) > band
    if not outside.any():
        return 0.0
    last = np.flatnonzero(outside)[-1]
    return float("nan") if last == len(t) - 1 else float(t[last + 1] - t[0])


def safety_events(run):
    """The safety monitor's actions in this run: a list of (time, action, reason)."""
    return [(s["t0"], s["label"], s["info"].get("reason", "")) for s in run.steps(kind="safety")]


# =============================================================================
# Reporting
# =============================================================================

class Report:
    """Collects PASS / CHECK lines and prints them the same way everywhere."""

    def __init__(self):
        self.failed = []

    def gate(self, name, ok, detail):
        print(f"  [{'PASS' if ok else 'CHECK'}] {name}: {detail}")
        if not ok:
            self.failed.append(name)
        return ok

    def note(self, text):
        print(f"  {text}")

    def verdict(self, what="this run"):
        if self.failed:
            print(f"\nRESULT: {len(self.failed)} item(s) to look at before relying on "
                  f"{what}: " + ", ".join(self.failed))
        else:
            print(f"\nRESULT: every check passed for {what}.")
        return not self.failed


def section(title):
    print(f"\n--- {title} " + "-" * max(3, 70 - len(title)))


def analysis_parser(doc):
    """The options every analyse.py takes."""
    import argparse
    p = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    p.add_argument("run", nargs="?", help="run folder (default: the newest run of this experiment)")
    p.add_argument("--dry-run", action="store_true",
                   help="look for the newest simulated run instead of a real one")
    p.add_argument("--save", action="store_true",
                   help="keep the values for later experiments in hardware/calibration/")
    p.add_argument("--force", action="store_true",
                   help="with --save: save even though some checks did not pass")
    return p


def finish(run, experiment, values, report, args, must_complete=True):
    """The end of every analyse.py: verdict, the values for later experiments,
    and (only with --save) writing them to the drone's calibration file.

    must_complete: a run that was stopped early counts as a failed check.
    (False for the E4 drills, which end early on purpose.)

    A value that could not be worked out (NaN) is never saved, forced or not:
    later scripts read these values as numbers.
    """
    from . import handoff
    outcome = run.meta.get("outcome", "unknown")
    if must_complete and outcome != "completed":
        report.gate("the run finished", False, f"it ended as: {outcome}")
    silent = run.meta.get("log_silent_s") or 0.0
    if silent > 0.5:              # the lost-packet count cannot see this: it counts
        report.gate("the drone's log ran to the end", False,      # gaps BETWEEN packets
                    f"nothing arrived from the drone in the last {silent:.1f} s of the "
                    "run (radio link lost?)")
    ok = report.verdict()
    handoff.show(values)
    bad = handoff.not_numbers(values)
    if bad:
        print(f"\nCould not be worked out, so never saved: {', '.join(bad)}")
    keep = {key: value for key, value in values.items() if key not in bad}
    where = handoff.file_for(run.drone_name, run.simulated)
    if not args.save:
        print(f"\nNot saved. Add --save to keep these values in {where}")
    elif (bad or not ok) and not args.force:
        print("\nNOT SAVED: " + ("some checks did not pass" if not ok else
                                 "some values could not be worked out")
              + ". Look at them first; use --save --force to save the rest anyway.")
    else:
        handoff.save(run.drone_name, experiment, keep, run.meta, run.simulated,
                     forced=bool(bad or not ok))
        print(f"\nSaved to {where}" + ("  (simulated values, kept apart from real ones)"
                                       if run.simulated else ""))
    return ok and not bad
