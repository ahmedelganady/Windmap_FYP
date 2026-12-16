"""E5 analysis: offsets, noise, room draught, motor speed and drift in a still-air hover.

WHAT IT IS FOR
    Turns an E5 hover flight into the still-air reference a wind estimator
    needs, and into the numbers the speed experiment (E6) is designed from:
    how well the drone holds position and heading, how noisy a one-second
    tilt reading is, how still the room is, and what the tilt and
    accelerometer read at zero airspeed.

HOW IT RUNS
    python experiments/e05_hover_baseline/analyse.py [run folder] [--save]
    It works on either sweep (heading or height) and says which it found.
    Save every good run: the saved history is what shows repeatability across
    batteries, days and hat refits.

WHAT IT RECORDS
    Nothing new. With --save, the values at the end and a history entry
    (with this run's battery, hat fit and date) go into
    hardware/calibration/<drone>.json.

WHAT TO EXPECT
    Position hold under 5 cm. The drone's own heading creeping against
    Vicon's by less than 2.5 degrees a minute. A room draught under 0.1 m/s.
    Thrust worked out from the motor speeds within 10 % of the drone's
    weight. Start and end of the flight agreeing to within 0.05 degrees plus
    three times their own uncertainty. All of these limits are starting values.

    The draught is worked out from the ACCELEROMETER. Thrust acts straight
    along the drone's own z axis, so sideways the accelerometer feels only
    the push of the air, whichever way anyone thinks is "up". Vicon's tilt
    is measured from Vicon's own "up": if that is 0.35 degrees away from true
    vertical, a level drone looks tilted and Vicon's tilt shows a 0.1 m/s
    draught that is not there (at the assumed drag). Both figures are
    printed, and so is the difference between them in degrees, which is that
    error in Vicon's "up".
    The lean is turned into wind speed with the drag E6 measured for each
    axis, or with an ASSUMED figure until E6 has been saved. The draught line
    says which was used.

WARNING SIGNS
    "room draught" CHECK: the air is moving; find out why before any speed
    or wind measurement.
    "heading creep" CHECK: the drone's own heading is sliding away from
    Vicon's fast enough to matter within one flight (the safety monitor
    lands the drone when the two are 20 degrees apart).
    "thrust matches weight" CHECK: the mass in the drone profile, the
    thrust constant, or the motor speed readings are wrong. Sort this out
    before using motor speed in any model. "no reading" there means the
    recording has no motor speeds at all.
    A large start-to-end change: the sensors were still warming up. Wait
    longer after power-on (see E1) or fly a warm-up hover first.
    A hover "too short to analyse", or one Vicon did not see: that part of
    the flight is missing from the results. The rest is still worked out.
"""
# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools, and the store of saved results.
from windmap_hw import analysis, handoff
from windmap_hw.analysis import G, section

EXPERIMENT = "e05_hover_baseline"
# Drag per unit mass, 1/s, used ONLY to express tilts as an equivalent wind
# speed until E6 has measured the real value. A GUESS, not a measurement: my
# reading of published Crazyflie Brushless models puts it between 0.5 and
# 0.75, but the Crazyflie 2.0 entry in simulations/windmap/airframes.py works
# out at 0.24. So wind speeds quoted with it may be out by a factor of 2 to 3.
K_PROVISIONAL = 0.6
SKIP_S = 3.0              # left out at the start of each hover, while it settles
SKIP_END_S = 0.5          # left out at the end of each hover
NOISE_MIN_S = 10.0        # a hover needs this much data to give noise figures

# The pass numbers. Starting values: tighten them once real flights show what is normal.
HOLD_RMS_M = 0.05         # sideways wander while hovering
# How fast the drone's own heading may slide away from Vicon's. The safety
# monitor lands the drone at 20 degrees of heading error, and the longest
# flight it allows is 4 minutes. At 2.5 degrees a minute the error after such
# a flight is 10 degrees: half of what would end it.
HEADING_CREEP_DEG_PER_MIN = 2.5
DRAUGHT_MS = 0.1          # air movement in the room
HEADINGS_LEFT_OVER_DEG = 0.15   # what "fixed to the drone + fixed in the room" may leave unexplained
THRUST_TOLERANCE = 0.10   # thrust from the motor speeds against the weight, as a fraction
HEIGHT_RPM_PCT = 2.0      # change of motor speed with height
HEIGHT_TILT_DEG = 0.3     # change of tilt with height
# Start of the flight against the end: a change counts as drift only if it is
# larger than this floor plus this many times its own uncertainty.
DRIFT_FLOOR_DEG = 0.05
DRIFT_SIGMAS = 3.0

MOTOR_COMMANDS = ["motor.m1", "motor.m2", "motor.m3", "motor.m4"]


def _num(value, digits=3, sign=False):
    """A number as text. Never "-0.00", and "not known" where there is no value."""
    if value is None or not np.isfinite(value):
        return "not known"
    value = round(float(value), digits) + 0.0          # (+ 0.0 turns -0.0 into 0.0)
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _round(value, digits):
    """Rounded for the values block (and -0.0 turned into 0.0)."""
    return round(float(value), digits) + 0.0


def _keep(values, key, value, unit, used_by):
    """Add a value for later experiments, unless it could not be worked out:
    a missing number is never shown or saved as if it were a value."""
    if np.isfinite(np.atleast_1d(np.asarray(value, dtype=float))).all():
        values[key] = (value, unit, used_by)


def analyse(run):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    holds = [h for h in run.steps(kind="hold") if h["label"].startswith(("heading_", "height_"))]
    if len(holds) < 2:
        raise SystemExit("This run has fewer than two hovers: the flight ended early.")
    sweep = holds[0]["info"].get("sweep", "heading")
    print(f"Sweep: {sweep}")
    # One summary per hover. A hover with next to nothing left, once the
    # settling time is skipped, cannot be averaged: it is reported and left out.
    stats = []
    for hold in holds:
        summary = analysis.hover_stats(run, hold, skip_start=SKIP_S, skip_end=SKIP_END_S)
        if summary is None:
            report.gate(f"hover '{hold['label']}'", False,
                        f"too short to analyse: it lasted {hold['t1'] - hold['t0']:.1f} s, and "
                        f"the first {SKIP_S:g} s and the last {SKIP_END_S:g} s are left out")
        else:
            stats.append(summary)
    if len(stats) < 2:
        raise SystemExit(("Only one" if stats else "None") + f" of the {len(holds)} hovers in "
                         "this run is long enough to analyse, so there is nothing to compare. "
                         "Was the flight cut short, or flown with --quick?")
    values = {}

    _position_hold(report, values, stats)
    if sweep == "heading":
        _headings(run, report, values, stats)
    else:
        _heights(run, report, values, stats, holds[0]["label"])
    _noise(run, report, values, holds)
    _motors(run, report, values, holds, stats)
    _start_against_end(report, values, holds, stats)
    _history(run, values)
    return values, report


# --- 1. position hold and heading ---------------------------------------------------

def _position_hold(report, values, stats):
    section("Position hold")
    seen = [s for s in stats if np.isfinite(s["hold_rms_m"])]
    for s in stats:
        if not np.isfinite(s["hold_rms_m"]):
            report.note(f"{s['label']:17s} Vicon did not see the drone during this hover")
            continue
        report.note(f"{s['label']:17s} sideways {100 * s['hold_rms_m']:4.1f} cm RMS   height "
                    f"{_num(100 * s['height_error_m'], 1, sign=True):>5s} cm   own position "
                    f"{_num(100 * s['estimate_rms_m'], 1):>4s} cm from Vicon   heading "
                    f"{_num(s['yaw_error_deg'], 1, sign=True):>5s} deg from Vicon")
    if len(seen) < len(stats):
        missing = ", ".join(s["label"] for s in stats if not np.isfinite(s["hold_rms_m"]))
        report.gate("Vicon saw every hover", False,
                    f"not during {missing}: position, heading and Vicon tilt are not known there")
    if not seen:
        report.gate("holds position", False, "not known: Vicon did not see any of the hovers")
        report.gate("heading creep", False, "not known: Vicon did not see any of the hovers")
        return
    hold = max(s["hold_rms_m"] for s in seen)
    report.gate("holds position", hold < HOLD_RMS_M,
                f"worst {100 * hold:.1f} cm RMS (limit {100 * HOLD_RMS_M:g})")
    _keep(values, "e05.hold_rms_m", _round(hold, 4), "m",
          "E6 design: margin at the lane ends (shown by E6 --plan)")
    # Heading creep: a straight line through "heading error against time".
    if len(seen) < 2:
        report.gate("heading creep", False, "not known: Vicon saw only one hover")
        return
    line = analysis.fit_line([s["t_mid"] / 60.0 for s in seen],
                             [s["yaw_error_deg"] for s in seen])
    creep = line["slope"]
    unsure = f" +-{line['slope_se']:.2f}" if len(seen) >= 3 and np.isfinite(line["slope_se"]) else ""
    report.gate("heading creep", abs(creep) < HEADING_CREEP_DEG_PER_MIN,
                f"the drone's own heading creeps {_num(creep, 2, sign=True)}{unsure} deg per "
                f"minute against Vicon (limit {HEADING_CREEP_DEG_PER_MIN:g}: 10 deg after a "
                "4 minute flight; the safety monitor lands the drone at 20)"
                if np.isfinite(creep) else "could not be worked out from these hovers")
    _keep(values, "e05.heading_creep_deg_per_min", _round(creep, 3), "deg/min",
          "E6 design: how long a flight can be before heading is off")


# --- 2a. the heading sweep --------------------------------------------------------------

def _drag_per_mass(run, way):
    """The drag used to turn a lean into wind speed: (forward k, sideways k,
    where they came from). E6's values for this way of measuring if they are
    saved, else the placeholder for both axes."""
    saved = [handoff.get(run.drone_name, f"e06.{way}_{axis}", None, run.simulated) for axis in "xy"]
    try:
        k_x, k_y = float(saved[0][0]), float(saved[1][0])        # each is [k, offset]
    except (TypeError, IndexError, ValueError):
        k_x = k_y = float("nan")
    if k_x > 0 and k_y > 0:
        return k_x, k_y, f"k = {k_x:.2f} forward, {k_y:.2f} sideways (1/s) from E6"
    return K_PROVISIONAL, K_PROVISIONAL, f"an assumed k = {K_PROVISIONAL} 1/s for both axes"


def _room_air(headings, lean_x, lean_y, k_x, k_y):
    """Air movement in the room (m/s along Vicon's x and y) from the lean, in
    degrees, at several headings.

    Each lean is first turned into the airspeed that would cause it along
    that axis of the drone: airspeed = g x tan(lean) / k, with that axis's
    own k. split_headings then separates the part that turns with the drone
    (a sensor offset) from the part that stays with the room. That part is
    the drone's speed through the air, so the air moves the opposite way.
    """
    u_x = G * np.tan(np.radians(np.asarray(lean_x, dtype=float))) / k_x
    u_y = G * np.tan(np.radians(np.asarray(lean_y, dtype=float))) / k_y
    _, _, room_x, room_y, _ = analysis.split_headings(headings, u_x, u_y)
    return -room_x + 0.0, -room_y + 0.0


def _headings(run, report, values, stats):
    section("Tilt at four headings: the drone's own offset against the room's air")
    four = [s for s in stats if not s["label"].endswith("_again")]
    if len(four) < 4:
        report.gate("four headings flown", False,
                    f"only {len(four)} usable: the flight ended early, or a hover was too short")
        return
    headings = [s["yaw"] for s in four]
    # For each way of measuring the lean: the part that turns with the drone
    # and the part that stays with the room, both in degrees.
    parts, left_over = {}, {}
    for name, words in (("vicon_lean", "Vicon"), ("lean", "onboard"), ("acc_lean", "accelerometer")):
        lean_x, lean_y = [s[f"{name}_x"] for s in four], [s[f"{name}_y"] for s in four]
        if np.isfinite(lean_x).sum() < 3 or np.isfinite(lean_y).sum() < 3:
            parts[name] = None
            report.note(f"{words:14s} not known at three or more headings: left out")
            continue
        parts[name] = analysis.split_headings(headings, lean_x, lean_y)
        bx, by, rx, ry, left_over[words] = parts[name]
        report.note(f"{words:14s} turns with the drone {_num(bx, 3, True)}, {_num(by, 3, True)} "
                    f"deg (front, left)   stays with the room {_num(rx, 3, True)}, "
                    f"{_num(ry, 3, True)} deg   left over {left_over[words]:.3f}")
    v, o, a = parts["vicon_lean"], parts["lean"], parts["acc_lean"]

    # The draught, from the accelerometer (see the top of this file for why).
    if a is None:
        report.gate("room draught", False, "not known: no accelerometer lean at three headings")
    else:
        k_x, k_y, source = _drag_per_mass(run, "acc")
        wind = _room_air(headings, [s["acc_lean_x"] for s in four],
                         [s["acc_lean_y"] for s in four], k_x, k_y)
        speed = float(np.hypot(*wind))
        report.gate("room draught", speed < DRAUGHT_MS,
                    f"{speed:.3f} m/s (air moving along x {_num(wind[0], 3, True)}, y "
                    f"{_num(wind[1], 3, True)} m/s in Vicon's axes), from the accelerometer's "
                    f"lean that stays with the room, using {source} (limit {DRAUGHT_MS:g})")
        _keep(values, "e05.draught_ms", [_round(w, 4) for w in wind], "m/s",
              "E6 design: lowest useful speed (shown by E6 --plan)")
    if a is not None and v is not None:
        k_x, k_y, source = _drag_per_mass(run, "vicon")
        seen = _room_air(headings, [s["vicon_lean_x"] for s in four],
                         [s["vicon_lean_y"] for s in four], k_x, k_y)
        report.note(f"The same from Vicon's tilt: {float(np.hypot(*seen)):.3f} m/s (x "
                    f"{_num(seen[0], 3, True)}, y {_num(seen[1], 3, True)}), using {source}. "
                    "Not used for the check: it also contains any error in Vicon's 'up'.")
        # What stays with the room in Vicon's tilt but not in the accelerometer
        # cannot be air: it is Vicon's vertical being off true vertical.
        up = handoff.get(run.drone_name, "e02.vicon_vertical_deg", None, run.simulated)
        report.note(f"Tilt that stays with the room, Vicon minus accelerometer: "
                    f"{_num(v[2] - a[2], 3, True)}, {_num(v[3] - a[3], 3, True)} deg (towards "
                    "Vicon's x, y): how far Vicon's 'up' is from true vertical, as this flight "
                    "sees it" + (f"   (E2 saved e02.vicon_vertical_deg = {up})" if up is not None
                                 else "   (E2 has not saved e02.vicon_vertical_deg to compare with)"))
    worst = max(left_over.values()) if left_over else float("nan")
    report.gate("four headings fit", worst < HEADINGS_LEFT_OVER_DEG,
                "left over: " + ", ".join(f"{words} {size:.3f}" for words, size in left_over.items())
                + f" deg (limit {HEADINGS_LEFT_OVER_DEG:g} each)" if left_over
                else "not known: no lean could be split")

    hat = handoff.get(run.drone_name, "e02.hat_lean_offset_deg", None, run.simulated)
    if v is not None and o is not None:
        report.note(f"Onboard minus Vicon tilt in the hover: {_num(o[0] - v[0], 3, True)}, "
                    f"{_num(o[1] - v[1], 3, True)} deg")
    if v is not None and a is not None:
        report.note(f"Vicon minus accelerometer tilt in the hover: {_num(v[0] - a[0], 3, True)}, "
                    f"{_num(v[1] - a[1], 3, True)} deg"
                    + (f"   (on the floor, E2 found {_num(hat[0], 3, True)}, {_num(hat[1], 3, True)}: "
                       "the difference is what flying adds)" if hat
                       else "   (no E2 value saved to compare with)"))
    for key, part, used_by in (
            ("e05.vicon_lean_offset_deg", v, "E6, E7: Vicon tilt at zero airspeed (front, left)"),
            ("e05.onboard_lean_offset_deg", o, "E6, E7: onboard tilt at zero airspeed"),
            ("e05.acc_lean_offset_deg", a, "E6, E7: accelerometer tilt at zero airspeed")):
        if part is not None:
            _keep(values, key, [_round(part[0], 3), _round(part[1], 3)], "deg", used_by)


# --- 2b. the height sweep ----------------------------------------------------------------

def _heights(run, report, values, stats, first_label):
    section("Height above the floor: any ground or ceiling effect?")
    reference = stats[0]
    if reference["label"] != first_label:
        report.gate("three heights flown", False,
                    f"the first hover ({first_label}) is the reference and could not be analysed")
        return
    changes_rpm, changes_lean = [], []
    for s in stats:
        rpm = 100.0 * (s["rpm_sum"] / reference["rpm_sum"] - 1.0)
        lean = float(np.hypot(s["vicon_lean_x"] - reference["vicon_lean_x"],
                              s["vicon_lean_y"] - reference["vicon_lean_y"]))
        report.note(f"{s['label']:17s} "
                    + (f"at {s['z']:.2f} m" if np.isfinite(s["z"]) else "height not known")
                    + ": motor speed "
                    + (f"{s['rpm_sum'] / 4:.0f} rev/min ({_num(rpm, 2, True)} %)"
                       if np.isfinite(rpm) else "no reading")
                    + (f", tilt {lean:.3f} deg from the first hover" if np.isfinite(lean)
                       else ", tilt not known (Vicon did not see the drone)")
                    + f", battery {s['pm.vbat']:.2f} V")
        if s is not reference and not s["label"].endswith("_again"):
            changes_rpm.append(rpm)
            changes_lean.append(lean)
    if len(changes_rpm) < 2:
        report.gate("three heights flown", False,
                    "the flight ended early, or a hover was too short")
        return
    if np.isfinite(changes_rpm).all():
        report.gate("motor speed the same at every height",
                    max(abs(c) for c in changes_rpm) < HEIGHT_RPM_PCT,
                    f"changes {', '.join(_num(c, 2, True) + ' %' for c in changes_rpm)} "
                    f"(limit {HEIGHT_RPM_PCT:g} %)")
    else:
        report.gate("motor speed the same at every height", False,
                    "no reading: the recording has no motor speeds in one of the hovers")
    if np.isfinite(changes_lean).all():
        report.gate("tilt the same at every height", max(changes_lean) < HEIGHT_TILT_DEG,
                    f"changes {', '.join(f'{c:.3f}' for c in changes_lean)} deg "
                    f"(limit {HEIGHT_TILT_DEG:g})")
    else:
        report.gate("tilt the same at every height", False,
                    "not known: Vicon did not see the drone during one of the hovers")
    _keep(values, "e05.height_rpm_change_pct", [_round(c, 3) for c in changes_rpm], "%",
          "E6: is 1 m a safe height to calibrate at (0.5 m, 1.5 m)")
    _keep(values, "e05.height_tilt_change_deg", [_round(c, 4) for c in changes_lean], "deg",
          "E6: the same, for tilt")


# --- 3. noise: how good is a one-second reading? ------------------------------------------

def _noise(run, report, values, holds):
    section("Noise in the hover (typical over the hovers)")
    kinds = {"Vicon tilt": [], "onboard tilt": [], "accelerometer tilt": []}
    ways = {"Vicon tilt": "vicon", "onboard tilt": "onboard", "accelerometer tilt": "acc"}
    for hold_step in holds:
        cf, vicon = analysis.step_data(run, hold_step, SKIP_S, SKIP_END_S)
        if len(cf) < 100 * NOISE_MIN_S:
            continue
        for name, table, columns, rate in (("Vicon tilt", vicon, ("lean_x", "lean_y"), 200.0),
                                           ("onboard tilt", cf, ("lean_x", "lean_y"), 100.0),
                                           ("accelerometer tilt", cf, ("acc_lean_x", "acc_lean_y"), 100.0)):
            both = [analysis.noise(table[c], rate) for c in columns]
            row = [max(n[key] for n in both) for key in ("std", "std_1s", "corr_s")]
            if np.isfinite(row).all():            # (not so if Vicon did not see this hover)
                kinds[name].append(row)
    if not all(kinds.values()):
        report.gate("noise measured", False,
                    f"no hover has the {NOISE_MIN_S:g} s of data a noise figure needs (after the "
                    f"first {SKIP_S:g} s are left out)" if not kinds["accelerometer tilt"]
                    else "Vicon did not see the drone during any hover long enough")
        return
    noise_1s = {}
    for name, rows in kinds.items():
        each, one_s, corr = np.median(np.array(rows), axis=0)
        noise_1s[name] = float(one_s)
        k_x, _, _ = _drag_per_mass(run, ways[name])
        wind = G * np.tan(np.radians(one_s)) / k_x
        report.note(f"{name:19s} each sample {each:.3f} deg   1 s averages {one_s:.3f} deg "
                    f"(= {wind:.3f} m/s of wind at k = {k_x:.2f})   stays alike for {corr:.2f} s")
    report.note("(k: the forward value E6 saved for that way of measuring, or the assumed "
                f"{K_PROVISIONAL} where E6 has saved none)")
    _keep(values, "e05.tilt_noise_1s_deg",
          [_round(noise_1s[n], 4) for n in ("Vicon tilt", "onboard tilt", "accelerometer tilt")],
          "deg", "E6 design: passes needed (Vicon, onboard, accelerometer; shown by E6 --plan)")
    alike = float(np.median([row[2] for row in kinds["Vicon tilt"]]))
    _keep(values, "e05.noise_alike_s", _round(alike, 2), "s",
          "E6 design: shortest useful steady stretch (shown by E6 --plan)")


# --- 4. motor speed against the drone's weight ----------------------------------------------

def _motors(run, report, values, holds, stats):
    section("Motor speed")
    rpm = np.mean([s["rpm"] for s in stats], axis=0)            # one mean per motor
    if np.isfinite(rpm).all():
        check = analysis.hover_thrust_check(rpm, run.mass_kg, tolerance=THRUST_TOLERANCE)
        report.note("Per motor: " + ", ".join(f"{r:.0f}" for r in rpm) + " rev/min")
        report.gate("thrust matches weight", check["ok"],
                    f"thrust from the motor speeds {check['thrust_n']:.3f} N, weight "
                    f"{check['weight_n']:.3f} N ({run.mass_kg * 1000:.0f} g): ratio {check['ratio']:.2f} "
                    f"(limit {1 - THRUST_TOLERANCE:.2f} to {1 + THRUST_TOLERANCE:.2f}). Expected "
                    f"{check['rpm_expected']:.0f} rev/min, measured {check['rpm_mean']:.0f}. Uses "
                    f"k_eta = {analysis.K_ETA:.2e} N/(rad/s)^2 (Folk 2026) with rev/min x 2 pi / 60 "
                    "= rad/s" if np.isfinite(check["ratio"])
                    else f"not known: the mass in the drone profile is {run.mass_kg}")
        _keep(values, "e05.hover_rpm", _round(rpm.mean(), 0), "rev/min",
              "for your notes: E6 and E7 take their own hover speed")
        _keep(values, "e05.hover_rpm_sum", _round(rpm.sum(), 0), "rev/min",
              "for your notes: sum of the four")
        _keep(values, "e05.thrust_over_weight", _round(check["ratio"], 3), "",
              "check on mass and k_eta")
    else:
        report.note("Per motor: no reading")
        report.gate("thrust matches weight", False,
                    "not checked: no reading. The recording has no motor speeds in the hovers"
                    + (" (this firmware does not log them)" if "firmware" in run.rpm_note else
                       " (the drone sent its 'no reading' value, 65535)"))
    volts, speed, command = [], [], []
    for hold_step in holds:                                     # 5 s averages across the flight
        cf, _ = analysis.step_data(run, hold_step, SKIP_S, SKIP_END_S)
        if len(cf) < 100:
            continue
        volts += list(analysis.block_means(cf.t, cf["pm.vbat"], 5.0)[1])
        speed += list(analysis.block_means(cf.t, cf.rpm_sum / 4.0, 5.0)[1])
        command += list(analysis.block_means(cf.t, cf[MOTOR_COMMANDS].mean(axis=1), 5.0)[1])
    if not volts:
        return
    # How motor speed and motor command change as the battery drains: a line
    # through each against the voltage, with the uncertainty of its slope.
    def per_volt(readings):
        enough = np.isfinite(readings).sum() >= 3 and np.ptp(volts) > 0.02
        line = analysis.fit_line(volts, readings) if enough else {}
        return line.get("slope", float("nan")), line.get("slope_se", float("nan"))
    (rpm_slope, rpm_se), (cmd_slope, cmd_se) = per_volt(speed), per_volt(command)
    readings_of = {"Motor speed": speed, "Motor command": command}
    report.note(f"Battery went from {max(volts):.2f} to {min(volts):.2f} V.")
    for words, slope, slope_se, unit, expect in (
            ("Motor speed", rpm_slope, rpm_se, "rev/min per volt",
             "expect about 0: hovering needs the same speed whatever the battery"),
            ("Motor command", cmd_slope, cmd_se, "per volt",
             "expect negative: more command as the battery sags")):
        report.note(f"{words} changed by {_num(slope, 0, True)} +-{_num(slope_se, 0)} {unit} "
                    f"({expect})" if np.isfinite(slope) and np.isfinite(slope_se) else
                    f"{words} against battery voltage: "
                    + ("no reading" if not np.isfinite(readings_of[words]).any() else
                       "not worked out (the voltage changed too little, or too few readings)"))
    _keep(values, "e05.rpm_per_volt", _round(rpm_slope, 1), "rpm/V",
          "for your notes: does battery level matter")


# --- 5. start of the flight against the end -------------------------------------------------

def _start_against_end(report, values, holds, stats):
    section("Start of the flight against the end (same heading and height)")
    by_label = {s["label"]: s for s in stats}
    repeat = [h["label"] for h in holds if h["label"].endswith("_again")]
    first, last = by_label.get(holds[0]["label"]), by_label.get(repeat[0]) if repeat else None
    if first is None or last is None:
        report.gate("start and end compared", False,
                    "the flight ended before the repeat hover at the end" if not repeat
                    else "the first hover or the repeat hover at the end was too short to analyse")
        return
    minutes = (last["t_mid"] - first["t_mid"]) / 60.0
    # A hover is never perfectly steady, so each change comes with its
    # uncertainty (+-), worked out from how much the reading wandered.
    drift, unsure = {}, {}
    for name, words in (("vicon_lean", "Vicon tilt"), ("lean", "onboard tilt"),
                        ("acc_lean", "accelerometer tilt")):
        drift[name] = [last[f"{name}_{a}"] - first[f"{name}_{a}"] for a in "xy"]
        unsure[name] = [float(np.hypot(last[f"{name}_{a}_se"], first[f"{name}_{a}_se"]))
                        for a in "xy"]
        report.note(f"{words:19s} changed by {_num(drift[name][0], 3, True)} "
                    f"+-{_num(unsure[name][0])}, {_num(drift[name][1], 3, True)} "
                    f"+-{_num(unsure[name][1])} deg (front, left) over {minutes:.1f} min"
                    if np.isfinite(drift[name]).all() else
                    f"{words:19s} change not known (no reading in the first or the last hover)")
    gyro = [last[f"gyro.{a}"] - first[f"gyro.{a}"] for a in "xyz"]
    report.note(f"Gyro averages changed by {_num(gyro[0], 3, True)}, {_num(gyro[1], 3, True)}, "
                f"{_num(gyro[2], 3, True)} deg/s; motor speed by "
                + (f"{_num(last['rpm_sum'] / 4 - first['rpm_sum'] / 4, 0, True)} rev/min"
                   if np.isfinite(last["rpm_sum"] - first["rpm_sum"]) else "no reading"))
    # The onboard sensors are what the final system has. A change counts as
    # drift only if it is more than the hover's own wander explains.
    for name, words in (("acc_lean", "accelerometer"), ("lean", "onboard tilt")):
        allowed = [DRIFT_FLOOR_DEG + DRIFT_SIGMAS * u for u in unsure[name]]
        if not (np.isfinite(drift[name]).all() and np.isfinite(allowed).all()):
            report.gate(f"{words} did not drift during the flight", False,
                        "could not be worked out: a hover was too short to give an uncertainty")
            continue
        inside = [abs(d) < limit for d, limit in zip(drift[name], allowed)]
        report.gate(f"{words} did not drift during the flight", all(inside),
                    ", ".join(f"{side} changed by {abs(d):.3f} deg, "
                              f"{'within' if ok else 'MORE than'} the {limit:.3f} allowed"
                              for side, d, limit, ok in zip(("front", "left"), drift[name],
                                                            allowed, inside))
                    + f" (allowed: {DRIFT_FLOOR_DEG:g} deg + {DRIFT_SIGMAS:g} x the uncertainty "
                    "of the change, which comes from the hover's own wander)")
    _keep(values, "e05.flight_drift_deg",
          [_round(max(abs(d) for d in drift[n]), 4) for n in ("acc_lean", "lean")], "deg",
          "E6: must offsets be re-zeroed within a flight (accelerometer, onboard)")


def _history(run, values):
    """Earlier saved E5 runs next to this one: the repeatability record."""
    section("Repeatability: earlier saved runs of this experiment")
    earlier = handoff.history(run.drone_name, EXPERIMENT, run.simulated)
    if not earlier:
        print("  None saved yet. Save this run (--save) to start the record.")
        return
    keys = [k for k in ("e05.vicon_lean_offset_deg", "e05.acc_lean_offset_deg", "e05.hover_rpm",
                        "e05.hold_rms_m") if k in values]
    rows = [(h["date"], h.get("battery", ""), h.get("hat_fit", ""), h["values"]) for h in earlier]
    rows.append(("this run", run.meta.get("battery", ""), run.meta.get("hat_fit", ""),
                 {k: v[0] for k, v in values.items()}))
    for date, battery, hat_fit, saved in rows:
        cells = "   ".join(f"{k.split('.')[1]} {saved[k]}" for k in keys if k in saved)
        print(f"  {date:10s} battery {battery or '?':4s} hat {hat_fit or '?':6s} {cells}")
    for key in keys:
        column = np.array([np.atleast_1d(saved[key]) for *_, saved in rows if key in saved], dtype=float)
        if len(column) >= 2:
            spread = ", ".join(f"{v:.3g}" for v in np.ptp(column, axis=0))
            print(f"  spread of {key.split('.')[1]} across {len(column)} runs: {spread}")


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run),
                        need_vicon=True)
    values, report = analyse(run)
    analysis.finish(run, EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
