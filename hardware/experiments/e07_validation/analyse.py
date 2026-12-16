"""E7 analysis (DRAFT): how well does the E6 calibration recover airspeed on a new flight?

    *** DRAFT. Tested against the simulator only. ***

WHAT IT IS FOR
    Applies the saved E6 calibration to a flight it was not made from, and
    reports the error in the recovered airspeed (RMSE, in m/s) four ways:
    with Vicon tilt, with the drone's own tilt, with tilt from the IMU alone,
    and with the accelerometer alone. The gap between the first and the rest
    is the cost of having no Vicon, which is what the final system will be.

    The headline is the error on the MOVING legs. The hovers are scored
    apart: at zero airspeed an estimate is right whatever the drag in the
    calibration, so hovers mixed into the figure hide a wrong calibration.

HOW IT RUNS
    python experiments/e07_validation/analyse.py [run folder] [--save]
    It needs an E6 calibration saved first (E6's analysis with --save).

WHAT IT RECORDS
    Nothing new. With --save, for each of the four ways: the RMSE on the
    moving legs (per one-second estimate and per steady leg), the RMSE in the
    hovers, and the slope of estimated against true airspeed; and the steady
    error of the accelerometer way. They go into
    hardware/calibration/<drone>.json.

WHAT TO EXPECT (to be confirmed)
    A slope of estimated against true airspeed within 10 % of 1 (the check
    allows twice the slope's own uncertainty on top), and a steady error
    under 0.1 m/s. Both limits are starting values.
    The three reference lines the RMSE is printed against are:
      0.3 m/s   this project's research target (simulations/windmap/targets.py),
                set to match the best published calibrated multirotors
                (0.19 to 0.39 m/s). As far as I could find those are outdoor
                drones of roughly 0.6 to 1 kg, so it is a demanding figure
                for a 46 g drone.
      0.5 m/s   the WMO standard for wind instruments below 5 m/s
      0.8 m/s   Folk (2026, arXiv 2604.00343): the only published Crazyflie
                Brushless result I know of, obtained with motion-capture
                attitude
    The "per 1 s" figure comes only from legs with a full second of steady
    flight, which leaves out the fastest legs on a small rectangle. The "per
    leg" figure and the slope use every leg that has a steady part.

WARNING SIGNS
    Legs flown outside the speed range E6 covered: those are listed apart and
    left out of every number. If no moving leg is left, nothing is validated.
    "airspeed scale" CHECK: the slope of estimated against true airspeed is
    not 1, so the drag in the calibration does not fit this flight. Every
    estimate is then wrong by that fraction, however small the RMSE looks at
    these low speeds. (The slope of the "imu" way is printed but not checked:
    its calibration is expected not to carry over, see E6's analyse.py.)
    "no sign of moving air" CHECK: the accelerometer's estimates are all off
    the same way. The air in the room was moving, or the accelerometer's
    zero has moved since E6. Fly an E5 hover.
    "same hat fit as the E6 calibration" CHECK: the hat was refitted between
    E6 and this flight. The "vicon" way's error then shows the refit.
    A large steady error in one way only: that way's zero has moved since E6.
    A large scatter with no steady error: noise, or the model is too simple.
"""
# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools, and the store of saved results.
from windmap_hw import analysis, handoff
from windmap_hw.analysis import WAYS, section

EXPERIMENT = "e07_validation"
TARGETS = [(0.3, "project research target"), (0.5, "WMO standard"),
           (0.8, "Folk 2026, Crazyflie Brushless")]

# The pass numbers. Starting values: none has been tried on real data.
WMO_LINE_MS = 0.5         # the best onboard-only way must meet this (per 1 s, moving legs)
# The slope of estimated against true airspeed may be this far from 1, plus
# this many times the slope's own uncertainty. With the allowance, nine clean
# simulated flights all passed and one with 15 % more drag than calibrated
# was caught (by the accelerometer way, whose slope is the best determined).
SLOPE_TOLERANCE = 0.10
SLOPE_SIGMAS = 2.0
MIN_LEGS = 4              # fewest moving legs a slope can be fitted from
# The mean (signed) airspeed error of the accelerometer way over the moving
# legs. Round a closed circuit the true airspeeds cancel, so what is left is
# air that moves, or a zero that has moved. The same 0.1 m/s as E5's limit
# for a room draught.
MOVING_AIR_MS = 0.1
SLOPE_NOT_GATED = ("imu",)    # printed, not checked: see WARNING SIGNS above


def _num(value, digits=3, sign=False):
    """A number as text. Never "-0.00", and "not known" where there is no value."""
    if value is None or not np.isfinite(value):
        return "not known"
    value = round(float(value), digits) + 0.0          # (+ 0.0 turns -0.0 into 0.0)
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _keep(values, key, value, unit, used_by):
    """Add a value for later experiments, unless it could not be worked out:
    a missing number is never shown or saved as if it were a value."""
    if np.isfinite(np.atleast_1d(np.asarray(value, dtype=float))).all():
        values[key] = (value, unit, used_by)


def _ways(calibration):
    """The ways this calibration can be used for: both axes there, each with
    a k above 0 (airspeed is the signal divided by k)."""
    def usable(entry):
        try:
            return float(entry[0]) > 0 and bool(np.isfinite(float(entry[1])))
        except (TypeError, IndexError, ValueError):
            return False
    return [way for way in WAYS
            if all(usable(calibration.get(f"e06.{way}_{axis}")) for axis in "xy")]


def saved_calibration(run):
    """The E6 values this analysis needs, from the drone's calibration file."""
    keys = [f"e06.{way}_{axis}" for way in WAYS for axis in "xy"]
    needed = ["e06.speed_range_x_ms", "e06.speed_range_y_ms", "e06.hover_rpm_sum"]
    calibration = {key: handoff.get(run.drone_name, key, None, run.simulated)
                   for key in keys + needed}
    calibration = {key: value for key, value in calibration.items() if value is not None}
    missing = [key for key in needed if key not in calibration]
    if missing or not _ways(calibration):
        raise SystemExit("No complete E6 calibration is saved (missing "
                         + ", ".join(missing or keys) + "). Run E6's analysis with --save first.")
    return calibration


def analyse(run, calibration):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    values = {}
    analysis.add_drag_signals(run)
    lines = run.steps(kind="line")
    hovers = [h for h in run.steps(kind="hold") if h["label"].startswith("hover_")]
    if not lines:
        raise SystemExit("This run has no straight legs: the flight ended early.")

    # --- 1. does the calibration belong to this flight? ---------------------------------
    section("Calibration used")
    _same_hat_fit(run, report)
    ways = _ways(calibration)
    if len(ways) < len(WAYS):
        report.gate("a calibration for every way", False,
                    "none that can be used for: " + ", ".join(w for w in WAYS if w not in ways)
                    + " (E6 saved no k above 0 for it). Left out below")
    if not ways:
        return values, report
    rpm_hover = _spin_reference(run, calibration, report)
    legs = analysis.drag_points(run, lines + hovers, rpm_hover)
    seconds = analysis.drag_points(run, lines + hovers, rpm_hover, window_s=1.0)

    # --- 2. is the calibration being used inside the range it was fitted over? -------
    section("Speed range")
    low = max(calibration["e06.speed_range_x_ms"][0], calibration["e06.speed_range_y_ms"][0])
    high = min(calibration["e06.speed_range_x_ms"][1], calibration["e06.speed_range_y_ms"][1])
    flown = sorted(set(legs.speed_cmd[legs.speed_cmd > 0]))
    outside = [v for v in flown if not low <= v <= high]
    report.gate("every leg inside the calibrated range", not outside,
                f"E6 covered {low:.2f} to {high:.2f} m/s; flown {', '.join(f'{v:g}' for v in flown)}"
                + (f"; OUTSIDE: {', '.join(f'{v:g}' for v in outside)} m/s (left out below)"
                   if outside else " m/s"))
    planned = int(legs.speed_cmd.between(low, high).sum())
    # A stretch in which Vicon lost the drone or a motor speed is missing has
    # no value to score: it is counted and left out.
    needed = ["u_x", "u_y", "spin"] + [f"{way}_{axis}" for way in ways for axis in "xy"]

    def scored(table, moving):
        rows = table[(table.seconds > 0) & np.isfinite(table[needed]).all(axis=1)]
        return rows[rows.speed_cmd.between(low, high)] if moving else rows[rows.speed_cmd == 0]
    gaps = int(((legs.seconds > 0) & ~np.isfinite(legs[needed]).all(axis=1)).sum())
    if gaps:
        report.gate("no gaps in the steady stretches", False,
                    f"{gaps} left out: Vicon lost the drone, or a motor speed was missing, "
                    "during them")
    moving_legs, moving_1s = scored(legs, True), scored(seconds, True)
    hover_legs, hover_1s = scored(legs, False), scored(seconds, False)
    with_1s = len(set(zip(moving_1s.label, moving_1s.speed_cmd)))
    if planned:
        report.note(f"Moving: {len(moving_legs)} of the {planned} legs inside the range have a "
                    f"steady part ({moving_legs.seconds.sum():.0f} s in all). The "
                    f"{len(moving_1s)} one-second pieces come from the {with_1s} of them with a "
                    "full second of it.")
    report.note(f"Hovering: {len(hover_legs)} hovers, {len(hover_1s)} one-second pieces.")

    def errors(table, way):
        """Estimated minus true airspeed along each axis, and the estimates."""
        estimate = [analysis.airspeed_from(table[f"{way}_{a}"], table.spin,
                                           *calibration[f"e06.{way}_{a}"][:2]) for a in "xy"]
        return estimate[0] - table.u_x, estimate[1] - table.u_y, estimate

    # --- 3. the headline: airspeed recovered on the moving legs --------------------------
    section("Airspeed error on the MOVING legs (the headline), each way")
    result = {}
    if len(moving_legs):
        print("  way       per 1 s      per leg      steady error (forward, left)   "
              "slope of estimated against true (forward, left)   meets")
    for way in ways if len(moving_legs) else ():
        ex, ey, estimate = errors(moving_legs, way)
        ex_1s, ey_1s, _ = errors(moving_1s, way)
        slopes = [_slope(moving_legs[f"u_{a}"], est) for a, est in zip("xy", estimate)]
        result[way] = {"leg": analysis.rmse(np.hypot(ex, ey)),
                       "1s": analysis.rmse(np.hypot(ex_1s, ey_1s)),
                       "steady": (float(ex.mean()), float(ey.mean())), "slope": slopes}
        met = [f"{t} ({who})" for t, who in TARGETS if result[way]["1s"] <= t]
        print(f"  {way:8s}  {_num(result[way]['1s'])} m/s    {_num(result[way]['leg'])} m/s    "
              f"{_num(ex.mean(), 3, True)}, {_num(ey.mean(), 3, True)} m/s              "
              + ", ".join(f"{_num(s, 2)} +-{_num(se, 2)}" for s, se in slopes).ljust(48)
              + (met[0] if met else "none of the three" if np.isfinite(result[way]["1s"])
                 else "not known"))
    if not len(moving_legs):
        why = "no moving leg inside the calibrated range" if not planned else \
              "no moving leg inside the calibrated range has a steady part"
        report.note(f"Nothing to score: {why}.")
        report.gate("an onboard-only way meets the WMO line", False, f"could not be checked: {why}")
        report.note("The airspeed scale and the moving-air check: not made, for the same reason.")
    else:
        _headline_checks(report, result, ways)

    # --- 4. the hovers, apart ----------------------------------------------------------
    section("The same in the hovers (zero airspeed: says nothing about the drag)")
    hover = {}
    for way in ways if len(hover_1s) else ():
        ex, ey, _ = errors(hover_1s, way)
        hover[way] = analysis.rmse(np.hypot(ex, ey))
        report.note(f"{way:8s}  {_num(hover[way])} m/s per 1 s   steady error "
                    f"{_num(ex.mean(), 3, True)}, {_num(ey.mean(), 3, True)} m/s (forward, left)")
    if not hover:
        report.note("No hover long enough to score.")

    every = "(" + ", ".join(WAYS) + ")"
    column = lambda pick: [round(pick(result[w]), 4) + 0.0 if w in result else float("nan")
                           for w in WAYS]
    _keep(values, "e07.rmse_1s_ms", column(lambda r: r["1s"]), "m/s",
          "the result of this stage: moving legs, per 1 s estimate " + every)
    _keep(values, "e07.rmse_leg_ms", column(lambda r: r["leg"]), "m/s",
          "the same, averaged over each steady leg")
    _keep(values, "e07.slope_forward", column(lambda r: r["slope"][0][0]), "",
          "estimated against true airspeed, forward axis " + every)
    _keep(values, "e07.slope_left", column(lambda r: r["slope"][1][0]), "",
          "the same, sideways axis")
    _keep(values, "e07.hover_rmse_1s_ms",
          [round(hover[w], 4) if w in hover else float("nan") for w in WAYS], "m/s",
          "the error in the hovers, per 1 s estimate " + every)
    if "acc" in result:
        _keep(values, "e07.steady_error_ms", [round(e, 4) + 0.0 for e in result["acc"]["steady"]],
              "m/s", "mean error over the moving legs, accelerometer way (forward, left)")
    return values, report


def _slope(true, estimate):
    """Slope of estimated against true airspeed over the legs, and its
    uncertainty (from leaving each leg out in turn: the legs are not equally
    noisy). Not known with fewer than MIN_LEGS legs or a single airspeed."""
    true, estimate = np.asarray(true, dtype=float), np.asarray(estimate, dtype=float)
    if len(true) < MIN_LEGS or np.ptp(true) == 0:
        return float("nan"), float("nan")
    slope = analysis.fit_line(true, estimate)["slope"]
    return float(slope), float(analysis.leave_one_out([true, np.ones_like(true)], estimate)[0])


def _headline_checks(report, result, ways):
    """The checks on the moving legs: scale, the WMO line, moving air."""
    # Is the scale right? A calibration with the wrong drag gives estimates that
    # are all too large or all too small by the same fraction.
    for way in ways:
        slopes = result[way]["slope"]
        if way in SLOPE_NOT_GATED:
            continue
        if not all(np.isfinite(s) and np.isfinite(se) for s, se in slopes):
            report.gate(f"airspeed scale is right ('{way}' way)", False,
                        f"could not be checked: a slope needs at least {MIN_LEGS} moving legs")
            continue
        fine = [abs(s - 1.0) <= SLOPE_TOLERANCE + SLOPE_SIGMAS * se for s, se in slopes]
        report.gate(f"airspeed scale is right ('{way}' way)", all(fine),
                    "slope of estimated against true airspeed: "
                    + ", ".join(f"{side} {s:.2f} +-{se:.2f}" + ("" if ok else " (TOO FAR from 1)")
                                for side, (s, se), ok in zip(("forward", "left"), slopes, fine))
                    + f" (limit: within {100 * SLOPE_TOLERANCE:g} % of 1, plus "
                    f"{SLOPE_SIGMAS:g} x its own uncertainty)")
    for way in SLOPE_NOT_GATED:
        if way in result:
            report.note(f"('{way}' way: slope printed above but not checked. Its calibration is "
                        "expected not to carry over from E6's short passes.)")
    # What does using only onboard sensors cost?
    reference = result.get("vicon", {}).get("1s", float("nan"))
    for way in ("onboard", "imu", "acc"):
        if way in result and reference > 0 and np.isfinite(result[way]["1s"]):
            report.note(f"{way:8s} instead of Vicon tilt: {result[way]['1s'] / reference:.1f} "
                        "times the error (1 s estimates, moving legs)")
    alone = {w: result[w]["1s"] for w in ("imu", "acc") if w in result
             and np.isfinite(result[w]["1s"])}
    if alone:
        best = min(alone, key=alone.get)
        report.gate("an onboard-only way meets the WMO line", alone[best] <= WMO_LINE_MS,
                    f"best without any Vicon: '{best}', {alone[best]:.3f} m/s per 1 s estimate "
                    f"on the moving legs (limit {WMO_LINE_MS:g})")
    else:
        report.gate("an onboard-only way meets the WMO line", False,
                    "could not be checked: no moving leg inside the calibrated range has a "
                    "full second of steady flight" if any(w in result for w in ("imu", "acc"))
                    else "could not be checked: no calibration for an onboard-only way")
    # Moving air shifts every estimate the same way. The accelerometer shows it
    # best: its zero does not depend on the hat or on the attitude filter.
    if "acc" in result:
        forward, left = result["acc"]["steady"]
        size = float(np.hypot(forward, left))
        report.gate("no sign of moving air", size < MOVING_AIR_MS,
                    f"the accelerometer way is off by {_num(forward, 3, True)}, "
                    f"{_num(left, 3, True)} m/s (forward, left) on average over the moving "
                    f"legs: {size:.3f} m/s (limit {MOVING_AIR_MS:g})"
                    + ("" if size < MOVING_AIR_MS else
                       ". The air was moving, or the accelerometer's zero has moved since E6"))
        for way in ways:
            other = float(np.hypot(*result[way]["steady"]))
            if way != "acc" and size < MOVING_AIR_MS <= other:
                report.note(f"'{way}' way: a steady error of {other:.3f} m/s that the "
                            "accelerometer does not share, so this way's zero has moved since "
                            "E6 (for 'vicon': has the hat been refitted?)")
    else:
        report.gate("no sign of moving air", False,
                    "could not be checked: no calibration for the accelerometer way")


def _same_hat_fit(run, report):
    """Was this flight made with the hat fit the calibration was made with?
    The Vicon tilt offsets change when the hat is refitted."""
    saved = handoff.about(run.drone_name, "e06.acc_x", run.simulated)
    here, there = run.meta.get("hat_fit", ""), saved.get("hat_fit", "")
    if not saved or not (here or there):
        report.note("Hat fit: not compared (" + ("no E6 calibration is saved for this drone"
                    if not saved else "not recorded for this flight or for E6: --hat-fit") + ").")
        return
    words = lambda label: f"'{label}'" if label else "not recorded"
    report.gate("same hat fit as the E6 calibration", here == there,
                f"this flight: {words(here)}; E6 ({saved.get('run') or 'run not recorded'}): "
                f"{words(there)}" + ("" if here == there else
                                     ". The Vicon tilt offset moves when the hat is refitted, "
                                     "so the 'vicon' way's error below may show the refit"))


def _spin_reference(run, calibration, report):
    """The hover motor speed that "spin" is measured against, or None where
    spin has to be taken as 1."""
    rpm_hover = float(calibration["e06.hover_rpm_sum"])
    if not rpm_hover > 0:
        report.note("Note: E6 was fitted without motor speeds (it saved a hover speed of 0), "
                    "so spin is taken as 1 here too.")
        return None
    if not run.has_rpm:
        report.gate("motor speeds as in E6", False,
                    "this recording has no motor speeds, but E6 was fitted with them. Spin is "
                    "taken as 1 here, which the calibration was not made with")
        return None
    return rpm_hover


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run),
                        need_vicon=True)
    values, report = analyse(run, saved_calibration(run))
    print("\nDRAFT analysis: tested against the simulator only.")
    analysis.finish(run, EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
