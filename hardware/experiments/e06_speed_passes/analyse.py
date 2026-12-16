"""E6 analysis (DRAFT): fit the drone's response to airspeed, four ways.

    *** DRAFT. The method is complete and is tested against the simulator,  ***
    *** but it has never seen real data: the choices marked "to decide"     ***
    *** below should be revisited with the first real passes.               ***

WHAT IT IS FOR
    From the E6 passes it fits, for the drone's forward axis and its sideways
    axis separately:

        signal = k x airspeed x spin + offset

    where airspeed is the ground speed Vicon measured (the air is still),
    spin is the rotor speed relative to hover, and the signal is measured
    four ways:
        vicon     tilt from Vicon                (the truth; arena only)
        onboard   tilt from the drone's filter   (it still gets Vicon positions)
        imu       tilt from gyro + accelerometer only
        acc       the accelerometer alone
    It reports k (drag per unit mass, 1/s) for each, how well each would
    recover airspeed (RMSE in m/s), the speed range the fit covers, and
    whether a straight line is good enough over that range.

HOW IT RUNS
    python experiments/e06_speed_passes/analyse.py [run folders ...] [--save]
    Give the nose, side and diagonal flights together. With no folders it
    takes the newest flight of each direction.
    A recording without motor speeds is still analysed: spin is then taken
    as 1 (the rotors assumed to stay at their hover speed), and it says so.

WHAT IT RECORDS
    Nothing new. With --save: k and offset for each way and axis, and the
    speed range they are valid for, in hardware/calibration/<drone>.json.
    E7 reads them. Nothing outside that range should be trusted.

WHAT TO EXPECT (guesses, to be confirmed: nothing here has been measured)
    k between 0.5 and 0.75 1/s (a guess: see K_PROVISIONAL in E5's
    analyse.py). Three of the ways (vicon, onboard, acc) agreeing on k within
    their error bars if the onboard attitude is good; a smaller k from
    "onboard" would mean the drone's filter under-reads steady tilt. RMSE of
    a few hundredths of a m/s per pass with Vicon tilt, more with the others.

    The error bar (+-) on each k is found by leaving each pass out in turn
    and fitting again (analysis.leave_one_out). The usual formula quoted too
    small an error here, because the fast passes are short and so noisier
    than the slow ones.

    The "imu" way is expected to give a k that is too small here. It cannot
    tell acceleration from tilt, so it is wrong for a few seconds after every
    speed change, and the passes are short. How much too small depends on
    its filter time constant (tau_s = 2 s in analysis.complementary_lean), a
    first guess that has not been tuned. The "acc" way is also onboard-only
    and does not have this problem.

WARNING SIGNS
    "out and back agree" CHECK: the air changed during the flight, or the
    drone drags differently nose-first and tail-first. It does NOT notice a
    steady draught along the lane, and it does NOT notice a wrong heading:
    the next two checks are for those.
    "offset agrees with the E5 hover" CHECK: a steady draught along the lane
    shifts every pass by the same amount, so it moves the fitted offset and
    nothing else. The offset is compared with what the accelerometer read in
    E5's hover. A sensor zero that moved since E5 shows the same way.
    "heading agrees with Vicon" CHECK: the drone's own heading was more than
    10 degrees from Vicon's, so it flew crabwise. The fit allows for that
    (airspeed is taken along the drone's true axes), but a "nose" flight
    then no longer tests the forward axis alone.
    "one hat fit" CHECK: the flights were made with different hat fits, so
    the Vicon tilt offsets of the two axes do not belong together.
    "straight line" CHECK: the response curves within the tested range; use
    the curved fit, or keep to a narrower range.
    "every pass has a steady part" CHECK: the lane is too short for the top
    speed (or the run was a --quick one). Fewer passes went into the fit.
    The diagonal passes not fitting a calibration made from nose and side
    passes: the two axes are not independent, and a per-axis model is too
    simple. (Judged on the accelerometer way, which has the least noise of
    its own; the figure from Vicon's tilt is printed beside it.)

TO DECIDE WITH REAL DATA
    how a "steady" stretch is picked (now: speed within 10 % of commanded)
    whether rotor speed belongs in the model the way it is used here
    whether to fit per flight or pool flights from different days
    whether the passes of one flight really are independent of each other
        (the error bars assume so; in the simulator they are)
"""
# numpy and pandas: arithmetic on whole columns and tables of data.
import numpy as np
import pandas as pd

# The shared analysis tools, the drone profiles and the store of saved results.
from windmap_hw import analysis, handoff
from windmap_hw.analysis import G, WAYS, section

EXPERIMENT = "e06_speed_passes"
MIN_SPEED = 0.05          # passes slower than this count as hovering
HOVER_SKIP_S = 2.0        # left out at the start of each hover, while it settles

# The pass numbers. Starting values: none has been tried on real data.
HOVER_MIN_S = 1.0         # least hover data, after that skip, to give the hover motor speed
MIN_PASSES = 4            # fewest steady passes an axis can be fitted from
OUT_BACK_APART = 0.15     # k from the passes one way and from the passes back: fraction apart
# The curved term q must be this many times its own uncertainty before the
# response is called curved. 3, not the usual 2: with 2, one straight-line
# simulated flight in 16 raised a false alarm (5 of 80); with 3, one in 80
# did. The price: a curve of q = 0.2 1/m was found in every simulated flight
# (12 of 12, at 8.9 times its uncertainty or more), but one of q = 0.05 1/m
# in only 7 of 12. So a pass here does not rule out a slight curve.
STRAIGHT_LINE_SIGMAS = 3.0
DIAGONAL_ERROR_MS = 0.1   # airspeed error of the diagonal passes, RMS
# The fitted offset against E5's hover offset, expressed as an airspeed
# (difference / k). The same 0.1 m/s as E5's limit for a room draught, which
# is what this check is there to find.
OFFSET_AIRSPEED_MS = 0.1
# The drone's own heading against Vicon's during the passes. Half of the 20
# degrees at which the safety monitor lands the drone. At 10 degrees a sixth
# of a "nose" pass's airspeed is across the drone (sin 10 deg = 0.17).
HEADING_ERROR_DEG = 10.0


def _num(value, digits=3, sign=False):
    """A number as text. Never "-0.00", and "not known" where there is no value."""
    if value is None or not np.isfinite(value):
        return "not known"
    value = round(float(value), digits) + 0.0          # (+ 0.0 turns -0.0 into 0.0)
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _usable(fit):
    """Did this fit give a k that airspeed can be worked out from?"""
    return bool(np.isfinite(fit["k"]) and fit["k"] > 0 and np.isfinite(fit["offset"]))


def analyse(runs):
    """`runs` is a list of loaded E6 flights. Returns (values, report)."""
    report = analysis.Report()
    values, fits = {}, {}

    # --- 1. do these flights belong together? -----------------------------------------
    section("Flights used")
    _one_hat_fit(runs, report)
    # "spin" needs motor speeds. If any flight lacks them, every flight is
    # treated the same way, so that the axes can still be compared.
    with_rpm = all(run.has_rpm for run in runs)
    if not with_rpm:
        report.note("Note: no motor speeds in "
                    + ", ".join(run.folder.name for run in runs if not run.has_rpm)
                    + ". Spin is taken as 1 for every flight: the rotors are assumed to stay "
                    "at their hover speed, so the fit cannot allow for them speeding up.")

    # --- 2. one point per steady pass, from every flight -----------------------------
    section("Steady passes found")
    points, windows, hover_sum, flown = [], [], [], {}
    for run in runs:
        found = _steady_passes(run, report, with_rpm)
        if found is not None:
            table, piece, rpm_hover = found
            points.append(table)
            windows.append(piece)
            hover_sum.append(rpm_hover)
            flown[table.direction.iloc[0]] = run
    if not points:
        report.gate("steady passes found", False, "none of these flights gave a usable pass")
        return values, report
    points, windows = pd.concat(points, ignore_index=True), pd.concat(windows, ignore_index=True)

    # --- 3. the fit, for each axis and each way --------------------------------------
    # The forward axis is fitted from the nose flight and the sideways axis from
    # the side flight; the diagonal flight is kept back as a check.
    for axis, own, word in (("x", "nose", "forward"), ("y", "side", "sideways")):
        section(f"Drag along the drone's {word} axis (from the '{own}' flight)")
        mine = points[points.direction == own]
        u, spin = mine[f"u_{axis}"].to_numpy(), mine.spin.to_numpy()
        moving = np.abs(u) > MIN_SPEED
        if own not in flown:
            report.gate(f"{word} axis fitted", False, f"no usable '{own}' flight among these runs")
            continue
        if moving.sum() < MIN_PASSES:
            report.gate(f"{word} axis fitted", False,
                        f"too little steady data: {int(moving.sum())} steady passes in the "
                        f"'{own}' flight (at least {MIN_PASSES} are needed)")
            continue
        piece = windows[windows.direction == own]
        print("  way       k (1/s)          offset (m/s^2)   error per pass   per 1 s    curved term q")
        for way in WAYS:
            fit = fits[(way, axis)] = analysis.fit_drag(u, spin, mine[f"{way}_{axis}"])
            fit["rmse_1s"] = float("nan")
            if not _usable(fit):
                print(f"  {way:8s}  no usable fit (k = {_num(fit['k'])})")
                continue
            fit["rmse_1s"] = analysis.rmse(analysis.airspeed_from(
                piece[f"{way}_{axis}"], piece.spin, fit["k"], fit["offset"]) - piece[f"u_{axis}"])
            print(f"  {way:8s}  {fit['k']:.3f} +-{_num(fit['k_se'])}   "
                  f"{_num(fit['offset'], 3, True)} +-{_num(fit['offset_se'])}   "
                  f"{_num(fit['rmse_ms'])} m/s        {_num(fit['rmse_1s'])} m/s  "
                  f"{_num(fit['q'], 3, True)} +-{_num(fit['q_se'])}")
            values[f"e06.{way}_{axis}"] = ([round(fit["k"], 4), round(fit["offset"], 4) + 0.0], "",
                                           f"E7: k (1/s) and offset (m/s^2), {WAYS[way]}")
        report.note("(each +- comes from leaving each pass out in turn and fitting again)")
        bad = [way for way in WAYS if not _usable(fits[(way, axis)])]
        if bad:
            report.gate(f"every way gives a usable k ({word})", False,
                        f"not {', '.join(bad)}: k must be above 0 to turn a signal into airspeed")
        best = fits[("vicon", axis)]
        if not _usable(best):
            continue
        low, high = float(np.abs(u[moving]).min()), float(np.abs(u[moving]).max())
        report.note(f"Fitted over airspeeds from {low:.2f} to {high:.2f} m/s, "
                    f"{int(moving.sum())} passes and {int((~moving).sum())} hovers")

        # Out against back: the same k from positive and from negative airspeeds?
        signal = mine[f"vicon_{axis}"].to_numpy() - best["offset"]
        sides = (u > MIN_SPEED, u < -MIN_SPEED)
        if min(s.sum() for s in sides) >= 2:
            halves = [float(np.sum(signal[s] * (u * spin)[s]) / np.sum((u * spin)[s] ** 2))
                      for s in sides]
            report.gate(f"out and back agree ({word})",
                        abs(halves[0] - halves[1]) < OUT_BACK_APART * best["k"],
                        f"k = {halves[0]:.3f} one way, {halves[1]:.3f} the other "
                        f"(limit {100 * OUT_BACK_APART:g} % apart)")
        else:
            report.gate(f"out and back agree ({word})", False,
                        f"could not be checked: {int(sides[0].sum())} steady passes one way and "
                        f"{int(sides[1].sum())} the other (2 each way are needed)")
        # Is a straight line enough? The curved term q is compared with its own
        # uncertainty, using whichever of the two cleanest ways pins it down best.
        sharp_way = min(("vicon", "acc"), key=lambda w: (
            fits[(w, axis)]["q_se"] if fits[(w, axis)]["q_se"] > 0 else np.inf))
        sharp = fits[(sharp_way, axis)]
        speeds = sorted(set(mine.speed_cmd[moving]))
        if len(speeds) < 2:                    # a curve cannot be seen from one speed
            report.gate(f"straight line is enough ({word})", False,
                        f"could not be checked: every steady pass was at {speeds[0]:g} m/s, "
                        "and a curve shows only between different speeds")
        elif np.isfinite(sharp["q_t"]):
            report.gate(f"straight line is enough ({word})",
                        abs(sharp["q_t"]) < STRAIGHT_LINE_SIGMAS,
                        f"curved term q = {_num(sharp['q'], 3, True)} +-{sharp['q_se']:.3f} 1/m "
                        f"('{sharp_way}' way), {abs(sharp['q_t']):.1f} times its uncertainty "
                        f"(limit {STRAIGHT_LINE_SIGMAS:g}), over {low:.2f} to {high:.2f} m/s")
            values[f"e06.curved_{axis}"] = ([round(sharp["q"], 4) + 0.0, round(sharp["q_se"], 4)],
                                            "1/m", "whether a straight line holds (q and its uncertainty)")
        else:
            report.gate(f"straight line is enough ({word})", False,
                        "could not be checked: too few steady passes to give the curved term "
                        "an uncertainty")
        # What does using only onboard sensors cost?
        for way in ("onboard", "imu", "acc"):
            fit = fits[(way, axis)]
            if _usable(fit) and best["rmse_ms"] > 0:
                report.note(f"{way:8s} instead of Vicon tilt: k is "
                            f"{_num(100 * (fit['k'] / best['k'] - 1), 0, True)} % different, error "
                            f"per pass {fit['rmse_ms'] / best['rmse_ms']:.1f} times as large")
        _offset_against_hover(flown[own], report, axis, word, fits[("acc", axis)])
        values[f"e06.speed_range_{axis}_ms"] = ([round(low, 3), round(high, 3)], "m/s",
                                                "E7 and all later use: valid range of this fit")

    # --- 4. the diagonal flight as a check on the per-axis model ------------------------
    section("Check: do the diagonal passes fit a calibration made without them?")
    diagonal = points[(points.direction == "diagonal") & (points.speed_cmd > MIN_SPEED)]
    # Worked out two ways. The question is whether the MODEL holds on a
    # diagonal (two axes, each with its own k), so it is judged on the
    # accelerometer way, which has the least noise of its own. (In the
    # simulator Vicon's tilt is noisy enough for its figure to sit at the
    # limit even though the model is exactly right there.) Vicon's figure is
    # printed beside it, and used if there is no accelerometer fit.
    found = {}
    for way in ("vicon", "acc"):
        if not all((way, axis) in fits and _usable(fits[(way, axis)]) for axis in "xy"):
            continue
        errors = []
        for axis in "xy":
            fit = fits[(way, axis)]
            errors.append(analysis.airspeed_from(diagonal[f"{way}_{axis}"], diagonal.spin,
                                                 fit["k"], fit["offset"]) - diagonal[f"u_{axis}"])
        if len(diagonal):
            found[way] = analysis.rmse(np.hypot(*errors))
    if found:
        judged = "acc" if "acc" in found else "vicon"
        report.gate("diagonal passes fit", found[judged] < DIAGONAL_ERROR_MS,
                    "airspeed error " + ", ".join(f"{error:.3f} m/s by the '{way}' way"
                                                  for way, error in found.items())
                    + f", RMS over {len(diagonal)} passes (judged on the '{judged}' way; "
                    f"limit {DIAGONAL_ERROR_MS:g})")
    else:
        report.note("No diagonal flight (or an axis is missing): not checked.")

    if with_rpm:
        values["e06.hover_rpm_sum"] = (round(float(np.mean(hover_sum)), 0), "rev/min",
                                       "E7: what 'spin' is measured against")
    else:
        values["e06.hover_rpm_sum"] = (0.0, "rev/min", "E7: 0 means no motor speeds were "
                                       "logged, so spin was taken as 1")
    # How this calibration goes into the simulations, without editing them.
    if "e06.vicon_x" in values and "e06.speed_range_x_ms" in values:
        k, (low, high) = fits[("vicon", "x")]["k"], values["e06.speed_range_x_ms"][0]
        print(f"\n  For the simulations:  drones.get('{runs[0].drone_name}').as_airframe("
              f"drag_per_mass={k:.3f}, valid_speed=({low}, {high}))")
    return values, report


def _one_hat_fit(runs, report):
    """Were all these flights made with the same fit of the marker hat? The
    Vicon tilt offsets change when the hat is refitted."""
    labels = {run.folder.name: run.meta.get("hat_fit", "") for run in runs}
    if not any(labels.values()):
        report.note("Hat fit: not recorded for these flights (--hat-fit), so not compared.")
        return
    report.gate("one hat fit for all flights", len(set(labels.values())) == 1,
                ", ".join(f"{name}: '{label or 'not recorded'}'" for name, label in labels.items())
                + ("" if len(set(labels.values())) == 1 else
                   ". The Vicon tilt offset moves when the hat is refitted, so these flights "
                   "do not make one calibration"))


def _hover_rpm(run, hovers):
    """Sum of the four motor speeds in the hovers of one flight, which is what
    "spin" is measured against. NaN if no hover is long enough to tell."""
    sums = []
    for hover in hovers:
        rows = analysis.cut(run.cf, hover["t0"], hover["t1"], skip_start=HOVER_SKIP_S)
        rows = rows[rows.rpm_sum.notna()]
        if len(rows) >= 2 and rows.t.iloc[-1] - rows.t.iloc[0] >= HOVER_MIN_S:
            sums.append(float(rows.rpm_sum.mean()))
    return float(np.mean(sums)) if sums else float("nan")


def _steady_passes(run, report, with_rpm):
    """One flight's steady passes: (one row per pass, one row per second of
    each pass, the hover motor speed). None if the flight cannot be used."""
    name = run.folder.name
    analysis.add_drag_signals(run)
    hovers = [h for h in run.steps(kind="hold") if h["label"].startswith("hover_")]
    lines = run.steps(kind="line")
    if not hovers or not lines:
        report.gate(f"flight {name} is complete", False, "no hover or no passes")
        return None
    direction = run.meta.get("direction", lines[0]["label"].split("_")[0])
    # Rotor speed in the hover of THIS flight is what "spin" is measured against.
    rpm_hover = _hover_rpm(run, hovers) if with_rpm else None
    if with_rpm and not np.isfinite(rpm_hover):
        longest = max(h["t1"] - h["t0"] for h in hovers)
        report.gate(f"hover long enough ({direction})", False,
                    f"too little steady data in {name}: its longest hover lasted {longest:.1f} s, "
                    f"and the hover motor speed needs {HOVER_MIN_S:g} s after the first "
                    f"{HOVER_SKIP_S:g} s. This flight is left out")
        return None
    table = analysis.drag_points(run, lines + hovers, rpm_hover)
    piece = analysis.drag_points(run, lines + hovers, rpm_hover, window_s=1.0)
    table["direction"], piece["direction"] = direction, direction
    # A stretch in which Vicon lost the drone or a motor speed is missing has
    # no value for the fit: it is counted and left out.
    needed = ["u_x", "u_y", "spin"] + [f"{way}_{axis}" for way in WAYS for axis in "xy"]
    steady, whole = table.seconds > 0, np.isfinite(table[needed]).all(axis=1)
    passes = table.speed_cmd > 0
    piece = piece[(piece.seconds > 0) & np.isfinite(piece[needed]).all(axis=1)]
    report.note(f"{name}: {direction:8s} {int((steady & whole).sum())} steady stretches, "
                f"{table.seconds[steady & whole].sum():.0f} s in all")
    missed = sorted(set(table.speed_cmd[passes & ~steady]))
    report.gate(f"every pass has a steady part ({direction})", not (passes & ~steady).any(),
                f"{int((passes & steady).sum())} of {int(passes.sum())} passes"
                + (f"; none at {', '.join(f'{v:g}' for v in missed)} m/s: too little steady "
                   "data there (lane too short for that speed?)" if missed else ""))
    if (steady & ~whole).any():
        report.gate(f"no gaps in the steady stretches ({direction})", False,
                    f"{int((steady & ~whole).sum())} left out: Vicon lost the drone, or a "
                    "motor speed was missing, during them")
    table = table[steady & whole]
    # The drone's own heading against Vicon's, at its worst over the passes and hovers.
    worst = float(table.yaw_error.abs().max()) if len(table) else float("nan")
    report.gate(f"heading agrees with Vicon ({direction})", worst < HEADING_ERROR_DEG,
                f"the drone's own heading was up to {worst:.1f} deg from Vicon's "
                f"(limit {HEADING_ERROR_DEG:g}): "
                + ("it flew straight" if worst < HEADING_ERROR_DEG else
                   f"it flew crabwise, so the '{direction}' passes were not along one axis")
                if np.isfinite(worst) else "not known: no steady stretch to measure it on")
    if not len(table):
        return None
    return table, piece, rpm_hover


def _offset_against_hover(run, report, axis, word, fit):
    """Compare the fitted accelerometer offset with E5's hover: a steady
    draught along the lane moves the first and not the second."""
    hover = handoff.get(run.drone_name, "e05.acc_lean_offset_deg", None, run.simulated)
    if hover is None or not _usable(fit):
        report.note("Offset against the E5 hover: not compared (no E5 heading sweep is saved "
                    "for this drone)." if hover is None else
                    "Offset against the E5 hover: not compared (no accelerometer fit).")
        return
    # Units. E5 saves what the accelerometer reads in a still hover as a LEAN
    # in degrees (front, left): lean = atan(-acc.x / acc.z), and likewise for
    # acc.y. The "acc" signal fitted here is the same reading in m/s^2:
    # -g x acc.x, with acc.x in units of g. In a hover acc.z reads 1 g (thrust
    # equals weight), so
    #     signal (m/s^2) = g x tan(lean).
    # Dividing a difference in m/s^2 by k (1/s) then gives an airspeed in m/s.
    expected = G * np.tan(np.radians(hover["xy".index(axis)]))
    as_airspeed = (fit["offset"] - expected) / fit["k"]
    where = handoff.about(run.drone_name, "e05.acc_lean_offset_deg", run.simulated)
    # More airspeed than Vicon saw, all flight long, means the air itself was
    # moving the other way along that axis: nose to tail, or left to right.
    if axis == "x":
        flow = "from its nose to its tail" if as_airspeed > 0 else "from its tail to its nose"
    else:
        flow = "from its left to its right" if as_airspeed > 0 else "from its right to its left"
    report.gate(f"offset agrees with the E5 hover ({word})", abs(as_airspeed) < OFFSET_AIRSPEED_MS,
                f"accelerometer offset {_num(fit['offset'], 3, True)} m/s^2 here, "
                f"{_num(expected, 3, True)} from the E5 hover "
                f"({where.get('run') or 'run not recorded'}). The difference is what "
                f"{abs(as_airspeed):.3f} m/s of air moving past the drone {flow} would give "
                f"(limit {OFFSET_AIRSPEED_MS:g}): a steady draught along the lane, or a "
                "sensor zero that has moved since E5")


def main():
    parser = analysis.analysis_parser(__doc__)
    parser.add_argument("more", nargs="*", help="further run folders (other directions)")
    args = parser.parse_args()
    if args.run:
        folders = [analysis.find_run(f, EXPERIMENT) for f in [args.run] + args.more]
        once = list(dict.fromkeys(folder.resolve() for folder in folders))
        if len(once) < len(folders):              # counted twice, a flight would make
            print("Note: a run folder was given more than once; it is used once.")   # the
            folders = once                        # fit look more certain than it is
    else:                                         # the newest flight of each direction
        newest = {}
        for folder in analysis.find_runs(EXPERIMENT, args.dry_run):
            newest[folder.name.split("_", 1)[-1]] = folder
        folders = sorted(newest.values())
        if not folders:
            raise SystemExit("No E6 run found. Give the run folders.")
    runs = [analysis.load(folder, need_vicon=True) for folder in folders]
    values, report = analyse(runs)
    print("\nDRAFT analysis: read the 'to decide' list at the top of this file before "
          "relying on these numbers.")
    analysis.finish(runs[0], EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
