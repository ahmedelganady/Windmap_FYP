"""E2 analysis: do the drone and Vicon agree on position, heading, tilt and time?

WHAT IT IS FOR
    Checks the E2 recording stretch by stretch and gives a clear yes or no on
    whether the Vicon-to-drone bridge can be trusted for flight. It also
    measures corrections later analyses use: how late Vicon's time stamps are
    against the drone's log, how the marker hat is tilted relative to the
    drone's own sensor, how far Vicon's "vertical" leans against gravity, and
    Vicon's noise on a still drone.

HOW IT RUNS
    python experiments/e02_vicon_agreement/analyse.py [run folder] [--save]

WHAT IT RECORDS
    Nothing new. With --save those values go into
    hardware/calibration/<drone>.json. A value that could not be measured
    (its stretch missing, Vicon not tracking, the time lag not found) is
    shown as "no value" in the list at the end and is never saved.

WHAT TO EXPECT
    Every line PASS: every stretch recorded and seen by Vicon; position
    within 3 cm, heading within 5 degrees and the resting drone within 3
    degrees of level as Vicon sees it (these three are the pre-flight
    limits); tilt and turn-rate matches close to +1.0; the hat turned less
    than 3 degrees about the vertical on the drone; Vicon within about 30 ms
    of the drone's clock; hat tilt the same at all four headings once the
    lean of Vicon's vertical is taken out. The limits are starting values,
    chosen before any real run.

WARNING SIGNS
    "no Vicon data" or "too little motion" on a line: that stretch could not
    be judged at all. It is a CHECK, never a pass. Repeat the run.
    A stretch "not in the recording": the run was stopped early. What that
    stretch checks was never checked.
    A match near -1.0: that axis is flipped between Vicon and the drone.
    A match near 0, or a hat twist near 90 degrees: the two are measuring
    different axes (the Vicon object is turned on the drone).
    A hat twist of more than a few degrees: the hat was fitted turned, or
    the Vicon object's front is not the drone's front. Vicon's tilt is then
    split wrongly between "forward" and "sideways" in every later analysis.
    Timing "not found", or the two turning in opposite directions: the lag
    is outside what the search covers, or the heading axis is mirrored.
    Hat tilt left over at some headings: the hat is loose.
    A resting tilt over the pre-flight limit: the hat sits crooked, and the
    take-off check would refuse every flight.
"""
import math

# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools: loading a run, fits, PASS/CHECK lines.
from windmap_hw import analysis
from windmap_hw.analysis import section
# The pre-flight limits, so that E2 checks against the same numbers the
# take-off check will use.
from windmap_hw.safety import Limits

EXPERIMENT = "e02_vicon_agreement"
EST = ["stateEstimateZ.x", "stateEstimateZ.y", "stateEstimateZ.z"]      # millimetres

# The stretches run.py records (their labels in events.csv), and what each is
# for. A run that was stopped early lacks the later ones.
STILLS = ["still_0", "still_90", "still_180", "still_270"]
STAGES = {"still_0": "position, heading and hat tilt at rest",
          "still_90": "position, heading and hat tilt at rest",
          "still_180": "position, heading and hat tilt at rest",
          "still_270": "position, heading and hat tilt at rest",
          "walk": "position while moving",
          "tilt": "tilt directions and the hat's twist",
          "twist": "turn rates and the time lag",
          "still_end": "position and heading after being carried"}

# --- The pass numbers. All are starting values, chosen before any real run. ---
POSITION_M = Limits().start_error_m          # 0.03: drone's position against Vicon, at rest
HEADING_DEG = Limits().start_yaw_error_deg   # 5: drone's heading against Vicon, at rest
REST_TILT_DEG = Limits().start_tilt_deg      # 3: tilt Vicon may report for the resting drone
TRACKED = 0.95            # a stretch is judged only if Vicon tracked the drone in this share of its frames
STILL_SKIP_S = 4.0        # left out at the start of each still stretch (the drone was just let go)
CARRY_SKIP_S, CARRY_END_S = 3.0, 0.5    # left out at the start and end of each carried stretch
MIN_S = 1.0               # a stretch with less than this left after those cuts is not judged
HAT_LOOSE_DEG = 0.15      # most the hat tilt may be off from "fixed to the drone" at any one
                          # heading. (A hat that slips by 0.3 deg at one heading leaves about
                          # half of that: the fit absorbs the rest.)
ECHO_M = 0.01             # the position the drone says it received, against Vicon
WALK_RMS_M = 0.10         # position while carried (includes the radio delay)
TILT_MATCH = (0.85, 1.15)       # accelerometer tilt per degree of Vicon tilt (want 1.0)
TILT_SWING_DEG = 10.0     # the drone must be tilted through this much for a match to mean anything
HAT_TWIST_DEG = 3.0       # most the hat may be turned about the vertical on the drone
SEARCH_S = 0.25           # the time lag is looked for between minus and plus this
LATE_S = 0.03             # largest time lag between Vicon and the drone's log
ALIKE = 0.9               # how alike the two turn rates must look once lined up (1 = same shape)
RATE_MATCH = (0.8, 1.2)         # gyro turn rate per deg/s of Vicon turn rate (want 1.0)
RATE_SWING_DPS = 5.0      # typical turn rate needed for a match to mean anything
# Wording only, not a pass limit: a match below this is described as "opposite sign".
OPPOSITE = -0.5


def analyse(run):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    cf, vicon = run.cf, run.vicon
    if vicon is None:
        raise SystemExit("This run has no Vicon data.")
    # Vicon's pose at the moment of every drone sample, so the two can be
    # compared. Where Vicon lost the drone these are NaN ("no value"), which
    # the averages below leave out.
    for name in ("x", "y", "z", "lean_x", "lean_y"):
        cf["v_" + name] = analysis.onto(cf.t, vicon, name)
    cf["pos_error"] = np.sqrt(sum((cf[e] / 1000.0 - cf["v_" + a]) ** 2
                                  for e, a in zip(EST, "xyz")))

    # --- 0. is every stretch there? ------------------------------------------------
    # A run stopped with Ctrl-C lacks its later stretches. What they check
    # was then never checked, which must not read as "passed".
    section("The recording")
    missing = [label for label in STAGES if _stage(run, label) is None]
    for label in missing:
        report.gate(f"'{label}' recorded", False,
                    "this stretch is not in the recording (stopped early?). Not checked "
                    f"because of that: {STAGES[label]}")
    if not missing:
        report.gate("every stretch recorded", True, ", ".join(STAGES))

    # --- 1. sitting still at four headings ---------------------------------------
    section("Sitting still")
    rows = []                      # one per still stretch that can be used
    for label in STILLS + ["still_end"]:
        step = _stage(run, label)
        if step is None:
            continue
        t0, t1 = step["t0"] + STILL_SKIP_S, step["t1"]
        if not (_long_enough(report, label, t0, t1) and _seen(report, run, label, t0, t1)):
            continue                   # the CHECK line just printed says why
        part, seen = analysis.cut(cf, t0, t1), analysis.cut(vicon, t0, t1)
        row = {"label": label,
               "heading": analysis.mean_angle(seen.yaw),            # as Vicon sees it
               "pos": float(part.pos_error.mean()),
               "yaw": float(analysis.angle_diff(analysis.mean_angle(part.yaw),
                                                analysis.mean_angle(seen.yaw))),
               # Vicon's lean minus the accelerometer's, along the drone's own
               # forward and left axes. The floor's slope cancels: both sit on it.
               "off_x": float((part.v_lean_x - part.acc_lean_x).mean()),
               "off_y": float((part.v_lean_y - part.acc_lean_y).mean()),
               "tilt": _tilt_deg(float(seen.roll.mean()), float(seen.pitch.mean())),
               "noise_mm": 1000.0 * float(np.sqrt(seen.x.var() + seen.y.var() + seen.z.var())),
               "noise_deg": float(max(seen.lean_x.std(), seen.lean_y.std()))}
        rows.append(row)
        report.note(f"{label:10s} position {100 * row['pos']:4.1f} cm from Vicon   heading "
                    f"{_signed(row['yaw'], 1):>6s} deg   hat minus sensor tilt "
                    f"{_signed(row['off_x'], 2)}, {_signed(row['off_y'], 2)} deg   "
                    f"Vicon sees it tilted {row['tilt']:.1f} deg")
    nothing = "no still stretch could be used, so there is nothing to compare"
    worst_pos = max((r["pos"] for r in rows), default=float("nan"))
    worst_yaw = max((abs(r["yaw"]) for r in rows), default=float("nan"))
    worst_tilt = max((r["tilt"] for r in rows), default=float("nan"))
    _gate(report, "position agrees", worst_pos, worst_pos < POSITION_M,
          f"worst {100 * worst_pos:.1f} cm (limit {100 * POSITION_M:g})", nothing)
    _gate(report, "heading agrees", worst_yaw, worst_yaw < HEADING_DEG,
          f"worst {worst_yaw:.1f} deg (limit {HEADING_DEG:g})", nothing)

    # The hat's tilt, the lean of Vicon's vertical, and a loose hat: told
    # apart by turning the drone. The part of (Vicon lean - accelerometer
    # lean) that turns WITH the drone is how the hat sits on it. The part that
    # stays put in the ROOM is Vicon's "vertical" leaning against gravity
    # (Vicon's floor plane is set when its cameras are calibrated; nothing
    # makes it exactly level). What fits neither changes from one heading to
    # the next for no reason: the hat moved.
    four = [r for r in rows if r["label"] in STILLS]
    headings = [r["heading"] for r in four]
    hat, vertical = [float("nan")] * 2, [float("nan")] * 2
    if len(four) >= 3 and _spread_deg(headings) > 120.0:
        off_x, off_y = (np.array([r[k] for r in four]) for k in ("off_x", "off_y"))
        bx, by, rx, ry, _ = analysis.split_headings(headings, off_x, off_y)
        hat, vertical = [bx, by], [rx, ry]
        # what the two parts together predict at each heading, and how far off that is
        room_x, room_y = analysis.to_body(rx, ry, np.array(headings))
        left = np.hypot(off_x - bx - room_x, off_y - by - room_y)
        report.note(f"Turns with the drone (how the hat sits on it):  {_signed(bx)}, "
                    f"{_signed(by)} deg (front, left)")
        report.note(f"Fixed in the room (Vicon's vertical against gravity):  {_signed(rx)}, "
                    f"{_signed(ry)} deg (a level drone looks tipped this much towards "
                    "Vicon's +x, +y)")
        report.note("Left over at each heading:  "
                    + ", ".join(f"{r['label']} {v:.2f}" for r, v in zip(four, left)) + " deg")
        loose = float(left.max())
        report.gate("hat tilt is fixed to the drone", loose < HAT_LOOSE_DEG,
                    f"at most {loose:.2f} deg left over at one heading (limit {HAT_LOOSE_DEG:g})"
                    + ("" if len(four) == 4 else f", from only {len(four)} of the 4 headings")
                    + ("" if loose < HAT_LOOSE_DEG else ": the hat looks loose"))
    else:
        report.gate("hat tilt is fixed to the drone", False,
                    f"needs the drone seen by Vicon at three or more different headings; "
                    f"this run has {len(four)} that can be used")
    # The take-off check refuses to fly unless Vicon sees the drone level. A
    # hat that sits crooked on the drone fails that check before every flight.
    _gate(report, "resting tilt inside the pre-flight limit", worst_tilt,
          worst_tilt < REST_TILT_DEG,
          f"Vicon sees the resting drone tilted by up to {worst_tilt:.1f} deg "
          f"(limit {REST_TILT_DEG:g})"
          + ("" if worst_tilt < REST_TILT_DEG else ": the take-off check 'level and still' "
             "would refuse. Most likely the hat sits crooked: refit it"), nothing)
    noise_mm = float(np.median([r["noise_mm"] for r in rows])) if rows else float("nan")
    noise_deg = float(np.median([r["noise_deg"] for r in rows])) if rows else float("nan")
    if rows:
        report.note(f"Vicon noise on a still drone: {noise_mm:.2f} mm, {noise_deg:.3f} deg")

    # --- 2. does the drone receive what the bridge sends? --------------------------
    section("Positions reaching the drone")
    echo, why = float("nan"), "no still stretch could be used to compare them on"
    if run.slow is None or "ext_pos.X" not in run.slow:
        why = "this run did not log the positions the drone received"
    elif rows:
        first = _stage(run, rows[0]["label"])
        slow = run.slow[run.slow.t.between(first["t0"] + STILL_SKIP_S, first["t1"])]
        echo = float(np.sqrt(sum((slow[f"ext_pos.{a.upper()}"] - analysis.onto(slow.t, vicon, a)) ** 2
                                 for a in "xyz")).median())
        why = "no position was logged while Vicon had data"
    _gate(report, "positions reach the drone", echo, echo < ECHO_M,
          f"the position the drone says it received is {1000 * echo:.1f} mm from Vicon "
          f"(limit {1000 * ECHO_M:g})", why)
    bridge = run.meta.get("bridge")
    if bridge is None:
        report.note("Estimator restored at the end: not recorded for this run")
    else:
        report.gate("estimator restored", bridge.get("estimator_restored") is True,
                    "the drone was put back to its usual estimator" if
                    bridge.get("estimator_restored") else "NOT restored: power-cycle the drone")
        report.gate("bridge stayed up", not bridge.get("lost") and bridge.get("jumps", 0) == 0,
                    f"{bridge.get('sent')} sent, {bridge.get('skipped')} skipped, "
                    f"{bridge.get('jumps')} jumps")

    # --- 3. carried while walking ----------------------------------------------------
    section("Carried while walking")
    t0, t1 = _carried(run, "walk")
    if t0 is None:
        report.note("Not recorded.")
    elif _long_enough(report, "walk", t0, t1):
        # If Vicon lost the drone on the way, THAT is the finding. It is
        # named first, so it is not mistaken for a position disagreement.
        whole = _seen(report, run, "walk", t0, t1)
        error = analysis.rmse(analysis.cut(cf, t0, t1).pos_error)     # only where Vicon had data
        _gate(report, "position follows while moving", error, error < WALK_RMS_M,
              f"{100 * error:.1f} cm RMS from Vicon (limit {100 * WALK_RMS_M:g}; includes "
              "radio delay)" + ("" if whole else "; only over the part Vicon saw, and the "
                                "drone's estimate drifts while Vicon is away"),
              "no Vicon data during the walk")

    # --- 4. slow tilts: do both lean the same way? -------------------------------------
    section("Slow tilts (accelerometer against Vicon)")
    t0, t1 = _carried(run, "tilt")
    if t0 is None:
        report.note("Not recorded.")
    elif _long_enough(report, "tilt", t0, t1) and _seen(report, run, "tilt", t0, t1):
        _tilts(report, analysis.cut(cf, t0, t1))

    # --- 5. quick twists: turn rates and timing ------------------------------------------
    section("Quick twists (gyro against Vicon)")
    late = float("nan")
    t0, t1 = _carried(run, "twist")
    if t0 is None:
        report.note("Not recorded.")
    elif _long_enough(report, "twist", t0, t1) and _seen(report, run, "twist", t0, t1):
        late = _twists(report, vicon, analysis.cut(cf, t0, t1))

    values = {
        "e02.vicon_late_s": (_tidy(late, 4), "s", "every later analysis: lining up Vicon and the drone"),
        "e02.hat_lean_offset_deg": ([_tidy(v, 3) for v in hat], "deg",
                                    "E5-E7: Vicon tilt minus sensor tilt (front, left)"),
        "e02.vicon_vertical_deg": ([_tidy(v, 3) for v in vertical], "deg",
                                   "E5: room draught from Vicon tilt"),
        "e02.vicon_noise_mm": (_tidy(noise_mm, 3), "mm", "E5: floor for position hold"),
        "e02.vicon_lean_noise_deg": (_tidy(noise_deg, 4), "deg", "E5: floor for tilt"),
        "e02.still_position_error_m": (_tidy(worst_pos, 4), "m", "compare with the pre-flight limit (3 cm)"),
    }
    return values, report


def _tilts(report, part):
    """The slow-tilt stretch: does the accelerometer lean the way Vicon says,
    by the same amount, and is the hat turned about the vertical?

    The accelerometer's lean is fitted as a mix of Vicon's two leans:
        felt front/back = a * seen front/back + b * seen left/right + constant
        felt left/right = c * seen front/back + d * seen left/right + constant
    With the hat straight, a and d are 1 and b and c are 0. With the hat
    turned by an angle about the vertical, a tilt to the drone's front shows
    in Vicon partly as a tilt to the side: b and c are no longer 0, and the
    angle is atan2(cross term, direct term).
    """
    words = {"x": "front/back", "y": "left/right"}
    # half-second averages: slow tilts, so this loses nothing and tames the noise
    seen = {a: analysis.block_means(part.t, part[f"v_lean_{a}"], 0.5)[1] for a in "xy"}
    felt = {a: analysis.block_means(part.t, part[f"acc_lean_{a}"], 0.5)[1] for a in "xy"}
    swing = {a: _swing(seen[a]) for a in "xy"}
    # Only an axis the drone was really tilted about can be fitted.
    moved = [a for a in "xy" if swing[a] >= TILT_SWING_DEG]
    match = {}                         # match[felt axis, seen axis]
    if moved:
        columns = [seen[a] for a in moved] + [np.ones_like(seen["x"])]
        for f in "xy":
            coef, _, _ = analysis.fit(columns, felt[f])
            for a, value in zip(moved, coef):
                match[f, a] = float(value)
    for a in "xy":
        if a not in moved:
            report.gate(f"tilt {words[a]} matches", False,
                        f"too little motion to tell: Vicon saw the drone tilt through only "
                        f"{swing[a]:.0f} deg {words[a]} (want {TILT_SWING_DEG:g} or more)")
            continue
        direct = match[a, a]
        report.gate(f"tilt {words[a]} matches", TILT_MATCH[0] < direct < TILT_MATCH[1],
                    f"match {_signed(direct, 2)} (want +1.0), over a {swing[a]:.0f} deg swing"
                    + (": opposite sign, this axis looks mirrored between Vicon and the drone "
                       "(if both tilt axes do, the hat is on back to front)"
                       if direct < OPPOSITE else ""))
    # The hat's twist, once from each direction the drone was tilted in.
    # Positive = the hat is turned anticlockwise on the drone, seen from above.
    twist = {}
    if "x" in moved:
        twist["x"] = math.degrees(math.atan2(match["y", "x"], match["x", "x"]))
    if "y" in moved:
        twist["y"] = math.degrees(math.atan2(-match["x", "y"], match["y", "y"]))
    if not twist:
        report.gate("hat is not twisted on the drone", False,
                    "too little tilting to tell which way the hat faces")
        return
    worst = max(abs(v) for v in twist.values())
    detail = ("the hat is turned " + " and ".join(
        f"{_signed(v, 1)} deg (from the {words[a]} tilts)" for a, v in twist.items())
        + f" about the vertical, anticlockwise seen from above (limit {HAT_TWIST_DEG:g})")
    if len(twist) == 2 and abs(float(analysis.angle_diff(twist["x"], twist["y"]))) > 90.0:
        detail += (". The two disagree, so this is not a simple turn of the hat: one axis "
                   "is mirrored (see the tilt matches above)")
    elif worst >= HAT_TWIST_DEG:
        detail += (". Refit the hat straight, or re-make the Vicon object with its front "
                   "along the drone's front")
    report.gate("hat is not twisted on the drone", worst < HAT_TWIST_DEG, detail)


def _twists(report, vicon, part):
    """The quick-twist stretch: the time lag between Vicon and the drone's
    log, and whether the gyro and Vicon agree on the turn rate about each
    axis. Returns the lag in seconds, or NaN if this run does not give one."""
    late = float("nan")
    no_lag = "No time lag is taken from this run"
    seen = vicon[vicon.t.between(part.t.iloc[0], part.t.iloc[-1])] if len(part) else vicon[:0]
    if len(part) < 10 or len(seen) < 10:
        # (cannot happen after the "long enough" and "seen by Vicon" checks
        # unless the drone's own log has a hole here; said plainly if it does)
        report.gate("timing", False,
                    f"too little data: {len(part)} drone samples and {len(seen)} Vicon frames "
                    f"in this stretch. {no_lag}")
        for axis in "xyz":
            report.gate(f"turn rate about {axis} matches", False,
                        "too little data was recorded to compare")
        return late
    t = seen.t.to_numpy()
    rates = {  # Vicon's turn rate about each of the drone's axes, deg/s (the rates of
               # its roll, pitch and heading angles: close enough for small tilts)
        "x": np.gradient(_smooth(seen.roll.to_numpy()), t),
        "y": np.gradient(_smooth(seen.pitch.to_numpy()), t),
        "z": np.gradient(_smooth(np.degrees(np.unwrap(np.radians(seen.yaw.to_numpy())))), t)}
    # Timing from the vertical axis, the one the twisting is about. Vicon's
    # turn rate is slid along the gyro's until the two look most alike.
    shift, alike = analysis.time_shift(part.t.to_numpy(), part["gyro.z"].to_numpy(),
                                       t, rates["z"], max_shift_s=SEARCH_S)
    if not np.isfinite(alike):
        report.gate("timing", False,
                    f"too little twisting to compare: {part.t.iloc[-1] - part.t.iloc[0]:.1f} s "
                    f"of it once the first {CARRY_SKIP_S:g} s are skipped. {no_lag}")
        for axis in "xyz":
            report.gate(f"turn rate about {axis} matches", False,
                        "too little twisting was recorded to compare")
        return late
    if alike < 0:
        # The best match is upside down. Two things look like this, and the
        # twist stretch alone cannot tell them apart.
        report.gate("timing", False,
                    f"at the best match found, Vicon and the gyro turn in OPPOSITE "
                    f"directions about the vertical (similarity {alike:.2f}). Either Vicon's "
                    "heading axis looks mirrored (then 'heading agrees' above fails too), or "
                    "the twisting was so even that the search settled half a twist away "
                    f"from the true lag. {no_lag}")
    elif not np.isfinite(shift):
        report.gate("timing", False,
                    f"not found: outside +-{1000 * SEARCH_S:.0f} ms, or the motion repeats "
                    f"(the best match sat at the edge of the range, similarity {alike:.2f}). "
                    f"{no_lag}")
    elif not alike > ALIKE:
        report.gate("timing", False,
                    f"not found: the gyro's and Vicon's turn rates do not look alike "
                    f"(similarity {alike:.2f}, want above {ALIKE:g}). {no_lag}")
    else:
        late = shift
        report.gate("timing", abs(late) < LATE_S,
                    f"Vicon's time stamps are {1000 * late:+.1f} ms late against the drone's log "
                    f"(similarity {alike:.2f}; limit {1000 * LATE_S:.0f} ms)")
    # Turn rates, with Vicon moved by the lag just found. Without a lag they
    # are compared as recorded: a poor match can then come from the timing too.
    found = np.isfinite(late)
    for axis in "xyz":
        seen_rate = np.interp(part.t + (late if found else 0.0), t, rates[axis])
        swing = float(np.std(seen_rate))
        if not swing >= RATE_SWING_DPS:
            report.gate(f"turn rate about {axis} matches", False,
                        f"too little motion to tell: Vicon saw a typical turn rate of only "
                        f"{swing:.0f} deg/s about this axis (want {RATE_SWING_DPS:g} or more)")
            continue
        slope = analysis.fit_line(seen_rate, part[f"gyro.{axis}"])["slope"]
        detail = f"match {_signed(slope, 2)} (want +1.0), typical rate {swing:.0f} deg/s"
        if not found:
            detail += (" (compared as recorded, with no time shift, because the timing was "
                       "not found; that alone can put a match off)")
        elif slope < OPPOSITE:
            detail += ": opposite sign, this axis looks mirrored between Vicon and the drone"
        report.gate(f"turn rate about {axis} matches", RATE_MATCH[0] < slope < RATE_MATCH[1],
                    detail)
    return late


def _stage(run, label):
    """The events.csv row of one stretch, or None if it was not recorded."""
    steps = run.steps(label=label)
    return steps[0] if steps else None


def _carried(run, label):
    """(start, end) of the part of a carried stretch that is analysed: the
    first seconds (the hand is still getting going) and the last half second
    are left out. (None, None) if the stretch was not recorded."""
    step = _stage(run, label)
    if step is None:
        return None, None
    return step["t0"] + CARRY_SKIP_S, step["t1"] - CARRY_END_S


def _long_enough(report, label, t0, t1):
    """Is there enough of a stretch to judge it at all? If not, this prints
    the CHECK that says so and returns False."""
    if t1 - t0 >= MIN_S:
        return True
    report.gate(f"{label} long enough", False,
                f"too little data: {max(t1 - t0, 0.0):.1f} s are left of this stretch once its "
                f"start is skipped (need {MIN_S:g}). Nothing is taken from it")
    return False


def _seen(report, run, label, t0, t1):
    """Did Vicon track the drone for (nearly) all of a stretch? If not, this
    prints the CHECK that names it and returns False."""
    raw = run.vicon_raw[(run.vicon_raw.t >= t0) & (run.vicon_raw.t <= t1)]
    tracked = raw.t[raw.valid == 1].to_numpy()
    share = len(tracked) / len(raw) if len(raw) else 0.0
    if share >= TRACKED:
        return True
    # the longest time without a tracked frame, the ends of the stretch included
    gap = float(np.diff(np.concatenate([[t0], tracked, [t1]])).max())
    report.gate(f"{label} seen by Vicon", False,
                f"no Vicon data for {100 * (1 - share):.0f} % of this stretch (tracked in "
                f"{len(tracked)} of {len(raw)} frames, longest gap {gap:.1f} s; want "
                f"{100 * TRACKED:.0f} % tracked)")
    return False


def _gate(report, name, value, ok, detail, unknown):
    """A check on a measured number. A number that could not be worked out
    (NaN) is always a CHECK, with `unknown` saying why in words: it must
    never slip through as a pass, and never print as "nan"."""
    if not np.isfinite(value):
        return report.gate(name, False, unknown)
    return report.gate(name, bool(ok), detail)


def _tilt_deg(roll_deg, pitch_deg):
    """Angle between the drone's up axis and vertical (as flight.py works it out)."""
    c = math.cos(math.radians(roll_deg)) * math.cos(math.radians(pitch_deg))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _spread_deg(headings_deg):
    """How wide a range a list of headings covers, in degrees (0 if they are all alike)."""
    if len(headings_deg) < 2:
        return 0.0
    return float(np.degrees(np.ptp(np.unwrap(np.radians(sorted(headings_deg))))))


def _swing(values):
    """Largest minus smallest of the values that are numbers (0 if there are none)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.ptp(values)) if len(values) else 0.0


def _smooth(values, width=5):
    """A light running average (5 Vicon frames, 25 ms) before differentiating."""
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _tidy(value, digits):
    """A number rounded to `digits` decimals. Adding 0.0 afterwards turns the
    "-0.0" that rounding a tiny negative number leaves into a plain 0.0."""
    return round(float(value), digits) + 0.0


def _signed(value, digits=3):
    """A number as text with its sign, e.g. +0.160. Never "-0.000"."""
    return f"{_tidy(value, digits):+.{digits}f}"


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    # align=False: this experiment MEASURES the time lag, so it must not apply one.
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run), align=False)
    values, report = analyse(run)
    analysis.finish(run, EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
