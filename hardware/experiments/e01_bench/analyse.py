"""E1 analysis: settle time, gyro bias, noise at rest, and the drone's own tilt offset.

WHAT IT IS FOR
    Turns one E1 recording into the numbers later experiments need: the
    warm-up time (used as the minimum wait before every flight), the gyro
    bias and heading creep, how noisy each sensor is at rest, and the tilt
    the drone reports when level.

HOW IT RUNS
    python experiments/e01_bench/analyse.py [run folder] [--save]
    With no folder it takes the newest E1 run. Nothing is connected.

WHAT IT RECORDS
    Nothing new. With --save, the values at the end go into
    hardware/calibration/<drone>.json for later experiments to read.
    The warm-up time is only among them when this run really measured it
    (see the first two warning signs).

WHAT TO EXPECT
    Every line marked PASS. A settle time of up to 1 to 2 minutes (from your
    desk notes). A tilt offset of a few tenths of a degree that repeats when
    the drone comes back to its first heading, on a surface that is level to
    within a degree. The PASS limits are starting values, chosen before any
    real run.

WARNING SIGNS
    CHECK on "warm-up could be measured": the recording began long after
    power-on, when the tilt had already settled, so it cannot say how long
    settling takes. Switch the drone off and on and start run.py at once.
    CHECK on "tilt has stopped creeping": the tilt was still moving when the
    first stretch ended, so the settle time read from it is too small. It is
    not offered for saving. Repeat with a longer --warmup-s.
    CHECK on "gyro bias" or "heading creep": the drone was disturbed at
    power-on; repeat E1 after a power-cycle with the drone left still.
    CHECK on "four headings fit": the drone was not turned on one spot, or
    the surface gives. Repeat on a firmer surface.
    CHECK on "surface is level": the table slopes by more than a degree. The
    offsets are worked out as "what the drone reads when level", and that
    only holds on a surface that is nearly level. Use a flatter one.
"""
# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools: loading a run, noise statistics, PASS/CHECK lines.
from windmap_hw import analysis
from windmap_hw.analysis import section

EXPERIMENT = "e01_bench"

# --- The pass numbers. All are starting values, chosen before any real run. ---
SETTLED_DEG = 0.10        # "settled" = within this of the final value
MARGIN_S = 30.0           # added to the measured settle time before it is used
MIN_WARMUP_S = 60.0       # never wait less than this, whatever E1 measured
# "A cold start": the recording began within this many seconds of power-on.
# If it began this early and the tilt was already settled, the warm-up is "at
# most 30 s", which with the margin is the minimum wait anyway: nothing is
# lost. If it began LATER and the tilt was already settled, the run cannot
# say when it settled, only that it was before the recording began.
COLD_START_S = MIN_WARMUP_S - MARGIN_S
CREEP_DEG = SETTLED_DEG / 2     # most the tilt may still change over the last minute
GYRO_BIAS_DPS = 0.1       # largest average gyro reading at rest, any axis
HEADING_CREEP_DPS = 0.1   # fastest the heading may creep at rest
FIT_LEFTOVER_DEG = 0.1    # four headings: most the drone-plus-table split may leave over
REPEAT_DEG = 0.1          # back at the first heading: most the tilt may differ
LEVEL_DEG = 1.0           # steepest slope of the surface for the offsets to count as "level"
LOST_PCT = 0.5            # most radio packets lost, per block of the log


def analyse(run):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    cf = run.cf
    cf["boot_s"] = cf.tick_ms / 1000.0            # seconds since the drone was switched on
    warm = analysis.cut(cf, *_times(run, "warmup"))
    if len(warm) < 3000:
        raise SystemExit("The warm-up stretch is shorter than 30 s: nothing to analyse.")
    rate = 1.0 / np.median(np.diff(warm.t))

    # --- 1. how long the reported tilt takes to settle -------------------------
    section("Warm-up: how long until the reported tilt holds still")
    last = warm[warm.t > warm.t.iloc[-1] - 30.0]            # the final 30 s = "settled"
    settle = warm.boot_s.iloc[0]
    for name in ("lean_x", "lean_y"):
        t, means = analysis.block_means(warm.boot_s, warm[name])
        off = np.abs(means - last[name].mean()) > SETTLED_DEG
        if off.any():
            settle = max(settle, float(t[off][-1]) + 1.0)
        report.note(f"{name}: {_signed(means[0], 2)} deg at {t[0]:.0f} s after power-on, "
                    f"{_signed(last[name].mean(), 2)} deg at the end")
    started = float(warm.boot_s.iloc[0])
    # Two ways this recording can fail to measure the warm-up. In both, the
    # number it would give is wrong in a way that matters (every later flight
    # waits that long), so it is left out of the values at the end.
    #   Started too late: the settling was over before the recording began.
    already = settle <= started + 1.0
    too_late = already and started > COLD_START_S
    if too_late:
        report.gate("warm-up could be measured", False,
                    f"the tilt was already settled when recording began, {started:.0f} s after "
                    "power-on. That only says the warm-up is shorter than that, not how long "
                    "it is: started too late to measure the warm-up; repeat from a cold start "
                    f"(switch on, then start run.py within {COLD_START_S:.0f} s)")
    elif already:
        report.gate("warm-up could be measured", True,
                    f"already settled when recording began, {started:.0f} s after power-on: "
                    "the warm-up time is at most that")
    else:
        report.gate("warm-up could be measured", True,
                    f"settled to within {SETTLED_DEG} deg at {settle:.0f} s after power-on")
    #   Still creeping at the end: "settled" above means "close to the final
    #   value", and the final value is not final yet. The time read is too small.
    late = warm[warm.t > warm.t.iloc[-1] - 60.0]
    still_moving = max(abs(late[n][late.t < late.t.iloc[0] + 30].mean() - last[n].mean())
                       for n in ("lean_x", "lean_y"))
    creeping = not still_moving < CREEP_DEG
    report.gate("tilt has stopped creeping", not creeping,
                f"last two half-minutes differ by {still_moving:.3f} deg (limit {CREEP_DEG:g})"
                + ("; the settle time above is therefore too small. Repeat with a longer "
                   "--warmup-s" if creeping else ""))
    warmup_s = max(MIN_WARMUP_S, settle + MARGIN_S)
    warmup_measured = not (too_late or creeping)
    if warmup_measured:
        report.note(f"Warm-up time to use before flights: {warmup_s:.0f} s "
                    f"(settle time + {MARGIN_S:.0f} s, at least {MIN_WARMUP_S:.0f} s)")
    else:
        report.note("Warm-up time to use before flights: not measured by this run, so it is "
                    "not among the values below. (Flights go on using the value saved "
                    "before, or the built-in default if none was.)")

    # The raw sensors can drift too as the board warms up.
    first = warm[warm.t < warm.t.iloc[0] + 30.0]
    drift = [last[n].mean() - first[n].mean() for n in ("acc_lean_x", "acc_lean_y")]
    report.note(f"Accelerometer tilt, first 30 s to last 30 s: {_signed(drift[0])}, "
                f"{_signed(drift[1])} deg (the raw sensor warming up)")

    # --- 2. gyro bias and heading creep -----------------------------------------
    section("Gyro at rest")
    bias = [float(late[f"gyro.{a}"].mean()) for a in "xyz"]
    report.gate("gyro bias", max(abs(b) for b in bias) < GYRO_BIAS_DPS,
                f"x {_signed(bias[0])}, y {_signed(bias[1])}, z {_signed(bias[2])} deg/s "
                f"(limit {GYRO_BIAS_DPS:g})")
    yaw = np.degrees(np.unwrap(np.radians(late.yaw.to_numpy())))
    creep = analysis.fit_line(late.t - late.t.iloc[0], yaw)["slope"]
    report.gate("heading creep", abs(creep) < HEADING_CREEP_DPS,
                f"{_signed(creep)} deg/s (limit {HEADING_CREEP_DPS:g})")

    # --- 3. noise at rest ---------------------------------------------------------
    section("Noise at rest (last minute of the warm-up stretch)")
    noise = {}
    for name, unit, scale in (("acc.x", "mg", 1000.0), ("acc.y", "mg", 1000.0),
                              ("acc.z", "mg", 1000.0), ("gyro.x", "deg/s", 1.0),
                              ("lean_x", "deg", 1.0), ("lean_y", "deg", 1.0),
                              ("acc_lean_x", "deg", 1.0), ("acc_lean_y", "deg", 1.0)):
        n = noise[name] = analysis.noise(late[name] * scale, rate)
        report.note(f"{name:11s} each sample {n['std']:.4f} {unit:5s} 1 s averages "
                    f"{n['std_1s']:.4f} {unit:5s} stays alike for {n['corr_s']:.2f} s")

    # --- 4. the four headings: the drone's offset against the table's slope --------
    section("Tilt at four headings")
    stretches = [("warmup", late)]
    for step in run.steps(kind="rest"):
        if step["label"] != "warmup":
            stretches.append((step["label"], analysis.cut(cf, step["t0"], step["t1"],
                                                          skip_start=5.0)))
    # How far the drone was turned comes from its own heading (the gyro felt
    # the turn), less the creep measured above over the time that has passed.
    yaw0, t_yaw0 = analysis.mean_angle(late.yaw), late.t.mean()
    rows = []
    for label, part in stretches:
        turned = analysis.mean_angle(part.yaw) - creep * (part.t.mean() - t_yaw0)
        heading = float(analysis.angle_diff(turned, yaw0))
        rows.append((label, heading, part.lean_x.mean(), part.lean_y.mean(),
                     part.acc_lean_x.mean(), part.acc_lean_y.mean()))
        # shown as 0 to 360 anticlockwise, the way the instructions give it
        # (rounded, then + 0.0, so that a turn of -0.04 prints as 0.0, not -0.0)
        shown = round((heading + 0.5) % 360.0 - 0.5, 1) + 0.0
        report.note(f"{label:16s} turned {shown:6.1f} deg   reported lean "
                    f"{_signed(rows[-1][2])}, {_signed(rows[-1][3])}   accelerometer "
                    f"{_signed(rows[-1][4])}, {_signed(rows[-1][5])} deg")
    headings = [r[1] for r in rows]
    spread = np.ptp(np.unwrap(np.radians(sorted(headings)))) if len(rows) > 2 else 0.0
    values_offset, slope, leftover = [float("nan")] * 2, [float("nan")] * 2, float("nan")
    acc_offset = [float("nan")] * 2
    if len(rows) >= 4 and np.degrees(spread) > 120.0:
        bx, by, rx, ry, leftover = analysis.split_headings(
            headings, [r[2] for r in rows], [r[3] for r in rows])
        ax, ay, _, _, acc_left = analysis.split_headings(
            headings, [r[4] for r in rows], [r[5] for r in rows])
        values_offset, slope, acc_offset = [bx, by], [rx, ry], [ax, ay]
        report.note(f"Fixed to the drone (its own offset): lean {_signed(bx)}, {_signed(by)} deg "
                    f"[accelerometer: {_signed(ax)}, {_signed(ay)}]")
        report.note(f"Fixed to the table (its slope):       {_signed(rx)}, {_signed(ry)} deg")
        report.gate("four headings fit", max(leftover, acc_left) < FIT_LEFTOVER_DEG,
                    f"left over {leftover:.3f} deg (accelerometer {acc_left:.3f}; "
                    f"limit {FIT_LEFTOVER_DEG:g})")
        # The offsets above are handed on as "what the drone reads when
        # level". Splitting them from the table's slope assumes small angles,
        # so they are only as good as the table is level.
        steep = float(np.hypot(rx, ry))
        report.gate("surface is level", steep < LEVEL_DEG,
                    f"the table slopes by {steep:.2f} deg (limit {LEVEL_DEG:g})"
                    + ("" if steep < LEVEL_DEG else ": find a flatter surface, the offsets "
                       "are only as good as 'level'"))
        again = [r for r in rows if r[0].endswith("_again")]
        if again:
            back = max(abs(again[0][4] - rows[0][4]), abs(again[0][5] - rows[0][5]))
            report.gate("offset repeats", back < REPEAT_DEG,
                        f"back at the first heading the accelerometer tilt differs by "
                        f"{back:.3f} deg (limit {REPEAT_DEG:g})")
    else:
        report.gate("four headings fit", False, "fewer than four different headings recorded")

    # --- 5. the recording itself ----------------------------------------------------
    section("Recording")
    lost = run.meta.get("log_lost_pct", [])
    report.gate("few packets lost", all(p < LOST_PCT for p in lost),
                (", ".join(f"{p:.2f} %" for p in lost) + f" lost per block (limit {LOST_PCT:g})")
                if lost else "not recorded for this run")
    report.note(f"Battery at rest: {late['pm.vbat'].mean():.2f} V")

    values = {}
    if warmup_measured:           # never hand on a warm-up time this run did not measure
        values["e01.warmup_s"] = (round(warmup_s, 0), "s", "minimum wait before every flight")
    values.update({
        "e01.gyro_bias_dps": ([_tidy(b, 4) for b in bias], "deg/s", "E5: floor for gyro readings"),
        "e01.heading_creep_dps": (_tidy(creep, 4), "deg/s", "compare with the pre-flight limit (0.3 deg/s)"),
        "e01.rest_lean_offset_deg": ([_tidy(v, 3) for v in values_offset], "deg",
                                     "E5: reported tilt when level (front, left)"),
        "e01.rest_acc_lean_offset_deg": ([_tidy(v, 3) for v in acc_offset], "deg",
                                         "E5: accelerometer tilt when level (front, left)"),
        "e01.rest_lean_noise_1s_deg": (round(max(noise["lean_x"]["std_1s"],
                                                 noise["lean_y"]["std_1s"]), 4), "deg",
                                       "E5: noise floor of 1 s tilt averages"),
        "e01.rest_acc_noise_mg": (round(max(noise["acc.x"]["std"], noise["acc.y"]["std"]), 3),
                                  "mg", "E5: accelerometer noise with motors off"),
    })
    return values, report


def _times(run, label):
    steps = run.steps(label=label)
    if not steps:
        raise SystemExit(f"This run has no '{label}' stretch in events.csv.")
    return steps[0]["t0"], steps[0]["t1"]


def _tidy(value, digits):
    """A number rounded to `digits` decimals. Adding 0.0 afterwards turns the
    "-0.0" that rounding a tiny negative number leaves into a plain 0.0."""
    return round(float(value), digits) + 0.0


def _signed(value, digits=3):
    """A number as text with its sign, e.g. +0.160. Never "-0.000"."""
    return f"{_tidy(value, digits):+.{digits}f}"


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run))
    values, report = analyse(run)
    analysis.finish(run, EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
