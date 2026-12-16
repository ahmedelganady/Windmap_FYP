"""E4 analysis: did this step of the first-flights ladder pass?

WHAT IT IS FOR
    Reads one E4 run, works out which step it was, and checks that step
    against its pass numbers: did the motors stop when they should, did the
    drone hold position, did the failsafe act in time. With --save, a passed
    step is written down, which is what lets the next step of the ladder start.

HOW IT RUNS
    python experiments/e04_first_flights/analyse.py [run folder] [--save]
    Run it after every E4 run, before the next one.

WHAT IT RECORDS
    Nothing new. With --save: the list of passed steps (the next step of the
    ladder reads it), and timings for you to use when settling the design of
    later experiments (how long take-off, settling and landing take, how fast
    the battery drops), in hardware/calibration/<drone>.json. No script reads
    those timings yet; E6's --plan shows one of them.

WHAT TO EXPECT
    Ground steps: motors stopped within half a second of k, and the drone
    reporting "locked" in that same half second (that shows the stop command
    itself arrived: the dead-man switch alone would take a second). Or, in
    the dead-man step, motors stopped about a second after the messages
    stopped. Flights: position held within 5 cm, height within 5 cm, landing
    within 15 cm of the point below where the descent began (after a jog that
    is wherever you flew it to). Drills: the safety action within about half
    a second of its cause (not timed for the key drill, where the key press
    is the action), the drone 5 cm lower within 1.5 s, and the motors off at
    the end with the drone under 30 cm above the floor. The two Vicon drills
    also say how far the drone's own position ran away from Vicon's while it
    landed without Vicon. That figure is what tells you whether a Vicon loss
    at flying height ends in a landing or in a drop.
    Two lines are about the safety monitor's own tests, not about the flight:
    "the take-off check has room" (how much of the commanded climb Vicon saw;
    the monitor cuts the motors under a quarter) and "furthest from where it
    was told to be" (the monitor lands the drone beyond half a metre, more
    while it is moving). Those limits were set from a simulated drone, so the
    first real flights are what show whether they leave enough room.

WARNING SIGNS
    Any CHECK on a ground step or a drill: do not fly on. That failsafe did
    not do what the rest of the safety design assumes.
    "The take-off check has room" as a CHECK, or the "furthest from where it
    was told to be" figure near its limit: the monitor is close to ending a
    good flight by mistake (a motor cut in the air drops the drone). Do not
    fly again until those limits (climb_* and follow_* in safety.py) have
    been widened to fit what the real drone does.
    "The drone's log ran to the end" as a CHECK: the radio link died during
    the run.
    Position hold or height outside the limits: the drone flies, but not well
    enough for measurements yet. Look at the Vicon agreement (E2) and the
    battery before repeating.
"""
import importlib.util
from pathlib import Path

# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools, and the store of saved results.
from windmap_hw import analysis, handoff
from windmap_hw.analysis import section
# Told: the curve the drone is commanded along during a take-off (flight.py).
from windmap_hw.flight import Told
# Limits: the safety layer's own numbers (landing speed and waits).
from windmap_hw.safety import Limits

EXPERIMENT = "e04_first_flights"
# The pass numbers. Starting values: tighten them once real flights show what is normal.
HOLD_RMS_M = 0.05         # sideways wander while hovering
HEIGHT_ERROR_M = 0.05
OVERSHOOT_M = 0.15        # climbing past the target height
LANDING_OFFSET_M = 0.15   # touchdown, from where the descent began
STOP_PROVEN_S = 0.5       # "locked" this soon after k can only be the emergency stop:
                          # the dead-man switch needs a full second to do the same
REACTION_S = 0.6          # from the trigger to the safety action
DESCENT_START_S = 1.5     # from the trigger to the drone being 5 cm lower
STEP_ARRIVE_M = 0.03      # jog: where a 10 cm step ends up
STEP_SETTLE_S = 2.0       # jog: time for a step to settle


def analyse(run):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    step = run.meta.get("step") or run.meta.get("options", {}).get("step")
    if step not in CHECKS:
        raise SystemExit(f"This run does not say which E4 step it was (found: {step}).")
    print(f"Step: {step}")
    values = {}
    CHECKS[step](run, report, values)

    section("Recording")
    lost = run.meta.get("log_lost_pct", [])
    report.gate("few packets lost", all(p < 1.0 for p in lost),
                (", ".join(f"{p:.2f} %" for p in lost) + " lost per block") if lost
                else "not recorded for this run")

    # A passed step is added to the list the ladder checks.
    passed = handoff.get(run.drone_name, "e04.passed_steps", [], run.simulated)
    if not report.failed and step not in passed:
        passed = passed + [step]
    values["e04.passed_steps"] = (passed, "", "the E4 ladder: which steps may start")
    return values, report


# --- ground steps -------------------------------------------------------------------

def check_ground_kill(run, report, values):
    section("Arming on the ground, then the k key")
    cf = run.cf
    armed = run.steps(kind="armed")
    if not report.gate("the drone armed", bool(armed),
                       "it reported ready to fly" if armed else "no 'armed' event"):
        return
    idle = analysis.cut(cf, armed[0]["t0"] + 0.5, armed[0]["t0"] + 2.0)
    report.note(f"Idle propeller speed: {idle[analysis.RPM].mean().mean():.0f} rev/min")
    kills = [e for e in analysis.safety_events(run) if e[1] == "KILL"]
    if not report.gate("k was pressed", bool(kills) and "k key" in kills[0][2],
                       kills[0][2] if kills else "no motor cut was recorded: was k pressed?"):
        return
    _motors_stop(run, report, kills[0][0], limit_s=0.5, what="after k")
    _locked(run, report)
    # Which command did it? Disarming also stops the motors, and the dead-man
    # switch also locks the drone, a second later. Only the emergency stop
    # locks it at once, and that is the command every motor cut relies on.
    locked = analysis.flag(run.cf, "locked")
    after = run.cf.t[locked & (run.cf.t >= kills[0][0] - 0.2)]
    delay = float(after.iloc[0] - kills[0][0]) if len(after) else float("nan")
    report.gate("the emergency stop itself arrived", delay < STOP_PROVEN_S,
                f"'locked' {delay:.2f} s after k (limit {STOP_PROVEN_S}; the dead-man "
                "switch alone would take 1 s)" if len(after) else
                "the drone never reported 'locked' after k")


def check_ground_deadman(run, report, values):
    section("Arming on the ground, then stopping the dead-man messages")
    _deadman(run, report, values)


def _deadman(run, report, values):
    stopped = run.steps(kind="deadman_stopped")
    if not report.gate("the drill ran", bool(stopped),
                       "dead-man messages were stopped" if stopped else
                       "no 'deadman_stopped' event: the drill did not get that far"):
        return
    t = stopped[0]["t0"]
    off = analysis.motors_off_after(run.cf, t) - t
    report.gate("motors cut by the drone itself", 0.5 <= off <= 1.8,
                f"{off:.2f} s after the messages stopped (the firmware's limit is 1 s)")
    _locked(run, report)
    values["e04.deadman_cut_s"] = (round(off, 2), "s", "the dead-man switch's real delay")


def _motors_stop(run, report, t, limit_s, what):
    off = analysis.motors_off_after(run.cf, t) - t
    report.gate("motors stopped", off <= limit_s,
                f"{off:.2f} s {what} (limit {limit_s})" if np.isfinite(off)
                else f"the motors were still turning at the end of the log {what}")
    return off


def _locked(run, report):
    locked = analysis.flag(run.cf, "locked")
    report.gate("drone locked afterwards", bool(locked[-20:].any()),
                "it reports 'locked' (power-cycle before the next run)" if locked[-20:].any()
                else "it does NOT report 'locked' at the end of the log")


# --- flights ----------------------------------------------------------------------------

def _flight(run, report, values, need_landing=True):
    """Checks every flight shares: the climb, and (if it landed normally) the landing."""
    if run.vicon is None or run.vicon.empty:
        report.gate("Vicon saw the flight", False, "no tracked Vicon frames in this run")
        return None
    cf, vicon = run.cf, run.vicon
    takeoff = run.steps(kind="takeoff")
    if not report.gate("it took off", bool(takeoff), "take-off recorded" if takeoff
                       else "no take-off in this run"):
        return None
    takeoff = takeoff[0]
    target = takeoff["info"]["z"]
    start = analysis.cut(vicon, takeoff["t0"] - 1.0, takeoff["t0"])
    ground = float(start.z.mean()) if len(start) else 0.03
    spot = (float(start.x.mean()), float(start.y.mean())) if len(start) else (0.0, 0.0)

    section("Take-off")
    climb = analysis.cut(vicon, takeoff["t0"], takeoff["t1"])
    rose = float(climb.z.max() - ground) if len(climb) else float("nan")
    if not report.gate("it left the floor", rose > 0.1,
                       f"highest point {100 * rose:.0f} cm above the floor" if np.isfinite(rose)
                       else "Vicon did not see the take-off"):
        # Nothing below means anything for a drone that stayed down.
        events = analysis.safety_events(run)
        report.note("What the safety monitor did: " + ("nothing" if not events else
                    "; ".join(f"{action}: {reason}" for _, action, reason in events)))
        return None
    settle = analysis.settle_time(climb.t, climb.z - target, 0.05)
    over = float(climb.z.max() - target)
    report.gate("climb settles", np.isfinite(settle),
                f"within 5 cm of {target} m after {settle:.1f} s" if np.isfinite(settle)
                else f"it was still not within 5 cm of {target} m when the climb's time was up")
    report.gate("no overshoot", over < OVERSHOOT_M, f"highest point {100 * over:+.0f} cm from "
                f"the target (limit {100 * OVERSHOOT_M:.0f})")
    if np.isfinite(settle):
        values["e04.takeoff_settle_s"] = (round(settle, 1), "s",
                                          "for your notes: wait after take-off")
    _takeoff_check_margin(run, report, takeoff, ground, target)
    _followed_its_orders(run, report)

    if need_landing:
        section("Landing")
        land = run.steps(kind="land")
        events = analysis.safety_events(run)
        report.gate("no safety action", not events,
                    "none" if not events else "; ".join(f"{a}: {r}" for _, a, r in events))
        if report.gate("it landed", bool(land), "landing recorded" if land else "no landing"):
            end = analysis.cut(vicon, land[0]["t1"], land[0]["t1"] + 1.0)
            if len(end) == 0:
                end = vicon.tail(50)
            # A landing goes straight down, so it is judged against where the
            # descent began (in the jog step that is wherever you flew it to).
            above = analysis.cut(vicon, land[0]["t0"] - 0.5, land[0]["t0"])
            above = (float(above.x.mean()), float(above.y.mean())) if len(above) else spot
            offset = float(np.hypot(end.x.mean() - above[0], end.y.mean() - above[1]))
            home = float(np.hypot(end.x.mean() - spot[0], end.y.mean() - spot[1]))
            report.gate("on the floor at the end", end.z.mean() < ground + 0.05,
                        f"{100 * (end.z.mean() - ground):.0f} cm above where it started")
            report.gate("lands where it came down from", offset < LANDING_OFFSET_M,
                        f"touched down {100 * offset:.0f} cm from the point below where the "
                        f"descent began (limit {100 * LANDING_OFFSET_M:.0f}); that is "
                        f"{100 * home:.0f} cm from the take-off point")
            _motors_stop(run, report, land[0]["t1"], 1.0, "after the landing")
            values["e04.landing_s"] = (round(land[0]["t1"] - land[0]["t0"], 1), "s",
                                       "for your notes: time a landing takes")
    _battery(run, report, values, takeoff["t0"])
    return {"target": target, "ground": ground, "spot": spot, "takeoff": takeoff}


def _takeoff_check_margin(run, report, takeoff, ground, target):
    """How close did this take-off come to the safety monitor's own test?

    During a take-off the monitor cuts the motors if Vicon does not see the
    drone rise (it would mean Vicon is looking at something else). That test
    must never trip on a good take-off, so this prints how much room it had.
    """
    limits = run.meta.get("limits", {})
    lag, check, seen = (limits.get(k) for k in ("climb_lag_s", "climb_check_m", "climb_seen"))
    climb_s = takeoff["info"].get("climb_s")
    if None in (lag, check, seen, climb_s):
        return
    told = Told(takeoff["t0"], climb_s, (0.0, 0.0, ground), (0.0, 0.0, target))
    rows = analysis.cut(run.vicon, takeoff["t0"], takeoff["t1"])
    expected = np.array([told.at(t - lag)[0][2] - ground for t in rows.t])
    watched = expected >= check
    if not watched.any():
        report.note(f"Take-off check: not active on a climb of only {target - ground:.2f} m "
                    f"(it starts once the drone should be {check} m up).")
        return
    rise = np.maximum.accumulate((rows.z - ground).to_numpy())
    share = float((rise[watched] / expected[watched]).min())
    report.gate("the take-off check has room", share > 2.0 * seen,
                f"Vicon saw at least {100 * share:.0f} % of the rise the drone was commanded "
                f"{lag} s earlier; the monitor cuts the motors under {100 * seen:.0f} %")


def _followed_its_orders(run, report):
    """The largest distance between where the drone was told to be and where
    Vicon saw it, while it was flying its plan (up to the landing, or to the
    safety monitor stepping in). The monitor lands the drone if this stays
    large (see the follow_* limits in safety.py), so it is worth knowing how
    large it gets on a good flight."""
    slow, limits = run.slow, run.meta.get("limits", {})
    names = ["ctrltarget.x", "ctrltarget.y", "ctrltarget.z"]
    if slow is None or not all(name in slow for name in names) or "follow_error_m" not in limits:
        return
    flying = run.cf.t[analysis.flag(run.cf, "flying")]
    if len(flying) < 100:
        return
    ends = [flying.iloc[-1] - 0.5] + [step["t0"] for step in run.steps(kind="land")] \
        + [t for t, _, _ in analysis.safety_events(run)]
    seen = analysis.cut(run.vicon, flying.iloc[0] + 0.5, min(ends))
    if len(seen) < 100:
        return
    told = np.column_stack([np.interp(seen.t, slow.t, slow[name]) for name in names])
    apart = np.linalg.norm(seen[["x", "y", "z"]].to_numpy() - told, axis=1)
    report.note(f"Furthest from where it was told to be: {100 * np.nanmax(apart):.0f} cm "
                f"(the monitor lands it beyond {100 * limits['follow_error_m']:.0f} cm, plus "
                f"{100 * limits['follow_lag_s']:.0f} cm for every m/s it was told to fly, "
                f"if that lasts {limits['follow_confirm_s']} s)")


def _battery(run, report, values, t_takeoff):
    cf = run.cf
    before = analysis.cut(cf, t_takeoff - 2.0, t_takeoff)["pm.vbat"].mean()
    flying = cf[analysis.flag(cf, "flying")]
    if len(flying) < 200:
        return
    seconds = flying.t.iloc[-1] - flying.t.iloc[0]
    report.note(f"Battery: {before:.2f} V at rest, {flying['pm.vbat'].iloc[:100].mean():.2f} V "
                f"at the start of the flight, {flying['pm.vbat'].iloc[-100:].mean():.2f} V at "
                f"the end, after {seconds:.0f} s in the air")
    if seconds > 15.0:
        slope = analysis.fit_line(flying.t - flying.t.iloc[0], flying["pm.vbat"])["slope"]
        values["e04.battery_v_per_min"] = (round(60.0 * slope, 3), "V/min",
                                           "how many flights one battery gives")
    values["e04.flight_s"] = (round(float(seconds), 0), "s", "length of this flight")


def _holds(run, report, labels=None):
    """Position hold during each hold() of the flight."""
    seen = []
    for hold in run.steps(kind="hold"):
        if labels is not None and hold["label"] not in labels:
            continue
        if hold["t1"] - hold["t0"] < 2.0:
            continue
        cut_short = any(hold["t0"] <= t <= hold["t1"] + 0.2
                        for t, _, _ in analysis.safety_events(run))
        stats = analysis.hover_stats(run, hold, skip_start=1.0, skip_end=0.2)
        if stats is None or cut_short:    # a hold that a landing interrupted is no hold
            report.note(f"{hold['label']:14s} not judged: " + (
                "the safety monitor ended it" if cut_short else "too short"))
            continue
        report.note(f"{hold['label']:14s} sideways wander {100 * stats['hold_rms_m']:.1f} cm RMS, "
                    f"height {100 * stats['height_error_m']:+.1f} cm, drone's own position "
                    f"{100 * stats['estimate_rms_m']:.1f} cm from Vicon, heading "
                    f"{stats['yaw_error_deg']:+.1f} deg from Vicon")
        report.gate(f"holds position ({hold['label']})",
                    stats["hold_rms_m"] < HOLD_RMS_M and abs(stats["height_error_m"]) < HEIGHT_ERROR_M,
                    f"limits {100 * HOLD_RMS_M:.0f} cm sideways, {100 * HEIGHT_ERROR_M:.0f} cm in height")
        seen.append(stats["hold_rms_m"])
    # "No number" (Vicon did not see a hold) must stay "no number", not become 0.
    return float(np.max(seen)) if seen and np.all(np.isfinite(seen)) else float("nan")


def check_hover(run, report, values):
    if _flight(run, report, values) is None:
        return
    section("Hover")
    worst = _holds(run, report)
    values["e04.hold_rms_m"] = (round(worst, 4), "m", "E5: first figure for position hold")
    tilt = np.hypot(run.vicon.lean_x - run.vicon.lean_x.median(),
                    run.vicon.lean_y - run.vicon.lean_y.median())
    report.note(f"Largest tilt in the whole flight: {tilt.max():.1f} deg")


def check_square(run, report, values):
    if _flight(run, report, values) is None:
        return
    section("Square")
    _holds(run, report)
    for move in run.steps(kind="move"):
        seen = analysis.cut(run.vicon, move["t0"], move["t1"])
        if len(seen):
            report.note(f"move to ({move['info']['x']:+.2f}, {move['info']['y']:+.2f}): top speed "
                        f"{np.hypot(seen.vx, seen.vy).max():.2f} m/s")


def check_jog(run, report, values):
    if _flight(run, report, values) is None:
        return
    section("Manual jog")
    steps = run.steps(kind="jog_step")
    refused = run.steps(kind="jog_refused")
    if not report.gate("jog steps were made", len(steps) >= 4,
                       f"{len(steps)} steps (make at least 4, in different directions), "
                       f"{len(refused)} refused at the edge of the box"):
        return
    settles, overs, previous = [], [], None
    for i, step in enumerate(steps):
        info = step["info"]
        target = np.array([info["x"], info["y"], info["z"]])
        # Watch it until the next step begins (3 s at most). The last step ends
        # when the land key is pressed, which may cut it short: then it is left out.
        t_end = steps[i + 1]["t0"] if i + 1 < len(steps) else step["t1"]
        seen = analysis.cut(run.vicon, step["t0"], min(t_end, step["t0"] + 3.0))
        if len(seen) < 20 or seen.t.iloc[-1] - seen.t.iloc[0] < 1.0:
            previous = np.array([info["x"], info["y"], info["z"]])
            continue
        position = seen[["x", "y", "z"]].to_numpy()
        error = np.linalg.norm(position - target, axis=1)
        start = position[0] if previous is None else previous
        direction = (target - start) / max(np.linalg.norm(target - start), 1e-6)
        over = float(((position - target) @ direction).max())
        settle = analysis.settle_time(seen.t, error, STEP_ARRIVE_M)
        settles.append(settle)
        overs.append(over)
        previous = target
        report.note(f"{step['label']:6s} -> ({info['x']:+.2f}, {info['y']:+.2f}, {info['z']:.2f})  "
                    f"within {100 * STEP_ARRIVE_M:.0f} cm after {settle:.1f} s, went "
                    f"{100 * max(over, 0):.1f} cm past, ended {100 * error[-1]:.1f} cm away")
    arrived = np.isfinite(settles)
    report.gate("steps arrive", arrived.mean() >= 0.8,
                f"{int(arrived.sum())} of {len(settles)} within {100 * STEP_ARRIVE_M:.0f} cm")
    typical = float(np.nanmedian(settles)) if arrived.any() else float("nan")
    report.gate("steps settle quickly", typical < STEP_SETTLE_S,
                f"typically {typical:.1f} s (limit {STEP_SETTLE_S})")
    values["e04.step_settle_s"] = (round(typical, 2), "s",
                                   "E6 design: pause after a move (shown by E6 --plan)")
    values["e04.step_overshoot_m"] = (round(float(np.nanmedian(overs)), 3), "m",
                                      "E6 design: margin for moves that end near the box edge")


# --- drills ---------------------------------------------------------------------------------

def _drill_landing(run, report, values, trigger_t, wanted, flight, timed=True):
    """After a drill's trigger: did the safety monitor land the drone and cut the motors?

    `timed` is False when the trigger is the safety action itself (the key
    drill: the key press is recorded as the action), so there is no delay
    between the two to measure. Returns the time the motors stopped (None if
    the drill did not get that far).
    """
    events = analysis.safety_events(run)
    lands = [e for e in events if e[1] == "LAND"]
    if not report.gate("the safety monitor acted", bool(lands) and wanted in lands[0][2],
                       f"LAND: {lands[0][2]}" if lands else "no landing was triggered"):
        return None
    if timed:
        delay = lands[0][0] - trigger_t
        report.gate("it acted quickly", delay < REACTION_S,
                    f"{delay:.2f} s after the trigger (limit {REACTION_S})")
        values["e04.failsafe_reaction_s"] = (round(delay, 2), "s",
                                             "how fast the safety monitor acts")
    seen = run.vicon
    before = analysis.cut(seen, trigger_t - 0.5, trigger_t)
    # What the drone itself did: when was it 5 cm lower than it had been hovering?
    if len(before):
        after = analysis.cut(seen, trigger_t, trigger_t + 6.0)
        lower = after[after.z < before.z.mean() - 0.05]
        began = float(lower.t.iloc[0] - trigger_t) if len(lower) else float("nan")
        report.gate("it started down promptly", began < DESCENT_START_S,
                    f"5 cm lower {began:.2f} s after the trigger (limit {DESCENT_START_S})"
                    if len(lower) else "Vicon never saw it 5 cm lower")
    # How long a landing may take: the descent, the wait after it, and 1 s.
    limits = Limits()
    hover_m = float(before.z.mean() - flight["ground"]) if len(before) else limits.max_height_m
    allowed = (max(1.0, hover_m / limits.emergency_land_speed_ms)
               + limits.landing_extra_s + 1.0)
    off = _motors_stop(run, report, lands[0][0], round(allowed, 1), "after the landing began")
    # An emergency landing ends with the motors being cut after a fixed time.
    # What matters is how high the drone still was at that moment.
    at_cut = analysis.cut(seen, lands[0][0] + off - 0.1, lands[0][0] + off) if np.isfinite(off) \
        else seen.tail(20)
    if len(before) and len(at_cut):
        height = float(at_cut.z.mean() - flight["ground"])
        drift = float(np.hypot(at_cut.x.mean() - before.x.mean(), at_cut.y.mean() - before.y.mean()))
        report.gate("it came down", height < 0.3,
                    f"{100 * height:.0f} cm above the floor when the motors were cut (limit 30), "
                    f"{100 * drift:.0f} cm sideways from where the drill began")
        values["e04.failsafe_drift_m"] = (round(drift, 3), "m",
                                          "how far an emergency landing wanders sideways")
    return lands[0][0] + off if np.isfinite(off) else None


def check_drill_key(run, report, values):
    flight = _flight(run, report, values, need_landing=False)
    if flight is None:
        return
    section("Drill: any key lands")
    waits = run.steps(label="press_any_key")
    if not report.gate("the drill ran", bool(waits), "waited for a key" if waits
                       else "the flight ended before the drill"):
        return
    events = analysis.safety_events(run)
    keys = [e for e in events if "key was pressed" in e[2]]
    trigger = keys[0][0] if keys else waits[0]["t0"]
    _drill_landing(run, report, values, trigger, "a key was pressed", flight, timed=not keys)


def check_drill_vicon(run, report, values):
    flight = _flight(run, report, values, need_landing=False)
    if flight is None:
        return
    section("Drill: Vicon positions withheld")
    withheld = run.steps(kind="positions_withheld")
    if not report.gate("the drill ran", bool(withheld), "positions were withheld" if withheld
                       else "the flight ended before the drill"):
        return
    cut_t = _drill_landing(run, report, values, withheld[0]["t0"], "no Vicon position", flight)
    if cut_t is not None:
        _own_position_without_vicon(run, report, values, withheld[0]["t0"], cut_t)


def _own_position_without_vicon(run, report, values, t_from, t_cut):
    """How far the drone's own idea of where it is ran away from the truth
    while no Vicon position reached it. (Vicon went on recording; only the
    forwarding to the drone was stopped.)"""
    names = [f"stateEstimateZ.{axis}" for axis in "xyz"]
    own = analysis.cut(run.cf, t_cut - 0.2, t_cut - 0.05)
    seen = analysis.cut(run.vicon, t_cut - 0.2, t_cut - 0.05)
    if not len(own) or not len(seen) or not all(name in own for name in names):
        report.note("The drone's own position at the motor cut is not in the recording.")
        return
    dx, dy, dz = (float(own[name].mean()) / 1000.0 - float(seen[axis].mean())   # mm -> m
                  for name, axis in zip(names, "xyz"))
    sideways, blind_s = float(np.hypot(dx, dy)), t_cut - t_from
    report.note(f"After {blind_s:.1f} s without Vicon the drone's own position was "
                f"{100 * sideways:.0f} cm off sideways, and its own height read "
                f"{100 * abs(dz):.0f} cm too {'low' if dz < 0 else 'high'} (reading low is "
                "the dangerous way: it thinks it has landed while still in the air).")
    report.note("A landing from higher up is without Vicon for longer: from 1.5 m about "
                f"{1.5 / Limits().emergency_land_speed_ms + Limits().landing_extra_s:.1f} s. "
                "Expect the error to grow at least in proportion.")
    values["e04.blind_s"] = (round(blind_s, 1), "s", "how long this landing was without Vicon")
    values["e04.blind_error_m"] = ([round(sideways, 3), round(dz, 3)], "m",
                                   "the drone's own position against Vicon after that "
                                   "long (sideways; height, minus = reads low)")


def check_drill_deadman(run, report, values):
    if _flight(run, report, values, need_landing=False) is None:
        return
    section("Drill: dead-man messages stopped in the air")
    _deadman(run, report, values)


CHECKS = {"ground_kill": check_ground_kill, "ground_deadman": check_ground_deadman,
          "hop": check_hover, "hover": check_hover, "drill_key": check_drill_key,
          "jog": check_jog, "square": check_square, "drill_vicon": check_drill_vicon,
          "drill_vicon_high": check_drill_vicon, "drill_deadman": check_drill_deadman}


def _ladder():
    """The ladder's order, read from run.py next to this file."""
    spec = importlib.util.spec_from_file_location("e04_run", Path(__file__).with_name("run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LADDER


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run))
    values, report = analyse(run)
    # (drills end early on purpose; the flights have their own "it landed" checks)
    ok = analysis.finish(run, EXPERIMENT, values, report, args, must_complete=False)
    passed = values["e04.passed_steps"][0]
    todo = [name for name in _ladder() if name not in passed]
    print("\nLadder: " + (f"next step is '{todo[0]}'" if todo else "every step has passed")
          + ("" if ok else "  (this run did not pass; repeat it first)"))


if __name__ == "__main__":
    main()
