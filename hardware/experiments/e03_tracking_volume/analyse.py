"""E3 analysis: turn the walk into a recommended flight box.

WHAT IT IS FOR
    Finds the largest rectangle in which Vicon tracked the drone at all three
    heights, pulls it in by a margin, and prints it as the flight box, with
    the longest straight lane (for the speed experiments) and the longest
    tracking gap seen inside it.

HOW IT RUNS
    python experiments/e03_tracking_volume/analyse.py [run folder] [--save]
    Then YOU type the printed box into windmap_hw/arena.py. It is a safety
    limit, so it is never copied there automatically: look at it, compare it
    with the room, and make it smaller if in any doubt.

WHAT IT RECORDS
    Nothing new. With --save, the box and lane length go into
    hardware/calibration/<drone>.json for the later planning scripts. A box
    that no flight would fit in is neither printed for typing in nor saved.

WHAT TO EXPECT
    All three walks recorded and tracked. A box a few metres across, covering
    the middle of where you walked, and reaching 1.8 m: high enough for the
    usual hover at 1.0 m (which needs 1.3 m) and for E5's height sweep at
    1.5 m (which needs 1.8 m). Tracking inside it above 99.9 %, with
    no gap longer than 0.1 s. (Starting limits, chosen before any real run.)
    Single lost frames do not shrink the box: a square of floor only counts
    as bad if Vicon lost the drone there for longer than 0.1 s at a stretch.

WARNING SIGNS
    A walk "not tracked": Vicon did not see the drone at that height. If it
    is the highest walk, the tracked volume has a low ceiling; the box then
    stops at the walk below, which is too low to fly in.
    A walk "not recorded": the run was stopped early. The box stops at the
    highest walk that was recorded, which with the usual three heights is
    too low to fly in, so none is given.
    "No flight box is recommended": read the CHECK lines above it for the
    reason (too low, too small, or no well-tracked patch at all).
    The box is much smaller than where you walked: tracking drops out in
    patches. Look at the map this prints for the holes, and at the size each
    walk would give on its own for the height that causes it.
    A long gap inside the box: the safety monitor lands the drone after 0.3 s
    without a position, so gaps near that length would end flights.
    Tracking inside the box under 99.9 % but no long gap: single frames are
    being lost here and there. That alone does not end a flight (the limit
    is 0.3 s in one go), and 99.9 % is only a starting value.
    Take-off spot "not found": Vicon did not see the drone on the floor
    where you put it. No take-off spot is given then.
"""
# numpy: arithmetic on whole columns of data at once.
import numpy as np

# The shared analysis tools: loading a run, PASS/CHECK lines.
from windmap_hw import analysis
from windmap_hw.analysis import section
# The flight limits, for the margin that flight plans keep from the box.
from windmap_hw.safety import Limits

EXPERIMENT = "e03_tracking_volume"
# The walks run.py records (HEIGHTS there). A run stopped early lacks the later ones.
WALKS = ["walk_low", "walk_middle", "walk_high"]

# --- The pass numbers. All are starting values, chosen before any real run. ---
CELL_M = 0.25             # the floor is divided into squares this size
GAP_BAD_S = 0.1           # a square is "bad" if Vicon lost the drone there for longer than
                          # this in one go. (The safety monitor lands the drone after 0.3 s
                          # without Vicon; single lost frames, 0.005 s each, are harmless.)
MIN_FRAMES = 20           # a square is "good" only once it holds this many tracked frames (0.1 s)
EDGE_M = 0.25             # the box is pulled in by this from the good region
TOP_MARGIN_M = 0.05       # the box stops this far below the highest walk
PLAN_MARGIN_M = Limits().plan_margin_m      # 0.3: flights are planned this far inside the box
MIN_SIDE_M = 1.5          # a box is "big enough" if both sides are at least this
HOVER_M = 1.0             # the usual hover height (flight.takeoff's own default; E4, E5)
SWEEP_M = 1.5             # the highest hover of E5's height sweep (copied from E5's run.py)
INSIDE_SHARE = 0.999      # share of the frames inside the box that must be tracked
SPOT_TRACKED = 0.95       # share of the take-off-spot stretch in which Vicon must see the drone
SPOT_ROOM_M = 0.5         # the take-off spot must be this far from every side of the box


def analyse(run):
    """Returns (values for later experiments, the report of checks)."""
    report = analysis.Report()
    frames = run.vicon_raw
    if frames is None:
        raise SystemExit("This run has no Vicon data.")
    frames = frames.copy()
    # Where was the drone when it was NOT tracked? Vicon cannot say. Each such
    # frame is counted at the place the drone was last or next seen, whichever
    # is nearer in time. So the squares where tracking stops and starts are
    # the ones a loss is pinned on.
    tracked = (frames.valid == 1).to_numpy()
    seen_rows = np.flatnonzero(tracked)
    if len(seen_rows) < 100:
        raise SystemExit("Vicon hardly tracked the drone at all in this run.")
    t, t_seen = frames.t.to_numpy(), frames.t.to_numpy()[seen_rows]
    after = np.clip(np.searchsorted(t_seen, t), 0, len(seen_rows) - 1)
    before = np.clip(after - 1, 0, len(seen_rows) - 1)
    nearest = seen_rows[np.where(np.abs(t - t_seen[before]) <= np.abs(t_seen[after] - t),
                                 before, after)]
    for axis in "xyz":
        frames[axis] = frames[axis].to_numpy()[nearest]
    period = float(np.median(np.diff(t)))          # time between two Vicon frames

    # --- 0. is every walk there? ----------------------------------------------------
    section("The recording")
    walks = run.steps(kind="walk")
    if not walks:
        raise SystemExit("This run has no walk stretches in events.csv (stopped before the "
                         "first walk?). There is nothing to build a box from.")
    missing = [label for label in WALKS if label not in [w["label"] for w in walks]]
    for label in missing:
        report.gate(f"'{label}' recorded", False,
                    "this walk is not in the recording (stopped early?), so tracking at "
                    "that height was never measured")
    if not missing:
        report.gate("every walk recorded", True, ", ".join(WALKS))
    # Where the drone sat on the floor at the start: None if Vicon did not see it.
    placed = _takeoff_spot(report, run, frames, tracked)

    # --- 1. a map of good and bad squares, per height ----------------------------
    section("Tracking by height")
    x0, y0 = np.floor(frames.x.min() / CELL_M), np.floor(frames.y.min() / CELL_M)
    nx = int(np.floor(frames.x.max() / CELL_M) - x0) + 1
    ny = int(np.floor(frames.y.max() / CELL_M) - y0) + 1
    ix_all = (np.floor(frames.x / CELL_M) - x0).astype(int).to_numpy()
    iy_all = (np.floor(frames.y / CELL_M) - y0).astype(int).to_numpy()
    levels = []
    for step in walks:
        rows = np.flatnonzero(frames.t.between(step["t0"], step["t1"]).to_numpy())
        ix, iy, valid = ix_all[rows], iy_all[rows], tracked[rows]
        seen = np.zeros((nx, ny))
        np.add.at(seen, (ix[valid], iy[valid]), 1)
        # A square is bad if a loss longer than GAP_BAD_S began or ended in it.
        # How many single frames went missing does not matter: a square is
        # crossed in about half a second, so one lost frame is already 1 % of
        # it, and judging by percentage would throw out good floor.
        bad = np.zeros((nx, ny), dtype=bool)
        for first, last, seconds in _losses(t[rows], valid, period):
            if seconds > GAP_BAD_S:
                bad[ix[first:last + 1], iy[first:last + 1]] = True
        good = ~bad & (seen >= MIN_FRAMES)
        # You cannot walk through every square. A square you missed counts as
        # usable if it touches a good one and is not bad itself.
        usable = good | (~bad & _grown(good))
        # The height of this walk: where Vicon saw the drone, or, if it never
        # did, the height run.py asked for (only used to put the walks in order).
        meant = step["info"].get("height_m")
        height = float(np.median(frames.z.to_numpy()[rows][valid])) if valid.any() else None
        level = {"label": step["label"], "usable": usable, "t0": step["t0"], "t1": step["t1"],
                 "height": height,
                 "order": height if height is not None else
                 float(meant) if meant is not None else float("inf"),
                 "meant": f"about {meant:g} m" if meant is not None else "an unrecorded height",
                 "alone": _box_size(_largest_rectangle(usable))}
        levels.append(level)
        if not valid.any():
            report.gate(f"{step['label']} tracked", False,
                        f"Vicon did not see the drone at all on this walk (meant to be at "
                        f"{level['meant']}): that height is outside what Vicon covers")
            continue
        text = (f"at {level['height']:.2f} m: tracked {100 * valid.mean():5.1f} % of the time; "
                f"squares: {int(good.sum())} good, {int(bad.sum())} bad, "
                f"{int((usable & ~good).sum())} filled in")
        if level["alone"] is None:
            report.gate(f"{step['label']} tracked", False,
                        text + "; no well-tracked patch at this height is wide enough to leave "
                        f"a box once {EDGE_M:g} m is taken off each side")
        else:
            report.note(f"{step['label']:12s} {text}; alone it would give a box of "
                        f"{level['alone'][0]:.2f} by {level['alone'][1]:.2f} m")

    # --- 2. the largest rectangle that is good at every height ---------------------
    # A flight starts on the floor, so the box is built from the lowest walk
    # upwards and stops below the first height at which there is no tracking.
    section("Recommended flight box")
    levels.sort(key=lambda lv: lv["order"])
    stack = []                                 # the walks the box is built from
    for level in levels:
        if level["alone"] is None:
            break
        stack.append(level)
    blocked = levels[len(stack)] if len(stack) < len(levels) else None
    usable = np.ones((nx, ny), dtype=bool)
    for level in stack:
        usable &= level["usable"]
    rectangle = _largest_rectangle(usable) if stack else None
    if rectangle is None:
        if not stack:
            why = (f"nothing usable on the lowest walk ({blocked['label']}: see its line "
                   "above), and every flight starts from the floor")
        else:
            why = ("no patch of floor was tracked well at every height walked ("
                   + ", ".join(lv["label"] for lv in stack) + "): the well-tracked patches "
                   f"either do not overlap, or leave nothing once {EDGE_M:g} m is taken off "
                   "each side")
        if stack:
            _print_map(usable, None, x0, y0)
        report.gate("a usable box was found", False, why)
        print("\n  No flight box is recommended from this run. Nothing is to be typed into "
              "arena.py.")
        return {}, report

    i0, i1, j0, j1 = rectangle
    x_lo, x_hi = float((x0 + i0) * CELL_M + EDGE_M), float((x0 + i1 + 1) * CELL_M - EDGE_M)
    y_lo, y_hi = float((y0 + j0) * CELL_M + EDGE_M), float((y0 + j1 + 1) * CELL_M - EDGE_M)
    top = stack[-1]["height"]
    z_hi = round(top - TOP_MARGIN_M, 2)
    _print_map(usable, rectangle, x0, y0)
    size = (x_hi - x_lo, y_hi - y_lo)
    # Every planned point must be PLAN_MARGIN_M inside each side, so a box
    # that is not wider than twice that has no room for even one point.
    fits = min(size) > 2 * PLAN_MARGIN_M
    report.gate("box is big enough", min(size) >= MIN_SIDE_M,
                f"{size[0]:.2f} m along x by {size[1]:.2f} m along y, up to {z_hi:.2f} m "
                f"(want {MIN_SIDE_M:g} m or more each way)"
                + ("" if fits else f". No flight can be planned in it at all: every planned "
                   f"point must be {PLAN_MARGIN_M:g} m inside each side"))

    # Is it high enough to fly in? A planned point must stay PLAN_MARGIN_M
    # under the top of the box, so a hover at 1.0 m needs a box reaching 1.3 m.
    if blocked is not None:
        cause = (f"{blocked['label']} ({blocked['meant']}) was not tracked, so the tracked "
                 f"volume has a low ceiling: it ends between {top:.2f} m and that walk")
    elif missing:
        cause = f"{', '.join(missing)} not recorded"
    else:
        cause = (f"the highest walk was at {top:.2f} m; walk higher if the room and Vicon "
                 "allow it")
    high_enough = {}
    for name, height in (("hover", HOVER_M), ("E5 height sweep", SWEEP_M)):
        need = height + PLAN_MARGIN_M
        high_enough[name] = z_hi >= need - 1e-9
        report.gate(f"box is high enough for the {height:g} m {name}", high_enough[name],
                    f"it reaches {z_hi:.2f} m; a hover at {height:g} m needs {need:g} m "
                    f"({height:g} m plus the {PLAN_MARGIN_M:g} m planning margin)"
                    + ("" if high_enough[name] else f". Cause: {cause}"))

    # Tracking inside the box, from the first to the last of the walks it is
    # built from (the pauses between them included).
    window = frames.t.between(min(lv["t0"] for lv in stack),
                              max(lv["t1"] for lv in stack)).to_numpy()
    inside = (frames.x.between(x_lo, x_hi) & frames.y.between(y_lo, y_hi)).to_numpy()
    share = float(tracked[inside & window].mean()) if (inside & window).any() else 0.0
    rows = np.flatnonzero(window)
    gap = max((seconds for first, last, seconds in _losses(t[rows], tracked[rows], period)
               if inside[rows][first:last + 1].any()), default=0.0)
    report.gate("tracking inside the box", share >= INSIDE_SHARE,
                f"{100 * share:.2f} % of frames (want {100 * INSIDE_SHARE:g})")
    report.gate("no long gaps inside the box", gap < GAP_BAD_S,
                f"longest {1000 * gap:.0f} ms (limit {1000 * GAP_BAD_S:.0f}; the drone is "
                "landed after 300 ms without Vicon)")

    # A box that no flight fits in is not offered, and nothing from it is saved:
    # typed into arena.py it would only make every flight plan fail.
    if not (fits and high_enough["hover"]):
        print("\n  No flight box is recommended from this run: what was found is too "
              + " and too ".join(word for word, bad in (("small", not fits),
                                                        ("low", not high_enough["hover"])) if bad)
              + " to fly in (see the CHECK lines above). Nothing is to be typed into arena.py.")
        return {}, report

    # --- 3. take-off spot and lanes ---------------------------------------------------
    # The spot to type in is where you placed the drone, if that is well inside
    # the box. If it is not, the centre of the box is offered instead, and said
    # to be untried. If Vicon never saw the drone on the floor at all, no spot
    # is offered: the walks were all above the floor, so nothing in this run
    # says where on the floor Vicon can see.
    spot, spot_is = None, ""
    if placed is not None:
        room = min(placed[0] - x_lo, x_hi - placed[0], placed[1] - y_lo, y_hi - placed[1])
        report.gate("take-off spot is well inside", room >= SPOT_ROOM_M,
                    f"you placed it at ({placed[0]:.2f}, {placed[1]:.2f}), "
                    + (f"{room:.2f} m from the nearest side of the box" if room >= 0 else
                       f"{-room:.2f} m OUTSIDE the box") + f" (want {SPOT_ROOM_M:g} m inside)")
        if room >= SPOT_ROOM_M:
            spot, spot_is = placed, "where you placed the drone"
        else:
            spot = (round((x_lo + x_hi) / 2, 2) + 0.0, round((y_lo + y_hi) / 2, 2) + 0.0)
            spot_is = "the centre of the box: not checked with the drone on the floor there"
    lane_axis = "x" if size[0] >= size[1] else "y"
    lane = max(size) - 2 * PLAN_MARGIN_M
    report.note(f"Longest straight lane: {lane:.2f} m along {lane_axis} "
                f"(the box less {PLAN_MARGIN_M:g} m at each end)")
    if run.slow is not None and "radio.rssi" in run.slow:
        rssi = run.slow["radio.rssi"]
        report.note(f"Radio signal strength while walking: {rssi.min():.0f} to {rssi.max():.0f} "
                    "(-dBm: smaller is stronger)")

    box = {"x": (round(x_lo, 2) + 0.0, round(x_hi, 2) + 0.0),      # (+ 0.0 turns -0.0 into 0.0)
           "y": (round(y_lo, 2) + 0.0, round(y_hi, 2) + 0.0), "z": (0.0, z_hi)}
    print("\n  Type this into windmap_hw/arena.py (in ARENA), after comparing it with the room"
          + (":" if not report.failed else
             ",\n  and only after looking at the CHECK lines above:") + "\n"
          f"      box=Box(x={box['x']}, y={box['y']}, z={box['z']}),\n"
          + (f"      takeoff_spot={spot},          # {spot_is}" if spot is not None else
             "      (no take-off spot can be given: Vicon did not see the drone on the floor "
             "where you\n      put it, and no other place on the floor was tried. Find a "
             "place where it does\n      and run E3 again from there.)"))
    values = {
        "e03.longest_gap_s": (round(gap, 3), "s", "check on the 0.3 s Vicon-lost limit"),
        "e03.box_x": (list(box["x"]), "m", "arena.py flight box (type it in by hand)"),
        "e03.box_y": (list(box["y"]), "m", "arena.py flight box"),
        "e03.box_z": (list(box["z"]), "m", "arena.py flight box; E5 height sweep needs 1.8"),
        # (the box is wider than two planning margins here, so the lane is longer than nothing)
        "e03.lane_m": (round(lane, 2), "m", "E6: longest straight pass"),
        "e03.lane_axis": (lane_axis, "", "E6: direction of the passes"),
    }
    if spot is not None:
        values["e03.takeoff_spot"] = (list(spot), "m", "arena.py take-off spot")
    return values, report


def _takeoff_spot(report, run, frames, tracked):
    """Where the drone sat during the 'takeoff_spot' stretch, as (x, y) to the
    centimetre. None, with a CHECK line saying why, if Vicon did not see it."""
    step = run.steps(label="takeoff_spot")
    if not step:
        report.gate("take-off spot seen by Vicon", False,
                    "not found: this run has no 'takeoff_spot' stretch")
        return None
    t0, t1 = step[0]["t0"], step[0]["t1"]
    on_spot = frames.t.between(t0, t1).to_numpy()
    share = float(tracked[on_spot].mean()) if on_spot.any() else 0.0
    rest = analysis.cut(run.vicon, t0, t1)
    if share < SPOT_TRACKED or len(rest) == 0:
        report.gate("take-off spot seen by Vicon", False,
                    ("not found" if len(rest) == 0 else "not seen reliably")
                    + f": Vicon saw the drone for {100 * share:.0f} % of the time it "
                    f"sat on the take-off spot (want {100 * SPOT_TRACKED:g}). A drone cannot "
                    "take off from where Vicon does not see it on the floor")
        return None
    # (+ 0.0 turns a "-0.0" into "0.0")
    placed = (round(float(rest.x.mean()), 2) + 0.0, round(float(rest.y.mean()), 2) + 0.0)
    report.gate("take-off spot seen by Vicon", True,
                f"at ({placed[0]:.2f}, {placed[1]:.2f}), {100 * share:.0f} % of the time")
    return placed


def _losses(t, tracked, period):
    """Every stretch of a table of frames in which Vicon did not track the
    drone, as a list of (first row, last row, seconds).

    `first row` and `last row` are the tracked frames either side of the loss
    (or the ends of the table, if the loss runs off it), so the rows between
    them are the lost ones. `seconds` is how long the drone went unseen: one
    lost frame counts as one frame period. Frames missing from the file
    altogether count the same as frames marked "not tracked".
    """
    if len(t) == 0:
        return []
    seen = np.flatnonzero(tracked)
    if len(seen) == 0:
        return [(0, len(t) - 1, float(t[-1] - t[0] + period))]
    out = []
    if seen[0] > 0:                                    # lost from the start
        out.append((0, int(seen[0]), float(t[seen[0]] - t[0])))
    unseen = np.diff(t[seen]) - period                 # 0 between two neighbouring frames
    for k in np.flatnonzero(unseen > 0.5 * period):
        out.append((int(seen[k]), int(seen[k + 1]), float(unseen[k])))
    if seen[-1] < len(t) - 1:                          # lost until the end
        out.append((int(seen[-1]), len(t) - 1, float(t[-1] - t[seen[-1]])))
    return out


def _grown(mask):
    """The mask spread by one square in every direction (diagonals included)."""
    padded = np.pad(mask, 1)
    out = np.zeros_like(mask)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            out |= padded[dx:dx + mask.shape[0], dy:dy + mask.shape[1]]
    return out


def _box_size(rectangle):
    """(length along x, length along y) in metres of the box a rectangle of
    squares gives once EDGE_M is taken off every side. None for no rectangle."""
    if rectangle is None:
        return None
    i0, i1, j0, j1 = rectangle
    return (i1 - i0 + 1) * CELL_M - 2 * EDGE_M, (j1 - j0 + 1) * CELL_M - 2 * EDGE_M


def _largest_rectangle(good):
    """(i0, i1, j0, j1) of the all-True rectangle of squares that gives the
    biggest box once EDGE_M is taken off every side. None if no rectangle
    leaves a box with sides longer than nothing (so a box with a zero or
    negative side can never come out of this)."""
    nx, ny = good.shape
    sums = np.zeros((nx + 1, ny + 1), dtype=int)
    sums[1:, 1:] = np.cumsum(np.cumsum(good, axis=0), axis=1)
    best, best_area = None, 0.0
    for i0 in range(nx):
        for i1 in range(i0, nx):
            for j0 in range(ny):
                for j1 in range(j0, ny):
                    side_x, side_y = _box_size((i0, i1, j0, j1))
                    if side_x <= 1e-9 or side_y <= 1e-9 or side_x * side_y <= best_area:
                        continue
                    squares = (i1 - i0 + 1) * (j1 - j0 + 1)
                    if (sums[i1 + 1, j1 + 1] - sums[i0, j1 + 1]
                            - sums[i1 + 1, j0] + sums[i0, j0]) == squares:
                        best, best_area = (i0, i1, j0, j1), side_x * side_y
    return best


def _print_map(good, rectangle, x0, y0):
    """The floor seen from above: # in the box, + usable, . not. With no
    rectangle (None) only + and . are drawn."""
    i0, i1, j0, j1 = rectangle if rectangle is not None else (-1, -2, -1, -2)
    nx, ny = good.shape
    print("  Map from above (x to the right, y up; each character is "
          f"{CELL_M} m):   # the rectangle   + tracked   . not")
    for j in reversed(range(ny)):
        row = "".join("#" if (i0 <= i <= i1 and j0 <= j <= j1) else "+" if good[i, j] else "."
                      for i in range(nx))
        print(f"  y {(y0 + j) * CELL_M:+5.2f}  {row}")
    print(f"           x from {x0 * CELL_M + 0.0:+.2f} to {(x0 + nx) * CELL_M + 0.0:+.2f}")


def main():
    args = analysis.analysis_parser(__doc__).parse_args()
    run = analysis.load(analysis.find_run(args.run, EXPERIMENT, args.dry_run))
    values, report = analyse(run)
    analysis.finish(run, EXPERIMENT, values, report, args)


if __name__ == "__main__":
    main()
