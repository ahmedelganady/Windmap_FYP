"""E3 Tracking volume: where does Vicon see the drone reliably? On a stick, motors off.

WHAT IT IS FOR
    The drone may only fly where Vicon tracks it without gaps, and well away
    from walls, nets and people. This experiment measures that region and
    turns it into the "flight box": the fence every flight script is checked
    against and that the safety monitor enforces.

HOW IT RUNS
    The drone, hat on and switched on, is fixed to the end of a stick.
    1. It first sits on the floor where you intend to take off (10 s).
    2. Then, at three heights (knee, chest, and as high as you will ever want
       to fly plus a margin), you walk it slowly over the whole area you would
       be happy for the drone to fly in, edges included, hat facing up.
       90 s per height, back and forth in lanes less than half a metre apart
       (the analysis fills in unvisited gaps of up to half a metre between
       squares where tracking was good).
    About 6 minutes. Motors are never armed and nothing is sent to the drone.

    IMPORTANT: the box can never be bigger than where you walked. Walk only
    where a drone may safely be: stay at least a metre inside walls and nets.

WHAT IT RECORDS
    vicon.csv     every Vicon frame, including the ones where the drone was
                  NOT tracked (that is the point)
    cf_slow.csv   radio signal strength as you move around
    events.csv    which stretch is which height

WHAT TO EXPECT
    Solid tracking in the middle of the arena, with gaps appearing towards
    the edges, near the floor at the sides, and high up.

WARNING SIGNS
    Gaps in the middle of the room: a camera is blocked or the hat's markers
    are hidden at some angles. Fix that before flying.
    A recommended box smaller than about 1.5 m across: not enough room for
    the later speed experiments; check camera coverage.
"""
import math

# The shared start-up for every experiment: command line, connection, recording.
from windmap_hw import session

EXPERIMENT = "e03_tracking_volume"
WALK_S = 90.0
HEIGHTS = [("low", 0.3, "knee height (about 0.3 m)"),
           ("middle", 1.0, "chest height (about 1 m)"),
           ("high", 1.9, "as high as you will ever fly, plus 0.3 m (about 1.9 m)")]


def procedure(s, walk_s=WALK_S):
    """The steps of the experiment. `s` is the session (see windmap_hw/session.py)."""
    # --- 1. where the drone will take off from ---------------------------------
    s.record(10.0, "takeoff_spot", kind="rest")

    # --- 2. the walk, once per height --------------------------------------------
    for name, height, words in HEIGHTS:
        s.operator(f"Hold the drone on the stick at {words}. After Enter you have "
                   f"{walk_s:.0f} s: walk it slowly over the whole area, edges included.",
                   sim=lambda world, height=height: world.carry(_lawnmower(height, walk_s)))
        s.record(walk_s, f"walk_{name}", kind="walk", height_m=height)
    s.operator("Done. Put the drone down.", sim=lambda world: world.carry(
        lambda t: ((0.0, 0.0, 0.03), (0.0, 0.0, 0.0)), duration=3.0))


# --- the simulated walk (only used by --dry-run and the tests) ---------------------
def dry_run_world():
    """A simulated arena whose Vicon only sees part of the room, so that the
    analysis has an edge to find."""
    from windmap_hw import sim
    return sim.World(sim.SimParams(vicon_volume=((-1.65, 1.65), (-1.15, 1.15), (0.0, 2.05))))


def _lawnmower(height, seconds, half_x=2.0, half_y=1.5, lanes=8):
    """Back and forth in lanes across x, stepping along y, at one height."""
    corners = []
    for i in range(lanes):
        y = -half_y + 2 * half_y * i / (lanes - 1)
        ends = (-half_x, half_x) if i % 2 == 0 else (half_x, -half_x)
        corners += [(ends[0], y), (ends[1], y)]
    lengths = [math.dist(a, b) for a, b in zip(corners, corners[1:])]
    total = sum(lengths)

    def script(t):
        along = total * min(max((t - 2.0) / (seconds - 4.0), 0.0), 1.0)
        for (a, b, length) in zip(corners, corners[1:], lengths):
            if along <= length or (b is corners[-1]):
                f = min(along / length, 1.0) if length else 0.0
                return ((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), height),
                        (0.0, 0.0, 0.0))
            along -= length
    return script


def main():
    parser = session.parser(__doc__)
    parser.add_argument("--walk-s", type=float, default=WALK_S, help="seconds per height")
    args = parser.parse_args()
    world = dry_run_world() if args.dry_run else None
    # Vicon is read, but nothing is sent to the drone (bridge=False).
    with session.open_session(args, EXPERIMENT, bridge=False, world=world) as s:
        procedure(s, args.walk_s)


if __name__ == "__main__":
    main()
