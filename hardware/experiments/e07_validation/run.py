"""E7 Validation flight (DRAFT): does the E6 calibration predict airspeed on a new path?

    *** DRAFT. The design numbers below are placeholders. This script flies ***
    *** in simulation only and refuses to arm a real drone until E6 has     ***
    *** been finalised and flown.                                           ***

WHAT IT IS FOR
    A calibration always fits the flight it was made from. The honest test is
    a different flight. This one flies a rectangle at speeds that were not in
    E6's list, with the drone facing a direction that was not used in E6, so
    the air meets it at new angles. The analysis then estimates airspeed from
    the drone's signals using E6's numbers and compares it with what Vicon
    measured.

HOW IT RUNS
    python experiments/e07_validation/run.py --plan
    python experiments/e07_validation/run.py --heading 30 --dry-run
    Take off, go to a corner, hover (zero-speed reference), then fly round a
    rectangle once at each speed, pausing at every corner, hover again, land.
    The heading stays fixed, so on each side the air comes from a different
    side of the drone. Repeat with another --heading for more angles.

WHAT IT RECORDS
    The same files as E6: cf.csv, cf_slow.csv, vicon.csv, events.csv, run.json.

WHAT TO EXPECT (to be confirmed)
    Airspeed recovered with an error well under the speeds flown. How far
    under, for each kind of signal, is the result of this stage.

WARNING SIGNS
    Speeds outside the range E6 was fitted over: the calibration is being
    used where it was never tested. --plan and the analysis both say so.
    A steady error in one direction: the offsets have changed since E6 (hat
    refitted, different battery, sensors not warmed up). Fly an E5 hover.

STILL TO DECIDE
    rectangle size, speeds and headings   from E3's flight box and E6's range
    whether to add turns, climbs or a figure of eight
"""
import math
import sys

# The shared start-up for every experiment, and the store of saved results.
from windmap_hw import drones, handoff, session

EXPERIMENT = "e07_validation"
DRAFT = True              # set to False only when the design below has been settled

# --- THE DESIGN: every number that defines the experiment. ALL PLACEHOLDERS. ------
DESIGN = {
    "rect_x_m": 1.6,                       # the rectangle, centred on the take-off spot
    "rect_y_m": 1.0,
    "speeds": (0.4, 0.6, 0.85),            # m/s: deliberately not E6's speeds
    "height_m": 1.0,
    "pause_s": 2.0,                        # hover at each corner
    "hover_s": 8.0,                        # hover at the start and at the end
}


def circuit(heading_deg, design=DESIGN):
    """A flight round the rectangle at each speed, facing `heading_deg` throughout
    (relative to the heading the drone took off with)."""
    def sequence(f):
        hx, hy = design["rect_x_m"] / 2.0, design["rect_y_m"] / 2.0
        corners = [(f.home[0] + sx * hx, f.home[1] + sy * hy)
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f.takeoff(design["height_m"])
        f.move_to(x=corners[0][0], y=corners[0][1], yaw_deg=f.home_yaw + heading_deg)
        f.hold(design["hover_s"], "hover_start")
        for speed in design["speeds"]:
            for i in (1, 2, 3, 0):                      # round the rectangle, back to the start
                f.line_to(*corners[i], speed=speed, label=f"side_{i}")
                f.hold(design["pause_s"], "pause")
        f.hold(design["hover_s"], "hover_end")
        f.move_to(x=f.home[0], y=f.home[1])
    return sequence


def print_design(args):
    """For --plan: the design, and whether it stays inside what E6 calibrated."""
    drone = drones.get(args.drone)
    print("E7 design (DRAFT: every value is a placeholder)")
    for key, value in DESIGN.items():
        print(f"  {key:10s} {value}")
    ranges = [handoff.get(drone.name, f"e06.speed_range_{a}_ms", None, simulated=args.dry_run)
              for a in "xy"]
    if None in ranges:
        print("\nNo E6 calibration is saved yet, so the speeds cannot be checked against "
              "its range.\n")
        return
    low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
    print(f"\nE6 was fitted over {low:.2f} to {high:.2f} m/s.")
    for speed in DESIGN["speeds"]:
        inside = low <= speed <= high
        # On a diagonal heading each axis sees less than the full speed.
        along = speed * abs(math.cos(math.radians(args.heading)))
        print(f"  {speed:.2f} m/s: {'inside' if inside else 'OUTSIDE the calibrated range'}"
              f"   (the drone's forward axis sees {along:.2f} m/s on the x sides)")
    print()


def main():
    parser = session.parser(__doc__, flying=True)
    parser.add_argument("--heading", type=float, default=30.0,
                        help="degrees the drone is turned from its take-off heading")
    args = parser.parse_args()
    sequence = circuit(args.heading)

    if args.plan:
        print_design(args)
        sys.exit(0 if session.plan_only(args, sequence) else 1)
    if DRAFT and not (args.dry_run or args.crazysim):
        sys.exit("E7 is still a DRAFT: its design has not been settled, so it does not fly "
                 "a real drone. Use --plan or --dry-run.")

    with session.open_session(args, EXPERIMENT, label=f"e07_heading{args.heading:.0f}") as s:
        s.meta.update(heading_deg=args.heading, design=DESIGN, draft=DRAFT)
        s.fly(sequence)


if __name__ == "__main__":
    main()
