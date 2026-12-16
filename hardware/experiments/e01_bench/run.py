"""E1 Bench test: the sensors at rest, motors off. No Vicon, no flight.

WHAT IT IS FOR
    Before anything flies we need to know what the drone's sensors say when
    nothing is happening: how long they take to settle after power-on, how
    much the gyro still drifts, how noisy they are, and what tilt the drone
    reports when it is in fact level. Those numbers are the floor every later
    measurement is compared against, and the settle time becomes the minimum
    wait before any flight.

HOW IT RUNS
    1. Put the drone on a flat, steady surface, switch it on WITHOUT moving
       it, and start this script within about 20 seconds.
    2. It records for 3 minutes. Do not touch the drone or the table.
    3. It then asks you four times to turn the drone a quarter turn on the
       same spot (90, 180, 270 degrees, then back to the start) and records a
       minute at each.
    About 8 minutes in all. The motors are never armed.

WHAT IT RECORDS
    cf.csv        accelerometer, gyro, the drone's own roll / pitch / heading,
                  battery, 100 times a second, with the drone's clock
    events.csv    which stretch is which (warmup, heading_90, ...)
    run.json      battery, hat fit, notes, drone profile

WHAT TO EXPECT (from two desk logs and your desk notes; not yet a firm picture)
    The reported tilt may creep for the first 1 to 2 minutes (your notes),
    then holds still. Gyro readings average within 0.1 deg/s of zero. The
    heading creeps by less than 0.1 deg/s. The tilt the drone reports splits
    cleanly into a part that turns with the drone (its own offset, roughly
    half a degree) and a part that stays with the table (the table's slope).

    Note: on the desk the drone runs its default attitude filter. Flights use
    a different one (the Kalman filter), restarted at the start of every run.
    So the settle time measured here is a stand-in for the flight filter's,
    not a measurement of it. The raw accelerometer and gyro lines of the
    analysis apply to both.

WARNING SIGNS
    Heading creeping faster than 0.1 deg/s: most likely the drone was moved
    while it switched on. Power-cycle it and leave it still. (A gyro that
    drifts slowly after power-on would look the same; two desk logs are not
    enough to tell these apart.)
    Tilt still creeping after 3 minutes, or the four headings not fitting
    together: the surface moved or is not rigid, or a sensor is drifting.
    More than 0.5 % of packets lost: move the radio dongle closer.
"""
# The shared start-up for every experiment: command line, connection, recording.
from windmap_hw import session

EXPERIMENT = "e01_bench"
WARMUP_S = 180.0          # the first, untouched stretch
HEADING_S = 60.0          # each of the four later stretches
HEADINGS = [90, 180, 270, 0]


def procedure(s, warmup_s=WARMUP_S, heading_s=HEADING_S):
    """The steps of the experiment. `s` is the session (see windmap_hw/session.py)."""
    # --- 1. the untouched stretch, straight after power-on --------------------
    s.record(warmup_s, "warmup", heading_deg=0)

    # --- 2. the same spot at four headings ------------------------------------
    # A sensor offset turns with the drone; a sloping table does not. Turning
    # the drone is what lets the analysis tell the two apart.
    for heading in HEADINGS:
        s.operator(f"Turn the drone to {heading} degrees (a quarter turn anticlockwise seen "
                   "from above), on the same spot, and let go.",
                   sim=lambda world, heading=heading: world.place(yaw_deg=heading))
        s.record(heading_s, f"heading_{heading}" + ("_again" if heading == 0 else ""),
                 heading_deg=heading)


def main():
    parser = session.parser(__doc__)
    parser.add_argument("--warmup-s", type=float, default=WARMUP_S,
                        help="seconds recorded before the first turn, drone untouched "
                             f"(default {WARMUP_S:.0f}; the analysis refuses less than 30, and "
                             "needs the tilt to have stopped creeping by the end)")
    parser.add_argument("--heading-s", type=float, default=HEADING_S,
                        help="seconds recorded at each of the four headings "
                             f"(default {HEADING_S:.0f}; the analysis leaves out the first 5)")
    args = parser.parse_args()

    # In a dry run the simulated drone has "just been switched on".
    world = None
    if args.dry_run:
        from windmap_hw import sim
        world = sim.World(sim.SimParams(boot_age_s=8.0))

    # No Vicon and no bridge: this experiment is the drone alone.
    with session.open_session(args, EXPERIMENT, vicon=False, world=world) as s:
        procedure(s, args.warmup_s, args.heading_s)


if __name__ == "__main__":
    main()
