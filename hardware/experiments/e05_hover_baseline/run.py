"""E5 Hover baseline: what the drone reads when it hovers in still air.

WHAT IT IS FOR
    A wind estimator works from small changes in tilt, accelerometer and
    motor speed. This measures what those read with NO wind: the zero point
    (offsets), how noisy it is, and whether it holds still over a flight and
    from one battery or day to the next. It also checks that the room's air
    really is still, and that height above the floor makes no difference.
    Fly the heading sweep as the first flight of every session: it is the
    reference everything else that day is compared with.

HOW IT RUNS
    python experiments/e05_hover_baseline/run.py --sweep heading --battery B1 --hat-fit fit1
    Two flights, each its own run (power-cycle between them):

      --sweep heading   hover at 1 m, 40 s facing each of four directions a
                        quarter turn apart, then 15 s facing the first again.
                        About 3.5 minutes in the air.
      --sweep height    hover 40 s each at 1.0, 0.5 and 1.5 m, then 15 s at
                        1.0 m again. About 3 minutes. The flight box must
                        reach 1.8 m high for this one.

    Turning the drone separates what belongs to the drone (it turns with it)
    from what belongs to the room (a draught does not). Coming back to the
    first heading or height at the end shows what drifted during the flight.
    --plan prints the flight without connecting; --dry-run flies a simulation.

WHAT IT RECORDS
    cf.csv, cf_slow.csv   accelerometer, gyro, the drone's own attitude and
                          position, motor speeds and commands, battery
    vicon.csv             true position and attitude
    events.csv            when each hover began and ended
    run.json              battery, hat fit, date, notes: these are what let
                          runs be compared across batteries, days and refits

WHAT TO EXPECT
    Position held within a few centimetres. A steady tilt of up to a degree
    or two that turns with the drone (how the hat and the sensor sit), and
    almost none that stays with the room. Motor speeds near 15,500 rev/min
    (worked out from the 46 g mass and a published thrust constant, not yet
    seen), steady as the battery drains while the motor commands creep up.

WARNING SIGNS
    A tilt in the accelerometer's reading that stays with the room, worth
    more than about 0.1 m/s of wind: the air is moving (ventilation, a door,
    a fan still spinning down). The same in Vicon's tilt only: Vicon's "up"
    is not quite vertical, which is not air.
    Until E6 has measured the drone's drag, tilt is turned into wind speed
    with an ASSUMED drag figure, so this 0.1 m/s could be out by a factor of
    two or three either way.
    Offsets that differ from the last session by more than their noise: the
    hat was refitted or knocked, or a propeller is damaged.
    Thrust worked out from the motor speeds more than 10 % from the drone's
    weight (about 5 % in motor speed): the mass in the drone profile is
    wrong, or the speed readings cannot be trusted.
"""
import sys

# The shared start-up for every experiment, and the safety limits.
from windmap_hw import session
from windmap_hw.safety import Limits

EXPERIMENT = "e05_hover_baseline"
HOLD_S = 40.0             # each hover
AGAIN_S = 15.0            # the repeat of the first one, at the end
HEIGHT_M = 1.0


def heading_sweep(f):
    """Hover facing four directions, then the first again."""
    f.takeoff(HEIGHT_M)
    for heading in (0, 90, 180, 270):
        if heading:
            f.move_to(yaw_deg=f.home_yaw + heading)
        f.hold(HOLD_S, f"heading_{heading}", sweep="heading", heading_deg=heading)
    f.move_to(yaw_deg=f.home_yaw)
    f.hold(AGAIN_S, "heading_0_again", sweep="heading", heading_deg=0)


def height_sweep(f):
    """Hover at three heights, then the first again."""
    f.takeoff(HEIGHT_M)
    f.hold(HOLD_S, "height_1.0", sweep="height", height_m=1.0)
    for height in (0.5, 1.5):
        f.move_to(z=height)
        f.hold(HOLD_S, f"height_{height}", sweep="height", height_m=height)
    f.move_to(z=HEIGHT_M)
    f.hold(AGAIN_S, "height_1.0_again", sweep="height", height_m=1.0)


SWEEPS = {"heading": (heading_sweep, Limits()),
          # The height sweep hovers at 1.5 m, so the height limit is raised for it.
          "height": (height_sweep, Limits(max_height_m=1.8))}


def main():
    parser = session.parser(__doc__, flying=True)
    parser.add_argument("--sweep", choices=list(SWEEPS), default="heading")
    args = parser.parse_args()
    sequence, limits = SWEEPS[args.sweep]

    if args.plan:
        sys.exit(0 if session.plan_only(args, sequence, limits) else 1)

    with session.open_session(args, EXPERIMENT, limits=limits,
                              label=f"e05_{args.sweep}") as s:
        s.meta["sweep"] = args.sweep
        s.fly(sequence)


if __name__ == "__main__":
    main()
