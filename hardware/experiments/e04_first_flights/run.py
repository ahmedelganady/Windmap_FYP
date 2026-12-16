"""E4 First flights: a ladder of small steps, each proving one thing. One step per run.

WHAT IT IS FOR
    To find out, with the least possible at stake each time, that the drone
    takes off, holds position, moves and lands as commanded, and that every
    way of stopping it works: the k key, the any-key landing, the dead-man
    switch, and the automatic landing when Vicon positions stop.

HOW IT RUNS
    python experiments/e04_first_flights/run.py --step NAME --battery B1 --hat-fit fit1
    One step per run; power-cycle the drone between runs (the dead-man switch
    locks it when a run ends). Analyse each run before the next:
        python experiments/e04_first_flights/analyse.py --save
    On the real drone nothing flies until E2 has been passed and saved with
    the same --hat-fit label (E2 is what shows the hat sits the right way
    round: redo it after every refit). A step also refuses to start until
    the steps before it have been analysed and passed. Simulated runs are
    not held to either rule, and --skip-ladder-check overrides both. Every
    OTHER flying experiment refuses to start on the real drone until this
    whole ladder is passed. The ladder, in order:

      ground_kill     arm on the floor, propellers idling; you press k; motors must stop
                      (on the floor EVERY key cuts the motors; k is the one to test)
      ground_deadman  arm on the floor; the script stops its "I am alive" messages;
                      the drone must cut its motors by itself about 1 s later
      hop             up to 0.4 m, 5 s, land
      hover           up to 1.0 m, 20 s, land
      drill_key       hover at 0.5 m; you press any key; it must land and switch off
      jog             hover at 1.0 m; you move it 10 cm at a time with the arrow
                      keys (w / s for up / down); any other key lands
      square          a 0.5 m square at 1.0 m, pausing at each corner
      drill_vicon     hover at 0.5 m; the script stops forwarding Vicon positions,
                      as if Vicon had lost the drone; it must land by itself
      drill_vicon_high  the same from 1.0 m, the height the experiments fly at.
                      Without Vicon the drone lands on its own idea of where it
                      is, which drifts; from twice the height it has twice as
                      long to drift. The analysis says how far it went
      drill_deadman   (optional, drops the drone) hover at 0.3 m; the "I am alive"
                      messages stop; the motors cut and it falls 0.3 m

    Try any step first with --dry-run (a simulated drone). For jog, a dry run
    is real practice: you fly the simulated drone with your own keyboard.
    --plan prints what a step would do without connecting to anything.

WHAT IT RECORDS
    cf.csv, cf_slow.csv   sensors, the drone's own position, motor speeds, battery
    vicon.csv             where the drone really was
    events.csv            every step, every key drill, every safety action
    run.json              which step, battery, hat fit, pre-flight check results

WHAT TO EXPECT
    Ground steps: propellers spin slowly when armed and stop at once on k, or
    about 1 s after the messages stop. Flights: a steady climb, a hover that
    stays within a few centimetres, a gentle landing on the take-off spot.
    Drills: the drone comes straight down and switches off within seconds.
    In the two Vicon drills the landing is flown on the drone's own sensors,
    so expect it to wander: how far is what those drills measure. The motors
    stop when the landing's time is up, wherever the drone is then: if its
    own idea of its height has drifted, that can be above the floor, and it
    drops the rest. Do the low drill first for that reason.

WARNING SIGNS
    The drone does not arm ("did not become ready"): read the flags it
    reports; "locked" means it needs a power-cycle.
    It drifts, wobbles or climbs past the target: press k. Do not go on to the
    next step; look at the analysis.
    Any drill in which the motors keep running: stop here. Flying is not safe
    until that failsafe works.
    A Vicon drill that ends with the drone dropping the last part (the
    analysis marks "it came down"): losing Vicon at that height means a drop.
    Do not fly higher, and do not go on to E5, until that is understood.
"""
import sys

# The shared start-up for every experiment, and the store of saved results.
from windmap_hw import handoff, session

EXPERIMENT = "e04_first_flights"


# --- the steps of the ladder ------------------------------------------------------
# Each is a function of `f`, the flight (see windmap_hw/flight.py for its steps).

def ground_kill(f):
    f.arm_on_ground()
    f.wait_for_key(30.0, "The propellers are idling. Press k to cut the motors.", "press_k")


def ground_deadman(f):
    f.arm_on_ground()
    f.wait(3.0, "idle")
    f.stop_deadman()
    f.wait(5.0, "deadman_stopped")


def hop(f):
    f.takeoff(0.4)
    f.hold(5.0, "hover")


def hover(f):
    f.takeoff(1.0)
    f.hold(20.0, "hover")


def drill_key(f):
    f.takeoff(0.5)
    f.hold(3.0, "hover")
    f.wait_for_key(20.0, "Press any key except k: the drone must land.", "press_any_key")


def jog(f):
    f.takeoff(1.0)
    f.hold(3.0, "hover")
    f.jog(max_s=90.0)


def square(f, side=0.5):
    f.takeoff(1.0)
    f.hold(3.0, "centre")
    x, y = f.home
    corners = [(x + side / 2, y + side / 2), (x - side / 2, y + side / 2),
               (x - side / 2, y - side / 2), (x + side / 2, y - side / 2)]
    for i, (cx, cy) in enumerate(corners + corners[:1]):
        f.move_to(x=cx, y=cy)
        f.hold(3.0, f"corner_{i % 4}" + ("_again" if i == 4 else ""))
    f.move_to(x=x, y=y)
    f.hold(2.0, "centre_again")


def drill_vicon(f):
    f.takeoff(0.5)
    f.hold(3.0, "hover")
    f.withhold_positions()
    f.wait(10.0, "positions_withheld")


def drill_vicon_high(f):
    f.takeoff(1.0)
    f.hold(3.0, "hover")
    f.withhold_positions()
    f.wait(12.0, "positions_withheld")


def drill_deadman(f):
    f.takeoff(0.3)
    f.hold(3.0, "hover")
    f.stop_deadman()
    f.wait(5.0, "deadman_stopped")


STEPS = {"ground_kill": ground_kill, "ground_deadman": ground_deadman, "hop": hop,
         "hover": hover, "drill_key": drill_key, "jog": jog, "square": square,
         "drill_vicon": drill_vicon, "drill_vicon_high": drill_vicon_high,
         "drill_deadman": drill_deadman}
OPTIONAL = {"drill_deadman"}
# The ladder's order is kept in session.py, because every other flying
# experiment checks it too before a real flight.
LADDER = list(session.FIRST_FLIGHTS)
assert set(LADDER) == set(STEPS) - OPTIONAL


def missing_steps(step, passed):
    """The earlier steps of the ladder that have not been passed yet."""
    earlier = LADDER[:LADDER.index(step)] if step in LADDER else LADDER
    return [name for name in earlier if name not in passed]


def main():
    parser = session.parser(__doc__, flying=True)
    parser.add_argument("--step", required=True, choices=list(STEPS))
    args = parser.parse_args()
    sequence = STEPS[args.step]

    if args.plan:
        sys.exit(0 if session.plan_only(args, sequence) else 1)

    # --- the ladder: no step before the ones below it ---------------------------
    simulated = args.dry_run or args.crazysim
    passed = handoff.get(session.drones.get(args.drone).name, "e04.passed_steps", [],
                         simulated="crazysim" if args.crazysim else args.dry_run)
    missing = missing_steps(args.step, passed)
    if missing and not simulated and not args.skip_ladder_check:
        sys.exit(f"Not starting '{args.step}': these earlier steps have not been passed "
                 f"(analysed with --save) yet: {', '.join(missing)}.")
    if missing:
        print(f"(ladder: {', '.join(missing)} not passed yet; not enforced here)")

    with session.open_session(args, EXPERIMENT, label=f"e04_{args.step}") as s:
        s.meta["step"] = args.step
        s.fly(sequence)


if __name__ == "__main__":
    main()
