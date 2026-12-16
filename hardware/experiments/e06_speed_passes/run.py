"""E6 Speed passes (DRAFT): how tilt, accelerometer and motor speed respond to airspeed.

    *** DRAFT. The design numbers below are placeholders. This script flies ***
    *** in simulation only and refuses to arm a real drone until the design ***
    *** has been settled from the results of E1 to E5.                      ***

WHAT IT IS FOR
    In still air, flying at a known speed is the same as hovering in a wind
    of that speed. Vicon measures the speed, so the arena stands in for a
    wind tunnel. Flying straight passes at several steady speeds gives the
    calibration a wind estimator needs: how much the drone tilts, and what
    its accelerometer reads, per metre per second of airspeed, along its
    forward axis and along its sideways axis. It also shows whether that
    response is a straight line over the speeds tested, and how much is lost
    by using only onboard sensors instead of Vicon's attitude.

HOW IT RUNS
    python experiments/e06_speed_passes/run.py --plan              (no hardware: start here)
    python experiments/e06_speed_passes/run.py --direction nose --dry-run
    One flight per direction of travel (each its own run and battery):
      nose      the drone flies along the lane nose first, and back tail first
      side      it faces across the lane and flies sideways, both ways
      diagonal  it faces 45 degrees to the lane: both axes at once, as a check
    Each flight: take off, go to one end of the lane, hover (the zero-speed
    reference), then out-and-back passes at each speed in a shuffled order,
    with a short hover between passes, a final hover, and land.
    Out-and-back cancels a steady draught and any slope in the lane; the
    shuffled order stops battery drain lining up with speed.

WHAT IT RECORDS
    cf.csv, cf_slow.csv   accelerometer, gyro, the drone's own attitude and
                          position, motor speeds and commands, battery
    vicon.csv             true position and attitude (speed comes from these)
    events.csv            every pass, with its commanded speed and direction
    run.json              direction, the design numbers used, battery, hat fit

WHAT TO EXPECT (guesses, to be confirmed: nothing here has been measured)
    Roughly 3 to 4 degrees of tilt per m/s. That is my reading of published
    Crazyflie Brushless models; the Crazyflie 2.0 entry in
    simulations/windmap/airframes.py would give only 1.4. A response close to
    a straight line up to 1 m/s. Out and back agreeing within noise.

WARNING SIGNS
    Out and back disagreeing: the air changed during the flight, or the drone
    drags differently nose-first and tail-first. Two things do NOT show
    there, so the analysis checks each on its own. A STEADY draught along
    the lane only shifts the fitted offset: that offset is compared with the
    hover offset from E5. A heading estimate that has drifted (the drone
    then flies slightly crabwise) is compared with Vicon's heading directly.
    Too little steady data at the top speed: the lane is too short for it;
    lower the top speed or lengthen the lane.

STILL TO DECIDE (with real numbers from E1 to E5; --plan shows what they imply)
    lane length and direction     from E3's flight box
    speeds and the top speed      from the lane length and E5's noise
    passes per speed              from E5's noise per second
    pause between passes          from E4's settle times
    whether to add a second diagonal, vertical passes, or added mass
"""
import math
import random
import sys

# The shared start-up for every experiment, saved results, and the safety limits.
from windmap_hw import drones, handoff, session
from windmap_hw.safety import Limits

EXPERIMENT = "e06_speed_passes"
DRAFT = True              # set to False only when the design below has been settled

# --- THE DESIGN: every number that defines the experiment. ALL PLACEHOLDERS. ------
DESIGN = {
    "lane_m": 2.0,                         # length of each pass
    "lane_axis": "x",                      # arena axis the passes run along: "x" or "y"
    "speeds": (0.25, 0.5, 0.75, 1.0),      # m/s; 1.0 is the stock limit (read from the firmware source)
    "pairs": 2,                            # out-and-back pairs per speed
    "height_m": 1.0,
    "pause_s": 2.0,                        # hover between passes
    "hover_s": 10.0,                       # hover at the start and at the end
    "shuffle_seed": 1,                     # the shuffled order is the same every time
}
DIRECTIONS = {"nose": 0.0, "side": 90.0, "diagonal": 45.0}    # heading relative to the lane
# Used only by --plan to estimate what a pass will give. Placeholders.
ASSUMED = {"drag_per_mass": 0.6,           # 1/s: a guess (see E5's analyse.py, K_PROVISIONAL)
           "speed_up_s": 1.5}              # time a pass takes to reach steady speed


def passes(direction, design=DESIGN):
    """A flight for one direction of travel, as a function of the flight `f`."""
    def sequence(f):
        # The lane is centred on the take-off spot.
        angle = 0.0 if design["lane_axis"] == "x" else 90.0
        half = design["lane_m"] / 2.0
        ax, ay = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        start = (f.home[0] - half * ax, f.home[1] - half * ay)
        end = (f.home[0] + half * ax, f.home[1] + half * ay)

        f.takeoff(design["height_m"])
        f.move_to(x=start[0], y=start[1], yaw_deg=angle + DIRECTIONS[direction])
        f.hold(design["hover_s"], "hover_start", direction=direction)

        speeds = list(design["speeds"]) * design["pairs"]
        random.Random(design["shuffle_seed"]).shuffle(speeds)
        for speed in speeds:
            f.line_to(*end, speed=speed, label=f"{direction}_out")
            f.hold(design["pause_s"], "pause")
            f.line_to(*start, speed=speed, label=f"{direction}_back")
            f.hold(design["pause_s"], "pause")

        f.hold(design["hover_s"], "hover_end", direction=direction)
        f.move_to(x=f.home[0], y=f.home[1])
    return sequence


def print_design(args):
    """For --plan: the design, what earlier experiments say about it, and what
    each speed would give. This is where settling the design starts."""
    drone = drones.get(args.drone)

    def saved(key):
        return handoff.get(drone.name, key, None, simulated=args.dry_run)

    print("E6 design (DRAFT: every value is a placeholder)")
    for key, value in DESIGN.items():
        print(f"  {key:14s} {value}")

    print("\nWhat earlier experiments say (from the saved values):")
    hints = [("e03.lane_m", "longest lane in the flight box, m", "lane_m should not exceed this"),
             ("e03.lane_axis", "its direction", "lane_axis"),
             ("e04.step_settle_s", "time a small move takes to settle, s", "pause_s"),
             ("e05.hold_rms_m", "position hold, m", "margin at the lane ends"),
             ("e05.draught_ms", "room draught, m/s", "the lowest speed should be well above this"),
             ("e05.tilt_noise_1s_deg", "tilt noise of 1 s averages (Vicon, onboard, acc), deg",
              "pairs"),
             ("e05.noise_alike_s", "how long the noise stays alike, s", "shortest useful stretch")]
    for key, what, affects in hints:
        value = saved(key)
        print(f"  {what:55s} {'not measured yet' if value is None else value}   -> {affects}")
    lane = saved("e03.lane_m")
    if lane is not None and DESIGN["lane_m"] > lane:
        print(f"  !! lane_m = {DESIGN['lane_m']} is longer than the measured lane ({lane} m). "
              "This is only a warning;\n     what stops a flight is the plan check against the "
              "flight box in arena.py.")

    noise = saved("e05.tilt_noise_1s_deg")
    k, speed_up = ASSUMED["drag_per_mass"], ASSUMED["speed_up_s"]
    print(f"\nWhat each speed would give (assuming drag {k} 1/s and {speed_up} s to reach speed):")
    print("  speed   pass time   steady time per pass   steady in all   expected tilt"
          + ("   tilt known to" if noise else ""))
    for speed in DESIGN["speeds"]:
        pass_s = DESIGN["lane_m"] / speed
        steady = max(pass_s - speed_up, 0.0)
        total = steady * 2 * DESIGN["pairs"]
        tilt = math.degrees(math.atan(k * speed / 9.81))
        line = (f"  {speed:4.2f}   {pass_s:7.1f} s   {steady:12.1f} s   {total:15.1f} s"
                f"   {tilt:9.2f} deg")
        if noise and total > 0:
            line += f"   +-{noise[0] / math.sqrt(total):.3f} deg"
        print(line + ("      <- no steady data: lane too short" if steady <= 0 else ""))
    print()


def main():
    parser = session.parser(__doc__, flying=True)
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="nose")
    args = parser.parse_args()
    sequence = passes(args.direction)

    if args.plan:
        print_design(args)
        sys.exit(0 if session.plan_only(args, sequence) else 1)
    if DRAFT and not (args.dry_run or args.crazysim):
        sys.exit("E6 is still a DRAFT: its design has not been settled, so it does not fly "
                 "a real drone. Use --plan or --dry-run.")

    with session.open_session(args, EXPERIMENT, limits=Limits(),
                              label=f"e06_{args.direction}") as s:
        s.meta.update(direction=args.direction, design=DESIGN, draft=DRAFT)
        s.fly(sequence)


if __name__ == "__main__":
    main()
