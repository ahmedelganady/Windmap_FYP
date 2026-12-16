"""E2 Vicon agreement: do the drone and Vicon agree? Carried by hand, motors off.

WHAT IT IS FOR
    In flight the drone is steered by positions that Vicon measures and this
    laptop forwards to it (the "bridge"). Before trusting that with spinning
    propellers, this checks by hand that the two agree: on where the drone
    is, which way it faces, which way it tilts, and on timing. It also
    measures how the marker hat sits relative to the drone's own sensor,
    which later experiments need to compare Vicon tilt with onboard tilt.

HOW IT RUNS
    The bridge is switched on. Motors are never armed.
    1. The drone sits on the take-off spot; 15 s are recorded at each of
       four headings (you turn it a quarter turn between them).
    2. You pick it up and walk slowly around the spot, holding it level (30 s).
    3. You tilt it slowly each way: nose down, nose up, left, right (30 s).
    4. You twist it quickly left and right, like shaking your head (20 s).
       Sharp movements make the timing comparison precise.
    5. You put it back on the spot (10 s).
    About 4 minutes.

WHAT IT RECORDS
    cf.csv, cf_slow.csv   the drone's sensors, its own position and heading,
                          and the position it says it received from the bridge
    vicon.csv             every Vicon frame of the drone's own object
    events.csv            which stretch is which

WHAT TO EXPECT
    Sitting still: the drone's position within 3 cm of Vicon, heading within
    5 degrees. Tilting: the accelerometer and Vicon lean the same way by the
    same amount. Twisting: gyro and Vicon turn rates match, with Vicon's
    clock within about 30 ms of the drone's. The hat sits within a
    degree or two of the drone's sensor, the same at every heading.

WARNING SIGNS
    A tilt or turn-rate match of about -1 instead of +1: an axis is flipped
    (the hat was made or mounted the other way round in Vicon Tracker).
    A tilt match near 0 (or near -1 on both tilt axes) while the heading
    still agrees: the Vicon object's front is not the drone's front. The
    heading itself cannot show this, because the drone copies its heading
    from Vicon when the bridge starts. A drone flown like that would steer
    the wrong way, so fix the object in Vicon Tracker; never patch it in code.
    "positions reach the drone" failing: the bridge is not getting through.
    The estimator not being restored at the end: power-cycle the drone.
"""
import math

# The shared start-up for every experiment: command line, connection, recording.
from windmap_hw import session

EXPERIMENT = "e02_vicon_agreement"
STILL_S, WALK_S, TILT_S, TWIST_S = 15.0, 30.0, 30.0, 20.0
CARRY_HEIGHT = 1.0        # used only by the simulated hand


def procedure(s):
    """The steps of the experiment. `s` is the session (see windmap_hw/session.py)."""
    # --- 1. still, at four headings -------------------------------------------
    s.record(STILL_S, "still_0", heading_deg=0)
    for heading in (90, 180, 270):
        s.operator(f"Turn the drone a quarter turn anticlockwise (to {heading} degrees) "
                   "on the same spot, and let go.",
                   sim=lambda world, heading=heading: world.place(yaw_deg=heading))
        s.record(STILL_S, f"still_{heading}", heading_deg=heading)
    s.operator("Turn it back to where it started and let go.",
               sim=lambda world: world.place(yaw_deg=0))

    # --- 2. carried level, walking --------------------------------------------
    s.operator("Pick the drone up, hold it level at chest height. After Enter, walk "
               f"slowly around the take-off spot for {WALK_S:.0f} s.",
               sim=lambda world: world.carry(_walk))
    s.record(WALK_S, "walk", kind="carry")

    # --- 3. slow tilts ---------------------------------------------------------
    s.operator("Stand still. After Enter, tilt the drone slowly: nose down and back, "
               "nose up and back, left side down, right side down. About 20 degrees, "
               "2 s each way, and repeat.",
               sim=lambda world: world.carry(_tilt))
    s.record(TILT_S, "tilt", kind="carry")

    # --- 4. quick twists -------------------------------------------------------
    s.operator("After Enter, twist the drone quickly left and right about the vertical "
               "(like shaking your head), with a little nodding too.",
               sim=lambda world: world.carry(_twist))
    s.record(TWIST_S, "twist", kind="carry")

    # --- 5. back on the spot ---------------------------------------------------
    s.operator("Put the drone back on the take-off spot, facing as it started, and let go.",
               sim=_put_down)
    s.record(10.0, "still_end", heading_deg=0)


# --- the simulated hand (only used by --dry-run and the tests) --------------------
# Each returns ((x, y, z), (roll, pitch, yaw in radians)) at `t` seconds after
# it starts. The simulator moves smoothly from one to the next.
def _walk(t):
    return ((0.6 * math.sin(2 * math.pi * t / 15.0),
             0.5 * math.sin(2 * math.pi * t / 10.0), CARRY_HEIGHT), (0.0, 0.0, 0.0))


def _tilt(t):
    angle = math.radians(20.0) * math.sin(2 * math.pi * t / 8.0)
    nodding = int(t // 8.0) % 2 == 0                # 8 s of pitch, then 8 s of roll
    return ((0.0, 0.0, CARRY_HEIGHT), (0.0 if nodding else angle, angle if nodding else 0.0, 0.0))


def _twist(t):
    return ((0.0, 0.0, CARRY_HEIGHT),
            (math.radians(8.0) * math.sin(2 * math.pi * 1.3 * t),
             math.radians(8.0) * math.sin(2 * math.pi * 0.9 * t),
             math.radians(25.0) * math.sin(2 * math.pi * 1.7 * t)))


def _put_down(world):
    world.carry(lambda t: ((0.0, 0.0, 0.03), (0.0, 0.0, 0.0)), duration=2.5)


def main():
    args = session.parser(__doc__).parse_args()
    with session.open_session(args, EXPERIMENT) as s:      # Vicon and the bridge are on
        procedure(s)


if __name__ == "__main__":
    main()
