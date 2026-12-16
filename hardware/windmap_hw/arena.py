"""The room: where Vicon is, and the box the drone is allowed to fly in.

    from windmap_hw import arena
    room = arena.ARENA
    room.box.contains((x, y, z))

Everything that belongs to the room rather than to a drone lives here.

THE FLIGHT BOX IS A SAFETY LIMIT. It starts as None, and flight scripts
refuse to arm until you have typed it in. Experiment E3 measures where Vicon
tracks reliably and prints the numbers to put here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """An upright box in Vicon coordinates, in metres. Each axis is (low, high)."""
    x: tuple
    y: tuple
    z: tuple

    @property
    def sides(self):
        return (self.x, self.y, self.z)

    def outside_by(self, point):
        """How far outside the box `point` is, in metres. 0 when inside."""
        over = [max(low - p, p - high, 0.0) for p, (low, high) in zip(point, self.sides)]
        return max(over)

    def contains(self, point, margin=0.0):
        """True if `point` is inside, at least `margin` from every face."""
        return all(low + margin <= p <= high - margin
                   for p, (low, high) in zip(point, self.sides))

    def clamp(self, point, margin=0.0):
        """The nearest point that is inside, `margin` from every face."""
        return tuple(min(max(p, low + margin), high - margin)
                     for p, (low, high) in zip(point, self.sides))


@dataclass(frozen=True)
class Arena:
    name: str
    vicon_ip: str
    vicon_port: int
    vicon_hz: float
    box: Box = None               # None = not measured yet: no flying
    takeoff_spot: tuple = None    # (x, y) the drone starts from, or None
    # Which way "up arrow" points in manual jog mode, as a heading in Vicon
    # axes: 0 = +x, 90 = +y. Set it so the keys match where you stand.
    jog_forward_deg: float = 0.0


# --- The real room -----------------------------------------------------------
ARENA = Arena(
    name="arena",
    vicon_ip="192.168.0.100",
    vicon_port=801,
    vicon_hz=200,
    box=None,                     # e.g. Box(x=(-1.5, 1.5), y=(-1.0, 1.0), z=(0.0, 2.0))
    takeoff_spot=None,            # e.g. (0.0, 0.0)
)

# --- The simulated room (--dry-run and tests) --------------------------------
SIM_ARENA = Arena(
    name="simulated arena",
    vicon_ip="simulated",
    vicon_port=0,
    vicon_hz=200,
    box=Box(x=(-2.0, 2.0), y=(-1.5, 1.5), z=(0.0, 2.0)),
    takeoff_spot=(0.0, 0.0),
)
