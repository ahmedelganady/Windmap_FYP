"""Drone profiles: one entry per physical drone.

    from windmap_hw import drones
    drone = drones.get()                # the default drone
    drone.uri, drone.vicon_object, drone.mass_kg

Everything that belongs to one particular drone lives here: its name, radio
address, Vicon object, mass and how it is fitted out. Code takes a profile and
reads what it needs, so adding a drone, a new version or a re-weighing is a
change to the data below and nothing else.

This file uses only the Python standard library, so the simulations can import
it without the radio or Vicon libraries installed.
"""
from dataclasses import asdict, dataclass

G = 9.81    # m/s^2, the same value simulations/windmap/airframes.py uses


@dataclass(frozen=True)
class Configuration:
    """How the drone is fitted out. A calibration is only valid for the
    configuration it was measured with, so keep this fixed and record it."""
    guards: bool          # propeller guards fitted
    hat: str              # the Vicon marker hat
    propellers: str
    battery: str


@dataclass(frozen=True)
class DroneProfile:
    name: str             # our name for this drone
    type: str             # the product
    version: str          # our build of it
    mass_kg: float        # take-off mass, everything fitted
    mass_measured: str    # date it was weighed
    uri: str              # radio address
    vicon_object: str     # its object in Vicon Tracker
    configuration: Configuration
    airframe: str = None  # name of an entry in simulations/windmap/airframes.py

    @property
    def weight_n(self):
        """Weight m*g in newtons."""
        return self.mass_kg * G

    def describe(self):
        """Everything above as a flat dict of text, for file headers."""
        out = asdict(self)
        out.update({f"config_{k}": v for k, v in out.pop("configuration").items()})
        return {key: str(value) for key, value in out.items()}

    def as_airframe(self, drag_per_mass=None, quadratic_per_mass=0.0,
                    valid_speed=None):
        """This drone as a `windmap.airframes.Airframe`, the object the
        simulation functions take.

        drag_per_mass is the measured drag coefficient divided by mass (1/s),
        which is what the calibration flights give. Without it, the entry
        named by `airframe` is returned. `valid_speed` (lowest, highest m/s
        the calibration covered) goes into the name so it is never lost.
        Needs the simulations package (`windmap`) to be installed.
        """
        from windmap import airframes
        from windmap.drag import DragModel
        if drag_per_mass is None:
            if self.airframe is None:
                raise ValueError(
                    f"{self.name} has no drag model yet: pass drag_per_mass from a "
                    "calibration, or set `airframe` in its profile.")
            return getattr(airframes, self.airframe)
        label = f"{self.name} (measured"
        if valid_speed is not None:
            label += f", valid {valid_speed[0]:g} to {valid_speed[1]:g} m/s"
        return airframes.Airframe(
            label + ")", self.mass_kg,
            DragModel(k=drag_per_mass * self.mass_kg,
                      a=quadratic_per_mass * self.mass_kg))


# --- The drones --------------------------------------------------------------
KAUS_V0 = DroneProfile(
    name="kaus_v0",
    type="Crazyflie 2.1 Brushless",
    version="v0",
    mass_kg=0.046,                      # with guards, hat and battery
    mass_measured="2026-12-15",
    uri="radio://0/60/2M/E7E7E7E7A1",
    vicon_object="kaus_v0",
    configuration=Configuration(
        guards=True,
        hat="3D-printed marker hat (version not recorded yet)",
        propellers="as supplied (not checked)",
        battery="as supplied (not checked)",
    ),
    airframe=None,                      # no drag model until E6 has measured one
)

DRONES = {d.name: d for d in (KAUS_V0,)}
DEFAULT = "kaus_v0"


def get(name=None):
    """The profile called `name`, or the default drone."""
    name = name or DEFAULT
    if name not in DRONES:
        raise KeyError(f"No drone profile called '{name}'. Known: "
                       f"{', '.join(DRONES)}. Add it in windmap_hw/drones.py.")
    return DRONES[name]


def vicon_objects():
    """The only Vicon object names this code may ever read."""
    return {d.vicon_object for d in DRONES.values()}
