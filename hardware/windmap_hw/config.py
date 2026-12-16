"""Settings of the WindMap hardware layer that belong to neither one drone nor
one room: rates, timeouts, file locations and which variables to log.

    drone-specific (radio address, Vicon object, mass)  ->  drones.py
    room-specific (Vicon address, flight box)           ->  arena.py
    flight safety limits                                ->  safety.py
"""
from pathlib import Path

# --- A switch that forbids real hardware ---------------------------------------
# If this environment variable is set (to anything), connecting to a real drone
# or a real Vicon is refused. The tests set it, so no test, and no script a
# test starts, can ever reach the arena. To use it yourself:
#     WINDMAP_NO_HARDWARE=1 python experiments/...
NO_HARDWARE_ENV = "WINDMAP_NO_HARDWARE"


def hardware_forbidden():
    import os
    return bool(os.environ.get(NO_HARDWARE_ENV))


# --- Radio -------------------------------------------------------------------
CONNECT_TIMEOUT_S = 20.0          # give up waiting for parameters after this
# cflib stores the drone's variable tables here so reconnecting takes ~1 s.
# In the user's home folder, not in the repository: it is a cache, and a
# repository folder may be synced or shared.
TOC_CACHE_DIR = Path.home() / ".cache" / "windmap_hw"
# Where a CrazySim simulator listens (real firmware running on a PC).
CRAZYSIM_URI = "udp://127.0.0.1:19850"

# --- Rates -------------------------------------------------------------------
LOG_RATE_HZ = 100                 # 100 Hz is the fastest the radio log allows
SLOW_LOG_RATE_HZ = 10             # for values that change slowly
BRIDGE_RATE_HZ = 100              # Vicon positions sent to the drone per second
# The radio is said to carry roughly 350 full packets/s (a documentation
# figure, not measured here; two desk logs at 300/s lost nothing). One log
# block = one packet per sample, so 3 blocks at 100 Hz is the practical
# ceiling for one logger. The experiments run two loggers (3 blocks at 100 Hz
# and 2 at 10 Hz = 320 packets/s down) while about 110/s go up to the drone
# (Vicon positions and the dead-man messages). That total has not been tried
# on the real radio: the packet-loss line of every analysis is the check.
RADIO_BUDGET_PPS = 300

# --- Bridge ------------------------------------------------------------------
VICON_MAX_AGE_S = 0.05            # never send a sample older than this
VICON_MAX_LATENCY_S = 0.1         # ...nor one Vicon itself says was captured longer ago
                                  # than this (about 0.014 is normal in the arena)
VICON_LOST_TIMEOUT_S = 0.5        # no valid sample for this long = object lost
                                  # (flights use the shorter limit in safety.py)
CONVERGE_TOL_M = 0.05             # estimate within this of Vicon = converged
CONVERGE_TIMEOUT_S = 10.0
# Measurement noise the drone's Kalman filter assumes for our data.
# None keeps the firmware default.
EXT_POS_STD_DEV = None            # metres (firmware default 0.01)
EXT_QUAT_STD_DEV = None           # only used with full_pose=True

# --- Recording ---------------------------------------------------------------
# Runs go to hardware/data/<date>/<time>_<label>/ (git-ignored).
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
# Values measured by one experiment and needed by later ones (tracked in git).
CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"

# --- Variable presets --------------------------------------------------------
# Names are checked against the drone when logging starts. Order matters:
# neighbours of the same group (acc.x, acc.y, acc.z) stay in one radio packet
# so they are sampled at the same instant.
PRESETS = {
    # What the wind estimator needs. 62 bytes -> 3 blocks -> 300 packets/s.
    "wind": [
        "acc.x", "acc.y", "acc.z",                    # g, body frame
        "gyro.x", "gyro.y", "gyro.z",                 # deg/s
        "stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",  # deg
        "stabilizer.thrust", "pm.vbat",
        "motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm",
        "motor.m1", "motor.m2", "motor.m3", "motor.m4",   # commanded, 0-65535
        "supervisor.info",
    ],
    # Drone's own position and velocity estimate. 24 bytes -> 1 block.
    "position": [
        "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
        "stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz",
    ],
    # For checking the Vicon bridge. 50 bytes -> 2 blocks.
    "bridge": [
        "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
        "stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",
        "ext_pos.X", "ext_pos.Y", "ext_pos.Z",        # what the drone received
        "kalman.varPX", "kalman.varPY", "kalman.varPZ",
        "supervisor.info",
    ],
    # Every flight and every still-air experiment. 70 bytes -> 3 blocks at
    # 100 Hz: the raw IMU, the drone's own attitude and position, and the
    # motors with the battery. (The 2-byte status word travels with the IMU,
    # where there is room for it.)
    "flight": [
        "acc.x", "acc.y", "acc.z",                    # g, body frame
        "gyro.x", "gyro.y", "gyro.z",                 # deg/s
        "stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",  # deg
        # the Z group is the same estimate packed small: mm and mm/s
        "stateEstimateZ.x", "stateEstimateZ.y", "stateEstimateZ.z",
        "stateEstimateZ.vx", "stateEstimateZ.vy", "stateEstimateZ.vz",
        "motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm",
        "motor.m1", "motor.m2", "motor.m3", "motor.m4",   # commanded, 0-65535
        "pm.vbat", "supervisor.info",
    ],
    # Logged at 10 Hz next to "flight". 38 bytes -> 2 blocks.
    "flight_slow": [
        "ext_pos.X", "ext_pos.Y", "ext_pos.Z",        # position the drone received
        "kalman.varPX", "kalman.varPY", "kalman.varPZ",   # how sure its filter is
        "ctrltarget.x", "ctrltarget.y", "ctrltarget.z",   # where it is told to be (m)
        "pm.state", "radio.rssi",
    ],
}

# What a flight cannot do without: the safety monitor reads these. The rest of
# the "flight" list is for the analysis. A simulated firmware (CrazySim) that
# lacks some of the rest can still fly; scripts/05_check_crazysim.py lists
# what a given simulator has.
FLIGHT_ESSENTIAL = ["stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",
                    "stateEstimateZ.x", "stateEstimateZ.y", "stateEstimateZ.z",
                    "supervisor.info"]
