"""Every setting of the WindMap hardware layer, in one place.

Edit values here; nothing else in the package hard-codes an address, a name
or a rate.
"""
from pathlib import Path

# --- Drone -----------------------------------------------------------------
URI = "radio://0/60/2M/E7E7E7E7A1"
CONNECT_TIMEOUT_S = 20.0          # give up waiting for parameters after this
# cflib stores the drone's variable tables here so reconnecting takes ~1 s.
# Kept outside the (iCloud-synced) repo on purpose.
TOC_CACHE_DIR = Path.home() / ".cache" / "windmap_hw"

# --- Vicon -----------------------------------------------------------------
VICON_IP = "192.168.0.100"
VICON_PORT = 801
# The ONLY object this code will ever read. There is no command-line override
# and no fallback: other people's objects are streaming on the same system.
VICON_OBJECT = "cf_windmap"
VICON_EXPECTED_HZ = 200

# --- Rates -----------------------------------------------------------------
LOG_RATE_HZ = 100                 # 100 Hz is the fastest the radio log allows
BRIDGE_RATE_HZ = 100              # Vicon positions sent to the drone per second
# The radio reliably carries ~350 full packets/s. One log block = one packet
# per sample, so 3 blocks at 100 Hz is the practical ceiling.
RADIO_BUDGET_PPS = 300

# --- Bridge safety ---------------------------------------------------------
VICON_MAX_AGE_S = 0.05            # never send a sample older than this
VICON_LOST_TIMEOUT_S = 0.5        # no valid sample for this long = object lost
CONVERGE_TOL_M = 0.05             # estimate within this of Vicon = converged
CONVERGE_TIMEOUT_S = 10.0
# Measurement noise the drone's Kalman filter assumes for our data.
# None keeps the firmware default.
EXT_POS_STD_DEV = None            # metres (firmware default 0.01)
EXT_QUAT_STD_DEV = None           # only used with full_pose=True

# --- Recording -------------------------------------------------------------
# Runs go to hardware/data/<date>/<time>_<label>/ (git-ignored).
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# --- Variable presets ------------------------------------------------------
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
}
