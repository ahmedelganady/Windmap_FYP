"""Check a CrazySim simulator before running the experiments on it.

What it is for
    CrazySim runs the real Crazyflie firmware on a PC. It is not the same
    build as the firmware on the drone, so some of the variables our scripts
    log, and some of the commands they send, may not exist there. This script
    finds out which, before an experiment trips over them.

How it runs
    python scripts/05_check_crazysim.py                  # CrazySim on this machine
    python scripts/05_check_crazysim.py --uri udp://127.0.0.1:19851
    python scripts/05_check_crazysim.py --dry-run        # our own simulated drone
    Start CrazySim first. The script connects, reads the firmware's list of
    loggable variables and of parameters, and compares them with what the
    flight scripts use. It sends nothing that arms or moves anything.

What it records
    Nothing in the experiment folders. The full list of what the simulated
    firmware offers is saved under data/drone_tables/ for reference.

What to expect
    We do not know yet what CrazySim's firmware offers: this script is how we
    find out. The motor speeds (motor.m1_rpm to m4_rpm) come from the real
    drone's motor controllers, so they are the most likely to be missing. If
    only "analysis" variables are missing the experiments still run with
    --crazysim: they log what exists and say what they left out.

What would suggest something is wrong
    * "cannot fly" lines: the safety monitor needs that variable, so a
      --crazysim flight will be refused before arming. The simulator's
      firmware is then too old or too different for these scripts.
    * A protocol version under 12: the library falls back to older commands
      for arming and for the dead-man switch. They may or may not behave the
      same; E4's ground steps in --crazysim show it.
    * It cannot connect: is CrazySim running, and on this port?
"""
import argparse
import sys
from datetime import datetime

from windmap_hw import DroneError, cflog, config, connect, drone

# The simulated variables to leave out with --dry-run --without, to try this
# script (and the experiments) against a firmware that lacks them.
RPM = ["motor.m1_rpm", "motor.m2_rpm", "motor.m3_rpm", "motor.m4_rpm"]

# What each logged variable is for, and what happens without it.
ANALYSIS_ONLY = {
    "motor.m1_rpm": "motor speed: the drag fit assumes hover speed, no thrust check",
    "motor.m2_rpm": "as m1_rpm", "motor.m3_rpm": "as m1_rpm", "motor.m4_rpm": "as m1_rpm",
    "acc.x": "accelerometer: no accelerometer-only wind estimate",
    "acc.y": "as acc.x", "acc.z": "as acc.x",
    "gyro.x": "gyro: no timing check against Vicon, no IMU-only attitude",
    "gyro.y": "as gyro.x", "gyro.z": "as gyro.x",
    "pm.vbat": "battery voltage: the battery checks are skipped in a simulated run",
}
# Parameters the scripts read or set. None of them stops a CrazySim flight.
PARAMETERS = {
    "stabilizer.estimator": "read for the record (the Vicon bridge sets it; CrazySim has no Vicon)",
    "stabilizer.controller": "read for the record",
    "commander.enHighLevel": "older firmware needed 1 here before take-off and go-to worked",
    "kalman.resetEstimation": "used by the Vicon bridge only",
    "posCtlPid.xVelMax": "the firmware's own speed limit, read for the record",
}


def check(types, params, protocol):
    """Print the report. Returns the names a flight cannot do without that are missing."""
    wanted = config.PRESETS["flight"] + config.PRESETS["flight_slow"]
    missing = [name for name in wanted if name not in types]
    blocking = [name for name in missing if name in config.FLIGHT_ESSENTIAL]

    print(f"\n=== The {len(wanted)} variables the flight scripts log ===")
    print(f"  present: {len(wanted) - len(missing)}    missing: {len(missing)}")
    for name in ("supervisor.info", *RPM):
        print(f"  {name:20s} {'present' if name in types else 'MISSING'}")
    if missing:
        print("\n  Missing, and what that means:")
        for name in missing:
            if name in blocking:
                meaning = "CANNOT FLY: the safety monitor needs it"
            else:
                meaning = ANALYSIS_ONLY.get(name, "recorded only: its column stays empty")
            print(f"    {name:22s} {meaning}")

    print("\n=== Parameters ===")
    for name, why in PARAMETERS.items():
        value = params.get(name)
        print(f"  {name:24s} {'not in this firmware' if value is None else '= ' + str(value):22s} {why}")
    if params.get("commander.enHighLevel") == "0":
        # Not known for CrazySim's firmware, so this is a pointer, not a verdict.
        print("  Note: commander.enHighLevel is 0. Our scripts never set it (the library for\n"
              "    firmware 2026.08 does not either). If a simulated take-off does nothing,\n"
              "    this is the first thing to look at.")

    print("\n=== Commands ===")
    print(f"  protocol version {protocol}: ", end="")
    if protocol is None:
        print("unknown")
    elif protocol >= 12:
        print("arming, motor cut and the dead-man switch use the same commands as on the drone")
    else:
        print("OLDER than 12. The library falls back to older commands for arming, the\n"
              "    motor cut and the dead-man switch. Not known to behave the same: run E4's\n"
              "    ground_kill and ground_deadman steps with --crazysim to see.")

    print("\n=== Verdict ===")
    if blocking:
        print(f"  A --crazysim flight will be refused: {', '.join(blocking)} missing.")
    elif missing:
        print("  Flights can run with --crazysim. They will log what exists and name what "
              "they left out;\n  the analysis treats the missing columns as 'no reading'.")
    else:
        print("  Everything the flight scripts log exists here.")
    return blocking


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--uri", default=config.CRAZYSIM_URI,
                        help=f"where CrazySim listens (default {config.CRAZYSIM_URI})")
    parser.add_argument("--dry-run", action="store_true",
                        help="use our own simulated drone instead (tests this script)")
    parser.add_argument("--without", default="", metavar="NAMES",
                        help="dry-run only: pretend these variables are missing, comma "
                             "separated; 'rpm' stands for the four motor speeds")
    args = parser.parse_args(argv)
    if not args.uri.startswith("udp://"):
        print("This check is for a simulator (a udp:// address). For the real drone "
              "use scripts/01_list_log_vars.py.")
        return 1

    # --- connect: to CrazySim, or to a stand-in built for the test ------------
    simulated = None
    if args.dry_run:
        from windmap_hw.fakes import FakeCrazyflie      # only needed for the dry run
        without = [n for n in args.without.split(",") if n]
        simulated = FakeCrazyflie(missing=[m for n in without
                                           for m in (RPM if n == "rpm" else [n])])
    try:
        with connect(uri=args.uri, simulated=simulated) as cf:
            facts = drone.print_info(cf)
            types = cflog.toc_types(cf)
            params = {f"{group}.{name}": value for group, members in cf.param.values.items()
                      for name, value in members.items()}
            try:
                protocol = cf.platform.get_protocol_version()
            except Exception:
                protocol = None
    except DroneError as e:
        print(f"ERROR: {e}\nIs CrazySim running, and listening on {args.uri}?")
        return 1

    # --- compare with what the flight scripts use ------------------------------
    blocking = check(types, params, protocol)

    # --- keep the full list -----------------------------------------------------
    if not args.dry_run:
        folder = config.DATA_DIR / "drone_tables"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        path = folder / f"crazysim_log_variables_{facts['firmware'].split()[0]}_{stamp}.txt"
        path.write_text("".join(f"{name} {ctype}\n" for name, ctype in types.items()))
        print(f"\nSaved the full list to {path}")
    return 2 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
