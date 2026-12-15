"""(b) Log the drone sitting on the desk and write a CSV. Motors stay off.

    python scripts/02_desk_log.py                          # 60 s, 'wind' preset, 100 Hz
    python scripts/02_desk_log.py --seconds 10 --notes "battery B, props off"
    python scripts/02_desk_log.py --preset position --rate 50
    python scripts/02_desk_log.py --dry-run                # simulated drone, no radio
"""
import argparse
import sys
import time

from windmap_hw import CfLogger, DroneError, LogSetupError, config, connect, drone, new_run
from windmap_hw.recording import load_cf


def print_results(log):
    summary = log.summary()
    print(f"\n=== Result: {summary['rows']} rows in {summary['duration_s']:.1f} s ===")
    for i, block in enumerate(summary["blocks"]):
        verdict = "OK" if block["lost_pct"] < 1.0 else "LOSING PACKETS"
        print(f"  block {i}: {block['rate_hz']:6.1f} Hz (asked {log.rate_hz:g}), "
              f"{block['lost']} lost = {block['lost_pct']:.2f} %  {verdict}")
    print(f"\n  {'variable':24s}{'mean':>12s}{'std':>12s}{'min':>12s}{'max':>12s}")
    stats = log.stats()
    for name in log.variables:
        if name in stats:
            mean, std, low, high, _ = stats[name]
            print(f"  {name:24s}{mean:12.4g}{std:12.4g}{low:12.4g}{high:12.4g}")
        else:
            print(f"  {name:24s}   no data received")

    print("\nWhat to look at:")
    if "acc.z" in stats:
        g = stats["acc.z"][0]
        print(f"  acc.z mean {g:.3f} g   (level and still: close to 1.000)")
    if "gyro.x" in stats:
        print(f"  gyro std  {stats['gyro.x'][1]:.2f} deg/s (still: well under 1)")
    rpm = [stats[f"motor.m{m}_rpm"] for m in "1234" if f"motor.m{m}_rpm" in stats]
    if rpm:
        print(f"  RPM range {min(s[2] for s in rpm):g} to {max(s[3] for s in rpm):g}"
              "   (motors off: expect 0, or 65535 = 'no reading')")
    if "pm.vbat" in stats:
        print(f"  battery   {stats['pm.vbat'][0]:.2f} V")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--rate", type=float, default=config.LOG_RATE_HZ, help="Hz")
    parser.add_argument("--preset", default="wind", choices=sorted(config.PRESETS))
    parser.add_argument("--label", default="desk", help="short name for the run folder")
    parser.add_argument("--notes", default="", help="free text stored with the data")
    parser.add_argument("--dry-run", action="store_true", help="simulated drone, no radio")
    args = parser.parse_args()

    try:
        with connect(dry_run=args.dry_run) as cf:
            drone.print_info(cf)
            run = new_run(args.label, notes=args.notes, dry_run=args.dry_run)
            path = run / "cf.csv"
            log = CfLogger(cf, config.PRESETS[args.preset], rate_hz=args.rate, path=path)
            with log:
                print(f"\nLogging '{args.preset}' ({len(log.variables)} variables in "
                      f"{len(log.blocks)} blocks) at {log.rate_hz:g} Hz for "
                      f"{args.seconds:g} s. Ctrl-C stops early and keeps the file.")
                start = time.time()
                try:
                    while time.time() - start < args.seconds and drone.is_connected(cf):
                        time.sleep(1.0)
                        s = log.summary()
                        rates = "/".join(f"{b['rate_hz']:.0f}" for b in s["blocks"])
                        vbat = log.latest.get("pm.vbat")
                        print(f"  {time.time() - start:5.0f} s  rows {s['rows']:6d}  "
                              f"{rates} Hz  lost {s['lost']}"
                              + (f"  battery {vbat:.2f} V" if vbat else ""))
                except KeyboardInterrupt:
                    print("\nStopped by Ctrl-C.")
    except (DroneError, LogSetupError) as e:
        print(f"ERROR: {e}")
        return 1

    print_results(log)
    table = load_cf(path)
    print(f"\nSaved {path}")
    print(f"Loads back as {len(table)} samples x {table.shape[1]} columns "
          "(windmap_hw.load_cf).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
