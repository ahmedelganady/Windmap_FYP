"""(c) Show what Vicon is streaming and print the pose of OUR object only.

    python scripts/03_print_vicon.py                  # 20 s of live pose
    python scripts/03_print_vicon.py --record         # also save vicon.csv
    python scripts/03_print_vicon.py --dry-run        # simulated Vicon, no network

The object name comes from the drone's profile in drones.py. Other people's objects are
listed by name so you can see them, and never read.
"""
import argparse
import sys
import time
from contextlib import nullcontext

from windmap_hw import ViconError, ViconReader, config, new_run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--record", action="store_true", help="save a vicon.csv")
    parser.add_argument("--label", default="vicon")
    parser.add_argument("--notes", default="")
    parser.add_argument("--dry-run", action="store_true", help="simulated Vicon")
    args = parser.parse_args()

    path = None
    try:
        with ViconReader(fake={} if args.dry_run else None) as vicon:
            print(f"Connected to Vicon. Objects streaming ({len(vicon.subjects)}):")
            for name in vicon.subjects:
                mine = name == vicon.object_name
                print(f"  {name:24s} {'<- ours' if mine else '(not ours, never read)'}")
            vicon.require_object()

            if args.record:
                path = new_run(args.label, notes=args.notes, dry_run=args.dry_run) / "vicon.csv"
            print(f"\n{'t':>5s} {'x':>8s} {'y':>8s} {'z':>8s}   {'roll':>7s} {'pitch':>7s} "
                  f"{'yaw':>7s}   {'rate':>6s} {'latency':>8s}   (m, deg, Hz, ms)")
            start, frames_at_start = time.time(), vicon.frames
            with vicon.record(path) if path else nullcontext():
                try:
                    while time.time() - start < args.seconds:
                        time.sleep(0.2)
                        s = vicon.latest()
                        t = time.time() - start
                        if s.age() > config.VICON_LOST_TIMEOUT_S:
                            print(f"{t:5.1f}   NO FRAMES for {s.age():.1f} s (network?)")
                        elif not s.valid:
                            print(f"{t:5.1f}   NOT TRACKED (markers hidden?)")
                        else:
                            roll, pitch, yaw = s.rpy_deg
                            print(f"{t:5.1f} {s.pos[0]:8.3f} {s.pos[1]:8.3f} {s.pos[2]:8.3f}   "
                                  f"{roll:7.1f} {pitch:7.1f} {yaw:7.1f}   "
                                  f"{vicon.rate_hz:6.0f} {s.latency * 1000:8.1f}")
                except KeyboardInterrupt:
                    print("\nStopped by Ctrl-C.")
            rate = (vicon.frames - frames_at_start) / (time.time() - start)
            summary = vicon.summary()
    except ViconError as e:
        print(f"ERROR: {e}")
        return 1

    print(f"\n=== Result: {summary['frames']} frames, {rate:.0f} Hz "
          f"(expected {vicon.room.vicon_hz}) ===")
    print(f"  not tracked     {summary['invalid']} frames ({summary['invalid_pct']:.2f} %), "
          f"{summary['dropouts']} dropouts")
    print(f"  longest gap     {summary['longest_gap_s'] * 1000:.0f} ms between tracked frames")
    print(f"  mean latency    {summary['mean_latency_ms']:.1f} ms")
    print("  Angles are right-handed; the Crazyflie reports pitch with the opposite sign.")
    if path:
        print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
