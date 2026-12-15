"""(d) Bridge test, NO FLYING. Carry the drone around by hand and compare its
own position estimate with Vicon.

    python scripts/04_bridge_test.py                  # 60 s, position only
    python scripts/04_bridge_test.py --full-pose      # also send orientation
    python scripts/04_bridge_test.py --dry-run        # everything simulated

What happens: the drone is switched to its Kalman estimator, Vicon positions
are sent to it, both are recorded, and at the end the estimator is switched
back. The motors are never armed. Start with the drone still for a few
seconds, then move it slowly, then cover the markers briefly to see a dropout.
"""
import argparse
import sys
import time

import numpy as np

from windmap_hw import (BridgeError, CfLogger, DroneError, LogSetupError, ViconBridge,
                        ViconError, ViconReader, config, connect, drone, new_run)
from windmap_hw.recording import load_cf, load_vicon

EST = ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"]
ECHO = ["ext_pos.X", "ext_pos.Y", "ext_pos.Z"]


def best_delay(t, values, vicon, delays):
    """RMS difference (m) between `values` and Vicon for each assumed delay."""
    rms = []
    for delay in delays:
        diff = [values[:, k] - np.interp(t - delay, vicon.t, vicon[axis])
                for k, axis in enumerate("xyz")]
        rms.append(float(np.sqrt(np.mean(np.square(diff)))))
    i = int(np.argmin(rms))
    return delays[i], rms[i], rms


def analyse(run, settle_s=3.0):
    """Compare the two recorded files on a common clock."""
    cf = load_cf(run / "cf.csv")
    vicon = load_vicon(run / "vicon.csv")
    vicon = vicon[vicon.valid == 1]
    cf = cf[(cf.t > cf.t.iloc[0] + settle_s)].dropna(subset=EST + ECHO)
    cf = cf[(cf.t > vicon.t.iloc[0] + 0.5) & (cf.t < vicon.t.iloc[-1] - 0.5)]
    if len(cf) < 50 or len(vicon) < 50:
        print("  Too little data to analyse.")
        return
    t = cf.t.to_numpy()
    delays = np.arange(-0.05, 0.305, 0.005)

    print(f"\n=== Recorded comparison ({len(cf)} samples, first {settle_s:g} s skipped) ===")
    estimate = cf[EST].to_numpy()
    now = [estimate[:, k] - np.interp(t, vicon.t, vicon[axis]) for k, axis in enumerate("xyz")]
    for k, axis in enumerate("xyz"):
        print(f"  estimate - Vicon, {axis}: mean {1000 * np.mean(now[k]):7.1f} mm   "
              f"rms {1000 * np.sqrt(np.mean(now[k] ** 2)):6.1f} mm   "
              f"max {1000 * np.max(np.abs(now[k])):6.1f} mm")
    delay, rms, _ = best_delay(t, estimate, vicon, delays)
    print(f"  Best match if the estimate is {1000 * delay:.0f} ms behind Vicon: "
          f"rms {1000 * rms:.1f} mm")
    delay, rms, _ = best_delay(t, cf[ECHO].to_numpy(), vicon, delays)
    verdict = "OK" if rms < 0.005 else "CHECK: should be a few mm at most"
    print(f"  Position the drone says it received vs Vicon: rms {1000 * rms:.1f} mm "
          f"at {1000 * delay:.0f} ms delay  {verdict}")
    moved = float(np.ptp(vicon[["x", "y", "z"]].to_numpy(), axis=0).max())
    if moved < 0.2:
        print("  (The drone moved less than 20 cm, so the delays above mean little. "
              "Carry it around more.)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--full-pose", action="store_true",
                        help="send orientation as well as position")
    parser.add_argument("--label", default="bridge")
    parser.add_argument("--notes", default="")
    parser.add_argument("--dry-run", action="store_true", help="simulated drone and Vicon")
    args = parser.parse_args()

    run = None
    try:
        with connect(dry_run=args.dry_run) as cf, \
                ViconReader(fake={} if args.dry_run else None) as vicon:
            drone.print_info(cf)
            others = [n for n in vicon.subjects if n != vicon.object_name]
            print(f"Vicon object: {vicon.object_name}   (also streaming, never read: "
                  f"{', '.join(others) or 'nothing'})")
            vicon.require_object()
            before = drone.get_param(cf, "stabilizer.estimator")
            run = new_run(args.label, notes=args.notes, dry_run=args.dry_run)

            with vicon.record(run / "vicon.csv"), \
                    CfLogger(cf, config.PRESETS["bridge"], rate_hz=100,
                             path=run / "cf.csv") as log, \
                    ViconBridge(cf, vicon, full_pose=args.full_pose) as bridge:
                mode = "position + orientation" if args.full_pose else "position only"
                print(f"\nBridge running ({mode}). Estimator: "
                      f"{drone.ESTIMATORS.get(before, before)} -> kalman. "
                      "Hold the drone still...")
                settled = bridge.wait_converged()
                print("  Estimate settled on Vicon." if settled else
                      f"  NOT settled within {config.CONVERGE_TIMEOUT_S:g} s; carrying on "
                      "so you can see the numbers.")
                print(f"\n{'t':>5s}  {'Vicon x y z (m)':>24s}  {'estimate x y z (m)':>24s}  "
                      f"{'error mm':>8s}  {'sent':>6s}  {'drone r/p/y':>18s}  {'Vicon r/-p/y':>18s}")
                start = time.time()
                try:
                    while (time.time() - start < args.seconds and not bridge.lost
                           and drone.is_connected(cf)):
                        time.sleep(0.5)
                        s, err, now = vicon.latest(), bridge.error(), log.latest
                        if err is None or not s.valid:
                            print(f"{time.time() - start:5.1f}  object not tracked, "
                                  "nothing sent")
                            continue
                        est = [now.get(n, float("nan")) for n in EST]
                        rpy = [now.get(f"stateEstimate.{a}", float("nan"))
                               for a in ("roll", "pitch", "yaw")]
                        roll, pitch, yaw = s.rpy_deg
                        size = 1000 * sum(e * e for e in err) ** 0.5
                        print(f"{time.time() - start:5.1f}  "
                              f"{s.pos[0]:8.3f}{s.pos[1]:8.3f}{s.pos[2]:8.3f}  "
                              f"{est[0]:8.3f}{est[1]:8.3f}{est[2]:8.3f}  {size:8.0f}  "
                              f"{bridge.send_rate_hz:4.0f}Hz  "
                              f"{rpy[0]:6.1f}{rpy[1]:6.1f}{rpy[2]:6.1f}  "
                              f"{roll:6.1f}{-pitch:6.1f}{yaw:6.1f}")
                except KeyboardInterrupt:
                    print("\nStopped by Ctrl-C.")
            after = drone.get_param(cf, "stabilizer.estimator")
            cf_summary, vicon_summary = log.summary(), vicon.summary()
    except (DroneError, ViconError, BridgeError, LogSetupError) as e:
        print(f"ERROR: {e}")
        return 1

    print("\n=== Bridge ===")
    print(f"  positions sent     {bridge.sent}   skipped (untracked/stale) {bridge.skipped}")
    print(f"  object lost        {'YES - bridge stopped itself' if bridge.lost else 'no'}")
    print(f"  Vicon              {vicon_summary['invalid']} untracked frames, longest gap "
          f"{vicon_summary['longest_gap_s'] * 1000:.0f} ms, latency "
          f"{vicon_summary['mean_latency_ms']:.1f} ms")
    for i, block in enumerate(cf_summary["blocks"]):
        print(f"  drone log block {i}  {block['rate_hz']:.1f} Hz, {block['lost_pct']:.2f} % lost")
    restored = "restored" if after == before else "NOT RESTORED - power-cycle the drone"
    print(f"  estimator          {drone.ESTIMATORS.get(after, after)} ({restored})")
    analyse(run)
    print(f"\nSaved {run}/cf.csv and vicon.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
