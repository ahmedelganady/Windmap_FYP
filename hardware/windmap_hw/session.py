"""The shared start of every experiment: connect, record, and (if asked) fly.

    args = session.parser(__doc__).parse_args()
    with session.open_session(args, "e05_hover_baseline") as s:
        s.fly(my_sequence)                 # my_sequence(flight) is the experiment

open_session connects to the drone and to Vicon, starts the Vicon-to-drone
bridge, makes the run folder and records everything into it until the block
ends. An experiment script is then only its own steps.

Three ways to run, chosen on the command line:
    (nothing)     the real drone and the real Vicon
    --dry-run     a simulated drone and Vicon (sim.py); nothing real is touched
    --crazysim    real firmware running in the CrazySim simulator, no Vicon
"""
import argparse
import json
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime

from . import arena, config, drones, flight as flight_tools, handoff  # noqa: F401
from . import drone as drone_tools
from .bridge import BridgeError, ViconBridge
from .cflog import CfLogger
from .recording import EventLog, new_run, software
from .safety import Limits
from .vicon import ViconError, ViconReader

CHECKLIST = """Before arming, check:
  - nobody is inside the flight area, and you are outside it
  - safety glasses on
  - someone knows you are flying (lone-working check-in)
  - propeller guards fitted, marker hat firmly attached TO THE DRONE
    (first flight after touching the hat: lift the drone 20 cm and watch the
    position printed by scripts/03_print_vicon.py follow it, then start again)
  - the drone is on the floor at the take-off spot with nothing above it
  - this window has the keyboard:   any key = land      k = MOTORS OFF"""

# Experiment E4's steps, in order. No other experiment flies a real drone
# until all of them have been passed (analysed with --save) for that drone.
FIRST_FLIGHTS = ("ground_kill", "ground_deadman", "hop", "hover", "drill_key", "jog",
                 "square", "drill_vicon", "drill_vicon_high")
FIRST_FLIGHTS_EXPERIMENT = "e04_first_flights"
HAT_CHECK_EXPERIMENT = "e02_vicon_agreement"


def parser(doc, flying=False):
    """An argument parser with the options every experiment shares. `doc` is
    the script's header; its first line becomes the description."""
    p = argparse.ArgumentParser(description=doc.strip().splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drone", default=None, help="drone profile name (default: the default drone)")
    p.add_argument("--dry-run", action="store_true", help="simulated drone and Vicon")
    p.add_argument("--crazysim", action="store_true",
                   help="real firmware in the CrazySim simulator (no Vicon)")
    p.add_argument("--battery", default="", help="which battery is fitted, e.g. B2")
    p.add_argument("--hat-fit", default="", help="a label you change each time the hat "
                   "is taken off and refitted, e.g. fit3")
    p.add_argument("--label", default=None, help="name for the run folder")
    p.add_argument("--notes", default="", help="free text stored with the run")
    p.add_argument("--quick", action="store_true",
                   help="shorten holds and recordings to a fifth (simulated runs only; "
                        "take-offs, moves and landings keep their length)")
    p.add_argument("--fault", action="append", default=[], metavar="NAME[@SECONDS]",
                   help="dry-run only: make something go wrong, e.g. vicon_dropout@6 "
                        "(6 s after take-off)")
    p.add_argument("--like-crazysim", action="store_true",
                   help="dry-run only: rehearse --crazysim in the built-in simulator "
                        "(no Vicon; the simulated drone knows its own position)")
    p.add_argument("--sim-without", default="", metavar="NAMES",
                   help="dry-run only: pretend the firmware cannot log these variables, "
                        "comma separated; 'rpm' stands for the four motor speeds")
    if flying:
        p.add_argument("--plan", action="store_true",
                       help="print what the flight would do, connect to nothing")
        p.add_argument("--keys", default=None, metavar="K1,K2,...",
                       help="dry-run only: play these key presses, e.g. up,up,w,land")
        p.add_argument("--skip-ladder-check", action="store_true",
                       help="fly although E2 has not been passed for this hat fit, or "
                            "E4's first-flight steps have not all been passed for this "
                            "drone (say why in --notes)")
    return p


class Session:
    """What an experiment gets from open_session()."""

    def __init__(self):
        self.args = self.experiment = self.drone = self.room = None
        self.cf = self.vicon = self.bridge = self.log = self.slow = None
        self.run = self.events = self.world = None
        self.limits = Limits()
        self.mode = "hardware"            # or "dry-run" or "crazysim"
        self.time_scale = 1.0
        self.preflight_watch_s = 3.0      # how long the pre-flight checks watch the drone
        self.meta = {}
        self.outcome = "completed"
        self.not_logged = []              # variables this (simulated) firmware does not have

    @property
    def simulated(self):
        return self.mode != "hardware"

    # --- helpers for experiments without flight -------------------------------
    def operator(self, message, sim=None):
        """Ask the person to do something and wait for Enter. In a dry run
        nobody is there, so `sim(world)` does it to the simulated drone."""
        if self.mode == "dry-run":
            print(f"[dry-run] {message}")
            if sim is not None:
                sim(self.world)
            time.sleep(0.3)
        else:
            input(f"\n>> {message}\n   Press Enter when done. ")
        self.events.add("operator", message)

    def record(self, seconds, label, kind="rest", **info):
        """Keep recording for `seconds` and mark the stretch as `label`."""
        seconds *= self.time_scale
        t0 = time.time()
        print(f"  recording '{label}' for {seconds:.0f} s ", end="", flush=True)
        while time.time() - t0 < seconds:
            if not drone_tools.is_connected(self.cf):
                raise drone_tools.DroneError("The radio link dropped while recording.")
            # The link can look open while nothing arrives: after 1 s without
            # radio contact the firmware drops all logging and does not say so
            # (see FakeCrazyflie.forget_log_blocks). Better to stop here than to
            # record minutes of nothing.
            for log in (self.log, self.slow):
                age = log.age() if log is not None else None
                if age is not None and age > 2.0:
                    raise drone_tools.DroneError(
                        f"The drone stopped sending its log {age:.0f} s ago, although the "
                        "radio link still looks open. Start the run again.")
            time.sleep(min(1.0, max(0.0, seconds - (time.time() - t0))))
            print(".", end="", flush=True)
        print(" done")
        self.events.add(kind, label, t0=t0, t1=time.time(), **info)

    def saved(self, key, default):
        """A value an earlier experiment saved (see handoff.py), or `default`."""
        which = {"hardware": False, "dry-run": True, "crazysim": "crazysim"}[self.mode]
        return handoff.get(self.drone.name, key, default, simulated=which)

    # --- flying -----------------------------------------------------------------
    def fly(self, sequence):
        """Pre-flight checks, confirmation, then sequence(flight), then land.

        Whatever happens (an error in the sequence, a safety trip, Ctrl-C) the
        drone is brought down and its motors are off before this returns.
        Returns True if the sequence ran to its end.
        """
        real = self.mode == "hardware"
        needed = [name for name in self.not_logged if name in config.FLIGHT_ESSENTIAL]
        if needed:
            raise SystemExit(f"Not flying: this firmware does not log {', '.join(needed)}, "
                             "which the safety monitor needs. "
                             "(scripts/05_check_crazysim.py lists what a simulator offers.)")
        scripted = self.args.keys.split(",") if getattr(self.args, "keys", None) else None
        if scripted is not None and real:
            raise SystemExit("--keys is for simulated runs only.")
        if real:
            self._hat_checked()
            self._first_flights_done()
        keys = flight_tools.Keys(scripted)
        link = flight_tools.LiveLink(self.cf, self.log, self.vicon, self.bridge, self.limits,
                                     self.room.box, self.events, keys).open()
        completed = False

        def preflight(watch_s):
            return flight_tools.preflight(link, self.room, self.limits, self._warmup_s(),
                                          keys_needed=real, watch_s=watch_s, real=real)
        try:
            self._wait_for_warmup()
            settled = True
            if self.bridge is not None:
                self.bridge.reset()               # level and still: restart the filter here
                settled = self.bridge.wait_converged()
            print("\nPre-flight checks:")
            checks = preflight(self.preflight_watch_s)
            if self.bridge is not None:
                checks.append(("estimate settled", settled,
                               "on Vicon after the filter restart" if settled else
                               "the drone's position did not settle on Vicon"))
            try:
                plan = flight_tools.preview(sequence, self.room.box, self.limits,
                                            start=link.position(), time_scale=self.time_scale)
                checks.append(("flight plan", True, f"{plan.flight_s:.0f} s in the air, "
                               "inside the flight box"))
            except (flight_tools.PlanError, flight_tools.FlightAborted) as e:
                checks.append(("flight plan", False, str(e)))
            except Exception as e:                # a bug in the experiment, found on the ground
                checks.append(("flight plan", False, "the plan itself failed: "
                               f"{type(e).__name__}: {e}"))
            self.meta["preflight"] = [list(c) for c in checks]
            if not flight_tools.print_checks(checks):
                self.outcome = "not flown: pre-flight checks failed"
                print("\nNOT FLYING: fix the items marked NO and run again.")
                return False
            if real:
                print("\n" + CHECKLIST)
                _forget_typed_ahead()             # "fly" typed before the question does not count
                if input("\nType  fly  and press Enter to arm and take off "
                         "(anything else cancels): ").strip().lower() != "fly":
                    self.outcome = "not flown: cancelled at the prompt"
                    print("Cancelled.")
                    return False
            # The checks above are as old as the time spent reading the
            # checklist. Look once more, briefly, right before arming.
            failed = [c for c in preflight(min(1.0, self.preflight_watch_s)) if not c[1]]
            if failed:
                self.outcome = "not flown: a check failed just before arming"
                print("\nNOT FLYING: this changed since the checks above:")
                flight_tools.print_checks(failed)
                return False
            keys.start()
            print("\nFlying.   " + flight_tools.KEY_HELP.splitlines()[1].strip())
            try:
                the_flight = flight_tools.Flight(
                    link, self.room.box, self.limits, self.events, self.time_scale, keys,
                    self.room.jog_forward_deg)
                sequence(the_flight)
                the_flight.land()
                completed = True
            except flight_tools.FlightOver as e:
                completed = True                  # landed normally, on the person's key
                print(f"\n{str(e)[0].upper()}{str(e)[1:]}.")
            except flight_tools.FlightAborted as e:
                self.outcome = f"ended early: {e}"
                print(f"\nFlight ended early: {e}")
            except BaseException as e:
                self.outcome = f"ended early: {type(e).__name__}: {e}"
                if link.monitor.watching != "ground":
                    link.end_now(f"the script failed: {type(e).__name__}: {e}")
                raise
            finally:
                if link.monitor.watching != "ground":
                    link.end_now("making sure the drone is down")
        finally:
            # Each of these is tried whatever happened to the one before (a
            # second Ctrl-C during the wait, a terminal that has gone): the
            # last one is what makes sure the motors are off.
            try:
                time.sleep(1.0)           # so the logs show the drone at rest afterwards
            finally:
                try:
                    keys.stop()
                finally:
                    link.close()
            if link.deadman.sent:
                print("The dead-man switch was used: the drone is now locked. "
                      "Power-cycle it before the next run.")
        return completed

    def _hat_checked(self):
        """A real flight needs experiment E2 passed with the hat as it sits now.

        The drone takes its heading from the hat. A hat put back turned by a
        quarter turn makes the drone push the wrong way the moment it takes
        off, and nothing before take-off shows it: the drone's heading
        estimate is SET from Vicon, so the two always agree. E2 compares the
        hat with the drone's own sensors while you tilt and turn it by hand,
        which does show it. So: a new hat fit needs a new E2."""
        if getattr(self.args, "skip_ladder_check", False):
            return
        fit = getattr(self.args, "hat_fit", "")
        last = handoff.last_saved(self.drone.name, HAT_CHECK_EXPERIMENT)
        problem = None
        if not fit:
            problem = "this run has no --hat-fit label"
        elif last is None:
            problem = "experiment E2 has not been analysed and saved for this drone"
        elif last.get("forced"):
            problem = "the last E2 was saved with --force although a check had not passed"
        elif last.get("hat_fit") != fit:
            problem = (f"the last E2 saved was for hat fit '{last.get('hat_fit', '')}', "
                       f"and this run says '{fit}'")
        if problem:
            raise SystemExit(
                f"Not flying: {problem}.\nE2 (experiments/e02_vicon_agreement) is what shows "
                "that the hat sits the right way round on the drone. Run and save it after "
                "every refit of the hat, with the same --hat-fit label as the flights. "
                "(--skip-ladder-check overrides this.)")

    def _first_flights_done(self):
        """A real flight of any other experiment needs every step of E4's
        ladder passed first. (E4 keeps its own steps in order.)"""
        if (self.experiment == FIRST_FLIGHTS_EXPERIMENT
                or getattr(self.args, "skip_ladder_check", False)):
            return
        passed = self.saved("e04.passed_steps", [])
        missing = [step for step in FIRST_FLIGHTS if step not in passed]
        if missing:
            raise SystemExit(
                f"Not flying: experiment E4's first-flight steps have not all been passed "
                f"(analysed with --save) for {self.drone.name}. Missing: {', '.join(missing)}.\n"
                "They are what shows that the abort keys, the dead-man switch and the "
                "landing work on this drone. (--skip-ladder-check overrides this.)")

    def _warmup_s(self):
        if self.mode == "crazysim":
            return 0.0                    # a simulated sensor has nothing to warm up
        return float(self.saved("e01.warmup_s", self.limits.warmup_s))

    def _wait_for_warmup(self):
        """The drone's attitude estimate needs time to settle after power-on.
        The drone's own clock says how long it has been on."""
        need = self._warmup_s()
        while self.log.latest_tick_ms is not None:
            left = need - self.log.latest_tick_ms / 1000.0
            if left <= 0:
                return
            print(f"\r  warming up: {left:4.0f} s to go (leave the drone still) ",
                  end="", flush=True)
            time.sleep(min(1.0, left))
        print()


def _what_it_can_log(s, names):
    """Of `names`, the variables this firmware can log. The others are named
    on the screen and remembered in s.not_logged; their columns are simply
    absent from the recording, and the analysis treats them as "no reading"."""
    from .cflog import toc_types
    types = toc_types(s.cf)
    missing = [name for name in names if name not in types]
    if missing:
        s.not_logged += missing
        print(f"This firmware cannot log: {', '.join(missing)}.\n"
              "  They are left out of the recording. "
              "(scripts/05_check_crazysim.py says what each is for.)")
    return [name for name in names if name in types]


def _forget_typed_ahead():
    """Throw away anything typed before a question was asked."""
    try:
        import termios                         # Unix terminals only
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:
        pass


@contextmanager
def open_session(args, experiment, vicon=True, bridge=True, world=None, limits=None,
                 label=None):
    """Connect, start recording, hand over a Session, and tidy up afterwards.

    vicon    False for experiments that do not use Vicon at all (E1)
    bridge   False to read Vicon without sending positions to the drone
    world    a sim.World to use for --dry-run (default: a fresh one)
    limits   safety.Limits for this experiment (default: the standard ones)
    label    name for the run folder (default: the experiment's name)
    """
    s = Session()
    s.args, s.experiment = args, experiment
    s.drone = drones.get(args.drone)
    s.limits = limits or Limits()
    if args.dry_run and args.crazysim:
        raise SystemExit("Choose one of --dry-run and --crazysim.")
    s.mode = "dry-run" if args.dry_run else "crazysim" if args.crazysim else "hardware"
    if s.mode == "hardware" and (args.quick or args.fault):
        raise SystemExit("--quick and --fault are for simulated runs only.")
    rehearsal = getattr(args, "like_crazysim", False)
    without = [n for n in getattr(args, "sim_without", "").split(",") if n]
    if s.mode != "dry-run" and (rehearsal or without):
        raise SystemExit("--like-crazysim and --sim-without are for --dry-run only.")
    s.time_scale = 0.2 if args.quick else 1.0
    s.room = arena.ARENA if s.mode == "hardware" else arena.SIM_ARENA
    use_vicon = vicon and s.mode != "crazysim" and not rehearsal

    simulated_cf, fake_vicon, uri = None, None, None
    running = False                            # True once the experiment's own steps run
    if s.mode == "dry-run":
        from . import sim                      # only needed for dry runs
        s.world = world or sim.World()
        for fault in args.fault:
            s.world.add_fault(fault)
        if rehearsal:                          # as in CrazySim: the simulator itself
            s.world.internal_positioning = True    # tells the drone where it is
            s.world.estimator = "2"
        rpm = [f"motor.m{i}_rpm" for i in "1234"]
        simulated_cf = sim.SimCrazyflie(
            s.world, missing=[m for n in without for m in (rpm if n == "rpm" else [n])])
        fake_vicon = {"pose_source": s.world.shared}
    elif s.mode == "crazysim":
        uri = config.CRAZYSIM_URI

    try:
        with ExitStack() as stack:
            s.cf = stack.enter_context(
                drone_tools.connect(s.drone, uri=uri, simulated=simulated_cf))
            facts = drone_tools.print_info(s.cf)
            if use_vicon:
                s.vicon = stack.enter_context(ViconReader(s.drone, s.room, fake=fake_vicon))
                others = [n for n in s.vicon.subjects if n != s.vicon.object_name]
                print(f"Vicon object: {s.vicon.object_name}   (also streaming, never read: "
                      f"{', '.join(others) or 'nothing'})")
                s.vicon.require_object()

            s.run = new_run(args.label or label or experiment, notes=args.notes,
                            dry_run=s.mode != "hardware")
            s.meta = {
                "experiment": experiment, "run": f"{s.run.parent.name}/{s.run.name}",
                "started": datetime.now().isoformat(timespec="seconds"),
                "mode": s.mode, "simulated": s.simulated,
                "battery": args.battery, "hat_fit": args.hat_fit, "notes": args.notes,
                "drone": s.drone.describe(), "arena": s.room.name,
                "flight_box": asdict(s.room.box) if s.room.box else None,
                "limits": asdict(s.limits), "firmware": facts,
                "software": software(),
                "options": {k: v for k, v in vars(args).items()
                            if v not in (None, "", [], False)},
            }
            _write_meta(s)
            try:                               # every parameter the drone has, as found
                (s.run / "params.json").write_text(json.dumps(s.cf.param.values, indent=1))
            except Exception as e:
                print(f"(could not save the drone's parameters: {e})")
            s.events = EventLog(
                s.run / "events.csv",
                {"file": "WindMap events, one row per step of the script",
                 "columns": "t0, t1 = start and end on the laptop clock (s since 1970)"})
            stack.callback(s.events.close)

            if s.vicon is not None:
                stack.enter_context(s.vicon.record(s.run / "vicon.csv"))
            fast, slow = config.PRESETS["flight"], config.PRESETS["flight_slow"]
            if s.mode != "hardware":           # a simulator's firmware may lack some
                fast, slow = _what_it_can_log(s, fast), _what_it_can_log(s, slow)
                if s.not_logged:
                    s.meta["not_logged"] = s.not_logged
                    _write_meta(s)
            s.log = stack.enter_context(CfLogger(s.cf, fast, path=s.run / "cf.csv"))
            if slow:
                s.slow = stack.enter_context(
                    CfLogger(s.cf, slow, rate_hz=config.SLOW_LOG_RATE_HZ,
                             path=s.run / "cf_slow.csv", quiet=True))
            if s.vicon is not None and bridge:
                s.bridge = stack.enter_context(
                    ViconBridge(s.cf, s.vicon, lost_timeout_s=s.limits.vicon_lost_s))
                settled = s.bridge.wait_converged()
                print("Bridge running: the drone's position estimate "
                      + ("has settled on Vicon." if settled else "has NOT settled on Vicon yet."))
            running = True
            try:
                yield s
            except KeyboardInterrupt:
                s.outcome = "stopped with Ctrl-C"
                print("\nStopped with Ctrl-C.")
            except Exception as e:
                if s.outcome == "completed":
                    s.outcome = f"failed: {type(e).__name__}: {e}"
                raise
            finally:                           # numbers that need the loggers still open
                if s.log is not None:
                    summary = s.log.summary()
                    s.meta["log_lost_pct"] = [round(b["lost_pct"], 3)
                                              for b in summary["blocks"]]
                    s.meta["log_silent_s"] = round(max(b["silent_s"]
                                                       for b in summary["blocks"]), 2)
                if s.vicon is not None and s.run is not None:
                    s.meta["vicon"] = s.vicon.summary()
    except (ViconError, BridgeError, drone_tools.DroneError) as e:
        if running:
            raise
        # Could not get started (no radio, object not tracked, ...): one clear
        # line instead of a page of Python.
        s.outcome = f"not started: {e}"
        raise SystemExit(f"\nNot started: {e}") from None
    finally:
        # Everything is shut down now (bridge stopped, estimator put back).
        if s.run is not None:
            s.meta["outcome"] = s.outcome
            s.meta["stopped"] = datetime.now().isoformat(timespec="seconds")
            if s.bridge is not None:
                s.meta["bridge"] = {"sent": s.bridge.sent, "skipped": s.bridge.skipped,
                                    "jumps": s.bridge.jumps, "lost": s.bridge.lost,
                                    "estimator_restored": s.bridge.estimator_restored}
            _write_meta(s)
            _print_summary(s)


def _write_meta(s):
    (s.run / "run.json").write_text(json.dumps(s.meta, indent=2, default=str) + "\n")


def _print_summary(s):
    print(f"\n=== Run finished: {s.outcome} ===")
    lost = ", ".join(f"{p:.2f} %" for p in s.meta.get("log_lost_pct", []))
    print(f"  drone log packets lost per block: {lost}")
    if s.meta.get("log_silent_s", 0.0) > 0.5:
        print(f"  !! nothing arrived from the drone in the last {s.meta['log_silent_s']:.1f} s "
              "(radio link lost?)")
    if "vicon" in s.meta:
        v = s.meta["vicon"]
        print(f"  Vicon: {v['invalid']} of {v['frames']} frames not tracked, longest gap "
              f"{1000 * v['longest_gap_s']:.0f} ms"
              + ("" if v.get("tracked_at_end", True) else "; NOT tracked at the end"))
        if v.get("not_recorded"):
            print(f"  !! {v['not_recorded']} Vicon frames could not be written to the "
                  "recording (disk full?)")
    if s.bridge is not None and s.bridge.estimator_restored is False:
        print("  !! the estimator could not be restored: power-cycle the drone")
    print(f"  saved in {s.run}")
    print(f"  next:  python {_analyse_hint(s)} \"{s.run}\"")


def _analyse_hint(s):
    return f"experiments/{s.experiment}/analyse.py"


def plan_only(args, sequence, limits=None):
    """For --plan: print what sequence(flight) would do and connect to nothing.
    Returns True if the plan is allowed."""
    limits = limits or Limits()
    simulated = args.dry_run or args.crazysim
    room = arena.SIM_ARENA if simulated else arena.ARENA
    if room.box is None:
        print("No flight box is set in windmap_hw/arena.py yet, so the plan cannot be "
              "checked against it.\nShowing it against the simulated arena's box instead.")
        room = arena.SIM_ARENA
    spot = room.takeoff_spot or (0.0, 0.0)
    scale = 0.2 if args.quick else 1.0
    try:
        plan = flight_tools.preview(sequence, room.box, limits,
                                    start=((spot[0], spot[1], 0.03), 0.0), time_scale=scale)
    except flight_tools.PlanError as e:
        print(f"PLAN NOT ALLOWED: {e}")
        return False
    print(f"Plan, starting from ({spot[0]:g}, {spot[1]:g}) facing 0 deg, in the box "
          f"x {room.box.x}, y {room.box.y}:")
    print("\n".join(plan.describe()))
    return True
