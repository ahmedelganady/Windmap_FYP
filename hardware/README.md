# windmap_hw — talking to the drone and to Vicon, and flying it

Connects to the Crazyflie, logs its onboard variables to CSV, reads one Vicon
object, feeds that object's position to the drone, and flies the still-air
experiments in `experiments/`. **Only one file, `windmap_hw/flight.py`, arms
the drone or moves it**, and everything it does is watched by the safety
monitor in `windmap_hw/safety.py`. A test fails if a flight command appears
anywhere else.

No flight and no Vicon session has happened yet. Scripts 01 and 02 have run
on the real drone on a desk; everything else has so far run only against a
simulated drone and Vicon.

## Setup (once)

From the top folder of the repository, inside a Python virtual environment:

```bash
pip install -e "hardware[vicon]" pytest    # the arena laptop: drone, Vicon, everything
pip install -e hardware pytest             # no Vicon library: simulated runs, CrazySim, analysis
```

Nothing in the code refers to a folder of one particular computer: recordings
go to `hardware/data/` and saved values to `hardware/calibration/`, both found
from where the code itself sits. (One cache lives outside the repository:
the drone's variable tables, in `.cache/windmap_hw` in your home folder.)

**Python version.** 3.11 or newer. Written on 3.13.1 (Mac). The tests and
the simulated runs also pass on 3.12.13 without the Vicon library installed.
Not tried on anything older.

**Does the top-level `requirements.txt` install on Python 3.12 on Linux?**
Checked against the package index on 2026-12-16 for Python 3.12 on 64-bit ARM
Linux (Ubuntu 22.04's C library), one pin at a time, without installing:

| | |
|---|---|
| Needs Python 3.12 or newer | The `scipy==1.18.1` pin does. `numpy`, `pandas` and `matplotlib` need 3.11. So the file as a whole needs 3.12. |
| Tied to 3.13 or to the Mac | None of the pins. |
| Ready-built for that machine | Every pin **except `pyvicon_datastream==0.2.4`**, which is published as source code only (for every computer, the Mac included) and is compiled during the install. Whether that compile works on ARM Linux is not known. |

So on the Linux machine either remove that one line, or skip the big file and
install only what the hardware code needs there:

```bash
pip install -r hardware/requirements-sim.txt     # cflib, numpy, pandas, pytest (same versions)
pip install -e hardware --no-deps
```

What this check does not show: that the pins install *together* on Linux
(they were resolved together on the Mac only), and whether the graphical
ones (`cfclient`, `PyQt6`, `vispy`) run in a virtual machine. Neither is
needed for the hardware code.

Where the settings live:

| File | What it holds |
|---|---|
| `windmap_hw/drones.py` | One profile per drone: name, type, version, mass, radio URI, Vicon object, configuration (guards, hat, propellers, battery), and a link to a simulation airframe. Standard library only, so the simulations can import it. |
| `windmap_hw/arena.py` | The room: Vicon address, **the flight box** and the take-off spot. |
| `windmap_hw/safety.py` | Every safety limit, in one `Limits` block. |
| `windmap_hw/config.py` | The rest: rates, timeouts, folders, and the lists of variables to log (`PRESETS`). |

Adding a drone is one new `DroneProfile` in `drones.py`, added to the `DRONES`
list just below it; `--drone NAME` then selects it. This package only ever
reads Vicon objects named in a profile.

## The four arena scripts

Run from the `hardware/` folder with the venv active. Add `--dry-run` to any
of them to use a simulated drone and Vicon (no radio, no network).

| Command | What it does |
|---|---|
| `python scripts/01_list_log_vars.py` | Lists every variable the drone can log, checks the presets exist. `--grep rpm` filters, `--params` adds parameters. |
| `python scripts/02_desk_log.py` | Logs the `wind` preset at 100 Hz for 60 s to a CSV. `--seconds`, `--rate`, `--preset`, `--label`, `--notes`. |
| `python scripts/03_print_vicon.py` | Lists the objects Vicon is streaming and prints the pose of ours. `--record` saves a CSV. |
| `python scripts/04_bridge_test.py` | Sends Vicon position to the drone and compares the drone's estimate with Vicon while you carry it. `--full-pose` also sends orientation. |

Tests: `python -m pytest tests` (about 18 minutes, no hardware; most of that
is the files that fly the simulated drone in real time: `test_flight.py`,
`test_flight_endings.py`, `test_e4_checks.py` and `test_experiments.py`).

One more, for the CrazySim simulator only: `python scripts/05_check_crazysim.py`
(see "CrazySim" below).

## The experiments

Still air only, no fans. Each has its own folder in `experiments/` holding
`run.py` (does it) and `analyse.py` (checks it). Every script opens with the
same five parts: what it is for, how it runs, what it records, what to expect,
and warning signs. Read that header before running one.

| | Folder | Flies? | What it answers |
|---|---|---|---|
| E1 | `e01_bench` | no, motors off | Warm-up time, gyro bias, sensor noise at rest, the drone's own tilt offset |
| E2 | `e02_vicon_agreement` | no, carried | Do drone and Vicon agree on axes, position, heading, tilt and timing? Does the bridge work? |
| E3 | `e03_tracking_volume` | no, carried | Where does Vicon track reliably? Prints the flight box to type into `arena.py` |
| E4 | `e04_first_flights` | yes | A ladder of ten small steps (one optional): is flying safe, and does every way of stopping work? |
| E5 | `e05_hover_baseline` | yes | Tilt offsets and noise in flight, whether the air is still, hover motor speed against weight, effect of height |
| E6 | `e06_speed_passes` | **draft** | The response to airspeed: drag per body axis, four ways |
| E7 | `e07_validation` | **draft** | How well that calibration predicts airspeed on a different flight |

E6 and E7 are drafts: their design numbers are placeholders until E1 to E5
have given real ones. They fly in simulation and refuse a real drone.

### Running one

```bash
python experiments/e05_hover_baseline/run.py --plan              # print the flight, connect to nothing
python experiments/e05_hover_baseline/run.py --dry-run           # simulated drone and Vicon
python experiments/e05_hover_baseline/run.py --battery B2 --hat-fit fit3   # the real thing
python experiments/e05_hover_baseline/analyse.py --save          # check the newest run, keep its values
```

| Option | Meaning |
|---|---|
| `--dry-run` | Simulated drone and Vicon (`windmap_hw/sim.py`). Tests the logic, the safety reactions and the analysis. It is not a physics check: the simulated drone is built from made-up numbers. |
| `--crazysim` | Real firmware in the CrazySim simulator. No Vicon there, so Vicon checks are off. Not tried yet: see "CrazySim" below. |
| `--like-crazysim`, `--sim-without rpm` | Dry run only: rehearse `--crazysim` in our own simulator (no Vicon, the drone knows its own position), and pretend the firmware cannot log some variables. |
| `--plan` | Flying scripts only: print every step, its time and where it goes, check it fits the flight box and one battery. |
| `--battery`, `--hat-fit`, `--notes` | Stored with the run, so results can be compared across batteries, days and hat refits. Change `--hat-fit` each time the hat comes off. |
| `--drone NAME`, `--label NAME` | Another drone profile; another name for the run folder. |
| `--quick` | Dry run only: holds and recordings shortened to a fifth. |
| `--fault NAME[@SECONDS]` | Dry run only: make something go wrong, e.g. `vicon_dropout@6`, `low_battery`, `flyaway`, `tumble`, `radio_loss`. |
| `--keys up,up,w,land` | Dry run only: play key presses (for the jog step). |

Every analysis prints `[PASS]` / `[CHECK]` lines against starting limits, then
a block of **values for later experiments**. `--save` writes those to
`calibration/<drone>.json` (refused if a check failed, unless `--force`).
Later scripts read them: the pre-flight warm-up wait comes from E1, the
Vicon time offset from E2, E6's drag fit goes to E7. The flight box is the
exception: E3 prints it and you type it into `arena.py`, because it is a
safety limit.

## CrazySim

CrazySim runs the real firmware on a PC, here in an Ubuntu virtual machine.
**Nothing below has been run against it yet.** What is known comes from our
own simulator and from reading the radio library.

```bash
pip install -r hardware/requirements-sim.txt && pip install -e hardware --no-deps
cd hardware
python -m pytest tests                                  # all simulated; one Vicon-library test is skipped
python scripts/05_check_crazysim.py                     # with CrazySim running: what does its firmware offer?
python experiments/e04_first_flights/run.py --step ground_kill --crazysim
python experiments/e04_first_flights/analyse.py --dry-run     # simulated runs, CrazySim's included
```

`05_check_crazysim.py` connects, sends nothing that arms or moves anything,
and lists which of the variables the flight scripts log exist in that
firmware (`supervisor.info` and the four motor speeds first), what each
missing one costs, and which command set the library will use.

How the scripts cope with a firmware that lacks variables:

| Missing | What happens |
|---|---|
| One the safety monitor needs (`config.FLIGHT_ESSENTIAL`: attitude, position estimate, `supervisor.info`) | The flight is refused before anything is sent, with one sentence saying which. |
| Motor speeds | Left out of the recording and named on the screen and in `run.json`. The analysis reads "motors off" from the motor commands, skips the thrust-against-weight check, and takes the rotor speed as its hover value in the drag fit. |
| Anything else | Left out and named. An analysis that needs it says so. |

What `--crazysim` can and cannot show:

- **Can:** arming, the motor cut and the dead-man switch on real firmware;
  take-off, moves and landing through the real onboard commander; every key
  and Ctrl-C; the whole of a script from start to saved recording.
- **Cannot:** anything about Vicon. There is none, so the Vicon bridge, lost
  or wrong Vicon, and "is Vicon looking at the drone" are not exercised, and
  E2 and E3 do not apply. The analysis uses the drone's own position in place
  of Vicon and says so: lines that compare the two then prove nothing.
- Values saved from CrazySim runs go to their own file
  (`data/_dry_run/calibration/<drone>_crazysim.json`). They never unlock or
  change anything for the real drone.

Not known until tried: whether CrazySim wants its own copy of the radio
library (the stock one has a UDP driver and this code uses that); whether its
firmware is new enough for the arming and dead-man commands (the check script
prints the protocol version: under 12 the library falls back to older
commands); whether it has a battery or motor speeds at all.

## Safety

The firmware does not look after the drone by itself: with onboard trajectory
commands it keeps flying if the laptop or radio dies, never lands on a low
battery, and does not notice Vicon going away. So the script does all of it,
in five layers.

1. **Firmware**: the drone must be armed; a tumble cuts the motors.
2. **Dead-man switch**: from just before arming, the script tells the drone
   "I am alive" ten times a second. If the script, laptop or radio dies, the
   drone cuts its motors about 1 s later. Once started this cannot be
   switched off, so **the drone is locked when a run ends and needs a
   power-cycle before the next one**.
   It is tied to the safety monitor: if the monitor itself hangs, the "I am
   alive" messages stop too, and the drone refuses to arm until one has gone out.
3. **Safety monitor**: its own thread, about 50 looks a second, the table below.
4. **Pre-flight checks**: the script refuses to arm unless all pass, and
   looks once more just before arming.
5. **Checklist**: printed before arming; you type `fly` to go on.

Two actions exist. **LAND**: the drone flies itself straight down and switches
off. **KILL**: motors off at once; the drone drops.

Three rules the code keeps to:

- **Act first, report afterwards.** The command goes to the drone before
  anything is printed or written, and the threads that act never print
  (a separate one does), so a stuck terminal or a full disk cannot hold up a
  landing.
- **One gate for every command.** Once the monitor has acted, nothing else
  reaches the drone: a late "go there" cannot undo a landing.
- **The same event means different things at different moments:**

| Moment | A key, or any row of the table below |
|---|---|
| On the floor, not armed | Nothing is sent; the run cannot start afterwards |
| Armed, still on the floor | KILL (there is nothing to land) |
| Flying | As the table says |
| Landing | Only KILL rows act. Motors are cut a fixed time after the descent should have ended, also after a normal landing |

| What happens | Action |
|---|---|
| Any key (in jog mode: any key that is not a jog key). Ctrl-S, Ctrl-Z, Ctrl-V, Ctrl-O, Ctrl-T and Ctrl-\ count as keys | LAND |
| `k`, or Ctrl-C twice | KILL |
| Ctrl-C once, the terminal window being closed, or the program being told to stop (`kill`) | LAND |
| No Vicon position sent to the drone for 0.3 s | LAND, on the drone's own estimate |
| A Vicon position that is not where the drone could be (see "the jump test" below); or that Vicon reports as more than 100 ms old; or a repeated frame | not sent; counts as missing |
| Drone's position estimate more than 0.3 m from Vicon, or heading more than 20° | LAND |
| After take-off was commanded, Vicon has seen under a quarter of the climb the drone should have made | KILL: it did not lift off, or Vicon is watching something that is not the drone |
| Later in the flight, Vicon has the drone within 8 cm of the floor for 0.3 s while it is ordered to be 0.2 m up or more | KILL: it has come down, or Vicon is following something that is not the drone (the hat has come off) |
| Vicon has the drone more than 0.5 m (plus 0.5 m per m/s commanded) from where it was told to be, for 0.5 s | LAND, without Vicon |
| Vicon's position not changing at all for 0.3 s (a stuck stream) | LAND, without Vicon |
| Vicon's position jumped, and has not agreed with the drone's own again after 1 s | LAND, without Vicon |
| The drone reports a value that is not a number | LAND |
| The experiment script stuck for 5 s | LAND |
| Outside the flight box | LAND |
| Outside it by 0.5 m, tilt over 45°, or speed over 4 m/s | KILL |
| Battery under 3.5 V for 2 s, or flight longer than 240 s | LAND |
| Nothing heard from the drone for 0.5 s | LAND |
| Drone reports tumbled, crashed or locked | KILL, at once |
| An error in the experiment script | LAND |
| Any landing | motors off 1 s after the descent should have ended, wherever the drone is. If Vicon still sees it more than 10 cm up at that moment, the reason says how high, and the flight is not recorded as completed |

Measured conditions must be seen three looks in a row (about 60 ms), so one
bad sample cannot end a flight: a motor cut needs three looks in a row that
say KILL, a landing three looks in a row with anything wrong. What the drone
itself reports acts at once.

"Without Vicon" means the positions sent to the drone are stopped first, so
that a Vicon that is wrong cannot steer the landing.

The jump test (in `bridge.py`) believes a Vicon position if it is near where
the drone was, or near where it would be by now:

- within 15 cm, plus 1.5 m/s for up to 0.1 s, of the last good position and
  of the oldest good one of the last 0.1 s; or
- within 15 cm, plus 0.5 m/s for the length of the gap, of where the drone
  would be had it carried on as it was moving. This is what lets a pass at
  1 m/s survive a Vicon gap of a quarter of a second.

What the monitor itself believes of Vicon: a drone cannot jump. When Vicon's
position jumps, or returns after more than 0.1 s somewhere other than where
the drone believes it is, the monitor goes by the drone's own estimate, until
Vicon has agreed with that estimate to 0.3 m for half a second. So a few wild
frames outside the flight box do not cut the motors, and a Vicon that jumps
away and stays there gets the drone landed, not dropped. A pause alone (the
laptop stalling for a moment, a WiFi hiccup) is not a reason for doubt as
long as Vicon comes back where the drone believes it is.

Ctrl-C and the other signals are only noted when they arrive; the monitor's
own thread acts on them at its next look (within 20 ms). A signal interrupts
whatever the main program was doing, which may be sending a command; acting
from inside it once undid the landing it had just ordered.

Why a landing ends on a clock: without Vicon the drone cannot be seen to
have landed, so the motors are cut when the descent should be over. If its
own idea of its height reads low, that moment comes with the drone still in
the air, and it drops the rest. Giving it more time was tried and taken out
again: without Vicon the drone drifts sideways faster the longer it flies,
and in the simulator the extra seconds took it out of the flight box. How
far the estimate drifts on this drone is not known. E4's two Vicon drills
(0.5 m, then 1.0 m) measure it, which is why the second one exists; read
their "without Vicon the drone's own position was ..." line before flying
higher.

A safety limit that would switch a protection off (zero, negative, not a
number, or far too large) is refused when the limits are made.

Why the take-off row exists: the drone's own position estimate is steered by
Vicon, so if Vicon is tracking a hat that is lying on a table, the drone
believes it is on that table and nothing on the drone disagrees. What the
drone was *told* to do is the only independent witness. The checklist asks
for the matching hands-on test: after touching the hat, lift the drone 20 cm
and watch `scripts/03_print_vicon.py` follow it.

Pre-flight checks: flight box set; any limit changed from its standard value
is shown; keyboard readable; powered on for at least the warm-up time;
telemetry arriving; battery at least 3.9 V; drone reports it can be armed;
Vicon tracking with no lost frames and under 100 ms old; positions reaching
the drone; the estimate settled, within 3 cm and 5° of Vicon; level and
still; inside the box; on the take-off spot; heading not creeping; and the
whole plan fits the box and the time limit. A real flight needs Vicon, the
bridge and a take-off spot: without them it is refused.

**E2 comes first, for every hat fit.** A real flight is refused unless E2
has been analysed and saved as passed with the same `--hat-fit` label as the
flight. The drone takes its heading from the hat, and its heading estimate is
set from Vicon, so the two always agree before take-off: a hat put back a
quarter turn round shows nowhere until the drone pushes the wrong way at
lift-off. E2 compares the hat with the drone's own sensors while you tilt and
turn it by hand, which does show it. So: new hat fit, new label, new E2.

**E4 comes next, for every experiment.** A real flight of E5, E6 or E7 is
refused until E4's first-flight steps (all but the optional `drill_deadman`)
have been analysed and saved as passed for that drone.

`--skip-ladder-check` overrides both rules; say why in `--notes`. Repeat the
ladder after a firmware update or after changing a safety limit: the passes
say nothing about the new set-up, and the code cannot tell that they are
stale.

For checking code without any risk, set `WINDMAP_NO_HARDWARE=1`: the radio
and the real Vicon then refuse to open, whatever a script asks for. The
tests set it themselves.

All of these numbers are starting values, set before any flight. The
take-off and "where it was told to be" numbers come from how far our own
simulated drone runs behind its orders, so E4's analysis prints how much room
the real drone leaves them. They are in `safety.Limits`, except the jump
test's, which are `ViconBridge` settings, and the 100 ms, which is in
`config.py`. The rows that are pure decisions are tested in
`tests/test_safety.py`; `tests/test_flight.py` and
`tests/test_flight_endings.py` fly the simulated drone into most of them
(lost, jumping, stuck and late Vicon, Vicon watching something else, the hat
coming off in the air, lost radio, low battery, fly-away, heading drift,
tumble, each key, Ctrl-C and the other signals, a script error, a stuck
script, a hung monitor, a landing that ends in the air or is ignored) and check
which commands the drone actually received, when, and how high and how fast
it was when its motors stopped. The flight-time, speed and tilt rows are
tested as decisions only, not in a simulated flight.

### Manual jog

`flight.jog()` (E4's `jog` step) moves the hovering drone from the keyboard.

| Key | Effect |
|---|---|
| Arrow keys | Move the target 10 cm forward / back / left / right |
| `w` / `s` | Move it 10 cm up / down |
| Any other key | Land, and the flight is over: nothing planned after the jog is flown |
| `k`, or Ctrl-C twice | Motors off |

"Forward" is +x in Vicon axes unless `jog_forward_deg` in `arena.py` says
otherwise. A step that would leave the flight box (less 0.3 m) is refused.
Practise with `python experiments/e04_first_flights/run.py --step jog --dry-run`.

## Writing a flying experiment

A flight is a function of `f`. The same function is used to print the plan,
to check it against the flight box, and to fly.

```python
"""My experiment: one pass at 0.5 m/s."""
import sys
from windmap_hw import session

def my_flight(f):
    f.takeoff(1.0)
    f.hold(10, "hover")                               # recorded as a step called "hover"
    f.line_to(f.home[0] + 1.0, f.home[1], speed=0.5, label="pass")   # constant speed
    f.hold(2, "pause")                                # let it stop before the next move
    f.move_to(x=f.home[0], y=f.home[1])               # smooth move back
    # landing is automatic

if __name__ == "__main__":
    args = session.parser(__doc__, flying=True).parse_args()
    if args.plan:                                     # --plan: print it, connect to nothing
        sys.exit(0 if session.plan_only(args, my_flight) else 1)
    with session.open_session(args, "my_experiment") as s:
        s.fly(my_flight)
```

Load a run back with `analysis.load(folder)`: drone log, Vicon and the list of
steps, on one clock, with tilt in the `lean` convention described at the top
of `windmap_hw/analysis.py`.

## Writing a logging-only script

Every piece is a `with` block. Leaving the block stops the logging, stops the
bridge, puts the estimator back and closes the radio link, also after an
error or Ctrl-C.

```python
import time
from windmap_hw import CfLogger, ViconBridge, ViconReader, config, connect, new_run

if __name__ == "__main__":          # needed: the Vicon reader starts a process
    run = new_run("hover_fan_50", notes="fan at 50 %, 1.5 m from the drone")
    with connect() as cf, ViconReader() as vicon:
        with vicon.record(run / "vicon.csv"), \
             CfLogger(cf, config.PRESETS["wind"], rate_hz=100, path=run / "cf.csv"), \
             ViconBridge(cf, vicon) as bridge:
            bridge.wait_converged()
            time.sleep(60)          # later: flight commands go here
```

Loading it back:

```python
from windmap_hw import load_run
run = load_run("data/2026-12-15/143000_hover_fan_50")
run["cf"]       # one row per drone sample; column t = laptop time of the sample
run["vicon"]    # one row per Vicon frame;  column t = laptop time of capture
run["notes"]
```

`t` is the same clock in both tables, so `numpy.interp(cf.t, vicon.t, vicon.x)`
lines them up.

## Where data goes

`hardware/data/<date>/<time>_<label>/` holding `cf.csv`, `vicon.csv` and
`notes.txt` (edit it afterwards to add observations). Experiments add
`cf_slow.csv` (slow values at 10 Hz), `events.csv` (every step and every
safety action, with times), `run.json` (drone profile, battery, hat fit,
limits, pre-flight check results, how the run ended) and `params.json` (every
parameter of the drone as it was found). Dry runs go to
`data/_dry_run/` and are marked as simulated. The folder is git-ignored.

Both CSVs start with `# key: value` lines (date, firmware, battery, estimator,
notes, block layout) and end with `#` lines (duration, rows, packet loss).
`pandas.read_csv(path, comment="#")` reads them as they are.

- **`cf.csv`**: one row per radio packet: `t_host` (laptop time of arrival),
  `tick_ms` (drone clock when sampled, ms since boot), `block`, then the
  variables. A row fills only its own block's columns. `load_cf` joins the
  blocks by nearest tick and adds `t`.
- **`vicon.csv`**: one row per Vicon frame: `t_host`, `frame`, `latency_s`,
  `valid`, `x y z`, `qx qy qz qw`. Untracked frames are kept with `valid = 0`
  and empty pose columns, so dropouts stay visible.

## Units and signs

| Quantity | Unit | Note |
|---|---|---|
| `acc.x/y/z` | g | level and still: z = +1 |
| `gyro.x/y/z` | deg/s | |
| `stateEstimate.roll/pitch/yaw` | deg | **pitch has the opposite sign** to the right-handed pitch computed from Vicon |
| `stateEstimate.x/y/z`, `vx/vy/vz` | m, m/s | world frame |
| `motor.m1_rpm` … `m4_rpm` | rpm | 0 with the motors off (seen in the desk logs). The firmware source suggests 65535 for "no reading"; not seen yet. Scaling still to be confirmed on the drone: E5's thrust check does that. |
| `motor.m1` … `m4`, `stabilizer.thrust` | 0–65535 | motor command, not a speed |
| `pm.vbat` | V | |
| `supervisor.info` | bit field | bit 0 can be armed, 1 armed, 3 can fly, 4 flying, 5 tumbled, 6 locked, 7 crashed |
| `lean_x`, `lean_y` (analysis only) | deg | tilt towards the drone's own front / left, the same sign from every source |
| Vicon `x y z` | m | Vicon world frame, z up |
| Vicon `qx qy qz qw` | – | body to world; `roll pitch yaw` from `load_vicon` are right-handed |

Drone body axes: x forward, y left, z up.

## Limits worth knowing

- A log block holds 26 bytes, so the `wind` preset needs 3 blocks. 3 blocks at
  100 Hz is 300 packets/s, about what the radio is said to carry. More
  variables means a lower rate; a logger warns if it alone asks for more, and
  reports loss per block. The experiments run two loggers (320 packets/s
  from the drone) and send about 110/s to it. That load has not been tried
  on the real radio yet: watch the packet-loss line in each analysis.
- Rates come in 10 ms steps: 100, 50, 33.3, 25, 20 Hz …
- The bridge sends only fresh, tracked samples. No valid sample for 0.5 s
  (0.3 s in the experiments, from `safety.Limits`) stops it for good, sets
  `bridge.lost` and calls `on_lost` if you gave one.
- Only the object named in the drone's profile (`drones.py`) is ever read. If it is missing
  the reader stops with an error listing what is visible.
- Position only (the default) starts the filter at the Vicon position and
  heading, then heading relies on the drone's gyro. `full_pose=True` keeps
  correcting heading from Vicon.
- In `--dry-run` the four `scripts/` use a simple simulated drone that
  follows position but does not rotate, so its roll/pitch/yaw columns will
  not match the simulated Vicon's. The experiments use the fuller one in
  `sim.py`, which flies, tilts and has sensor offsets.
- Battery current and power are not logged: this firmware has no reading of
  them for this drone. Motor command and battery voltage are, and motor speed.

## If something fails

| Message | Usual cause |
|---|---|
| `No Crazyradio dongle found` | Dongle unplugged, or cfclient is open (only one program can use it). |
| `No reply from the drone` | Drone off, another program connected, or wrong URI in `drones.py`. |
| `Cannot reach the Vicon PC` | Laptop not on the arena WiFi. |
| `Vicon is not streaming an object named ...` | Object not created, not enabled, or spelled differently in Tracker. |
| `... exists in Vicon but is not being tracked` | Markers hidden or outside the cameras' view. |
| `LOSING PACKETS` in a result | Radio interference: move the dongle closer, lower `--rate`, or change radio channel. |
| `No flight box is set` | Run E3, then type the box it prints into `windmap_hw/arena.py`. |
| Pre-flight `drone state` shows `locked` | The dead-man switch locked it at the end of the last run. Power-cycle, leaving the drone still. |
| Pre-flight `warm-up` fails | Wait: the attitude estimate is still settling after power-on. |
| `The drone stopped sending its log ...` | The radio link is open but no log packet has arrived for 2 s. Start the run again; power-cycle the drone if it repeats. |
| `... steps have not been passed` (E4) | Analyse the earlier ladder steps with `--save` first. |
