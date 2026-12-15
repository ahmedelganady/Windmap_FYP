# windmap_hw — talking to the drone and to Vicon

Connects to the Crazyflie, logs its onboard variables to CSV, reads one Vicon
object, and feeds that object's position to the drone. **Nothing here arms the
drone or sends a flight command.**

## Setup (once)

```bash
~/.venvs/windmap/bin/pip install -e hardware --no-deps
```

Everything you might need to change is in `windmap_hw/config.py`: the drone
URI, the Vicon IP, the Vicon object name, rates, timeouts and the lists of
variables to log (`PRESETS`).

## The four arena scripts

Run from the `hardware/` folder with the venv active. Add `--dry-run` to any
of them to use a simulated drone and Vicon (no radio, no network).

| Command | What it does |
|---|---|
| `python scripts/01_list_log_vars.py` | Lists every variable the drone can log, checks the presets exist. `--grep rpm` filters, `--params` adds parameters. |
| `python scripts/02_desk_log.py` | Logs the `wind` preset at 100 Hz for 60 s to a CSV. `--seconds`, `--rate`, `--preset`, `--label`, `--notes`. |
| `python scripts/03_print_vicon.py` | Lists the objects Vicon is streaming and prints the pose of ours. `--record` saves a CSV. |
| `python scripts/04_bridge_test.py` | Sends Vicon position to the drone and compares the drone's estimate with Vicon while you carry it. `--full-pose` also sends orientation. |

Tests: `python -m pytest tests` (about 30 s, no hardware).

## Writing an experiment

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
`notes.txt` (edit it afterwards to add observations). Dry runs go to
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
| `motor.m1_rpm` … `m4_rpm` | rpm | 65535 means "no reading". Scaling still to be confirmed on the drone. |
| `motor.m1` … `m4`, `stabilizer.thrust` | 0–65535 | motor command, not a speed |
| `pm.vbat` | V | |
| `supervisor.info` | bit field | bit 0 can be armed, 1 armed, 3 can fly, 4 flying, 5 tumbled, 6 locked, 7 crashed |
| Vicon `x y z` | m | Vicon world frame, z up |
| Vicon `qx qy qz qw` | – | body to world; `roll pitch yaw` from `load_vicon` are right-handed |

Drone body axes: x forward, y left, z up.

## Limits worth knowing

- A log block holds 26 bytes, so the `wind` preset needs 3 blocks. 3 blocks at
  100 Hz is 300 packets/s, about what the radio carries reliably. More
  variables means a lower rate; the logger warns, and reports loss per block.
- Rates come in 10 ms steps: 100, 50, 33.3, 25, 20 Hz …
- The bridge sends only fresh, tracked samples. No valid sample for 0.5 s
  stops it for good, sets `bridge.lost` and calls `on_lost` if you gave one.
- Only the object named `config.VICON_OBJECT` is ever read. If it is missing
  the reader stops with an error listing what is visible.
- Position only (the default) starts the filter at the Vicon position and
  heading, then heading relies on the drone's gyro. `full_pose=True` keeps
  correcting heading from Vicon.
- In `--dry-run` the simulated drone follows position but does not rotate,
  so its roll/pitch/yaw columns will not match the simulated Vicon's.

## If something fails

| Message | Usual cause |
|---|---|
| `No Crazyradio dongle found` | Dongle unplugged, or cfclient is open (only one program can use it). |
| `No reply from the drone` | Drone off, another program connected, or wrong URI in `config.py`. |
| `Cannot reach the Vicon PC` | Laptop not on the arena WiFi. |
| `Vicon is not streaming an object named ...` | Object not created, not enabled, or spelled differently in Tracker. |
| `... exists in Vicon but is not being tracked` | Markers hidden or outside the cameras' view. |
| `LOSING PACKETS` in a result | Radio interference: move the dongle closer, lower `--rate`, or change radio channel. |
