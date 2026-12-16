# WindMap
Turning ordinary quadrotors into flying wind sensors - estimating wind from the flight data every drone already records, with no added hardware, and combining estimates across a drone swarm into a shared map of the wind field.

## About
Wind affects how a drone flies. It tilts into the wind and works harder to hold position. WindMap uses that effect to measure the wind, with no extra sensors, using only the data a standard quadrotor already records (IMU, GPS, motor commands). The long-term aim is for multiple drones to combine their estimates into a shared map of the wind field.

## Status
Simulation phase. Level 1 (steady hover) and Level 2 (dynamics in RotorPy) are complete; results and assumptions are in each level's notes file.

Hardware work has started. `hardware/` holds the code to log flight data from a Crazyflie, read its position from a Vicon system and fly it under a safety monitor, together with a first set of still-air experiments (no fans): bench and Vicon checks, first flights, a hover baseline, and drafts of the airspeed calibration and its validation. So far all of it has run against a simulated drone and Vicon only, with no flights yet.

## Repository
```
simulations/
├── windmap/          shared code: drag, airframes, estimators, wind and noise models, RotorPy setup
├── tests/            tests for windmap/
├── level1_steady/    steady-hover error analysis (notes: error_parameters.md)
└── level2_dynamic/   dynamic simulation in RotorPy (notes: level2_parameters.md)

hardware/
├── windmap_hw/       shared code: drone profiles, arena, connection, CSV logger, Vicon reader and bridge,
│                     flight steps, safety monitor, simulated drone, analysis tools
├── experiments/      still-air experiments E1 to E7, one folder each with run.py and analyse.py (E6, E7 are drafts)
├── calibration/      values measured by one experiment and used by later ones, one file per drone
├── tests/            tests for windmap_hw/ and the experiments, run against a simulated drone and Vicon
└── scripts/          arena checks: list log variables, desk log, print Vicon pose, bridge test;
                      and a check of what a CrazySim simulator's firmware offers (notes: README.md)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
cd simulations
pip install -e ".[level2]" pytest
python -m pytest
python -m level1_steady.errors_vs_wind_fig1
python -m level2_dynamic.step_response_fig5
```

Run scripts from `simulations/`. Figures are saved to each level's `figures/` folder.

For the hardware code, in the same environment (Python 3.11 or newer):

```bash
cd hardware
pip install -e ".[vicon]" pytest     # on a machine with no Vicon: pip install -e . pytest
python -m pytest
python scripts/02_desk_log.py --dry-run --seconds 5
python experiments/e04_first_flights/run.py --step hover --dry-run
python experiments/e04_first_flights/analyse.py --dry-run
```

Run scripts from `hardware/`. `--dry-run` uses a simulated drone and Vicon; without it the scripts need a Crazyradio and the Vicon network. Logs are saved to `hardware/data/`. The experiments, the safety rules and what each option does are described in `hardware/README.md`.

## Licence
All rights reserved. No licence is granted at this stage; contact the author for permission to use or adapt this code.