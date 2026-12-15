# WindMap
Turning ordinary quadrotors into flying wind sensors - estimating wind from the flight data every drone already records, with no added hardware, and combining estimates across a drone swarm into a shared map of the wind field.

## About
Wind affects how a drone flies. It tilts into the wind and works harder to hold position. WindMap uses that effect to measure the wind, with no extra sensors, using only the data a standard quadrotor already records (IMU, GPS, motor commands). The long-term aim is for multiple drones to combine their estimates into a shared map of the wind field.

## Status
Simulation phase. Level 1 (steady hover) and Level 2 (dynamics in RotorPy) are complete; results and assumptions are in each level's notes file.

Hardware work has started. The code to log flight data from a Crazyflie and read its position from a Vicon system is in `hardware/`; so far it is tested against a simulated drone and Vicon only, with no flights yet.

## Repository
```
simulations/
├── windmap/          shared code: drag, airframes, estimators, wind and noise models, RotorPy setup
├── tests/            tests for windmap/
├── level1_steady/    steady-hover error analysis (notes: error_parameters.md)
└── level2_dynamic/   dynamic simulation in RotorPy (notes: level2_parameters.md)

hardware/
├── windmap_hw/       shared code: drone connection, CSV logger, Vicon reader, Vicon-to-drone bridge
├── tests/            tests for windmap_hw/, run against a simulated drone and Vicon
└── scripts/          arena checks: list log variables, desk log, print Vicon pose, bridge test (notes: README.md)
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

For the hardware code, in the same environment:

```bash
cd hardware
pip install -e ".[analysis]" pytest
python -m pytest
python scripts/02_desk_log.py --dry-run --seconds 5
```

Run scripts from `hardware/`. `--dry-run` uses a simulated drone and Vicon; without it the scripts need a Crazyradio and the Vicon network. Logs are saved to `hardware/data/`.

## Licence
All rights reserved. No licence is granted at this stage; contact the author for permission to use or adapt this code.