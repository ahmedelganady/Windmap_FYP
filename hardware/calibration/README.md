# Saved values

One file per drone (`<drone>.json`), written by an experiment's analysis when
you run it with `--save`. Each value is kept with the run and date it came
from, and later experiments read it from here (the warm-up time, the Vicon
time offset, the drag fit...). `windmap_hw/handoff.py` reads and writes it.

Each saved run also records its battery, its hat fit, and whether it was
saved with `--force` although a check had not passed. A value that could not
be worked out is never saved.

Simulated values never come here. Dry runs save to
`data/_dry_run/calibration/<drone>.json` and CrazySim runs to
`<drone>_crazysim.json` in the same folder, so the real drone and the two
simulators never read each other's numbers.
