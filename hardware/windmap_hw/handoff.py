"""Values one experiment measures and later experiments need.

    handoff.show(values)                                     # every analysis prints this
    handoff.save(drone_name, "e01_bench", values, meta)      # only with --save
    handoff.get(drone_name, "e01.warmup_s", default=120.0)   # a later script reads it

They are kept in one small text file per drone, hardware/calibration/<drone>.json,
which is tracked in git so you can see how the numbers changed over time.

    "values"   the latest value of everything, each with the run it came from
    "history"  one entry per saved run, with its battery, hat fit and date, so
               that repeatability across batteries and days can be looked at

Results of simulated runs never go into that file. They are written under
hardware/data/_dry_run/calibration/ instead: <drone>.json for our own simulator
(--dry-run) and <drone>_crazysim.json for CrazySim, so that the real drone and
the two simulators never read each other's numbers.
"""
import json
import math
from datetime import datetime

from . import config


def file_for(drone_name, simulated=False):
    """The file for one drone. `simulated` is False for the real drone, True
    for our own simulator, or "crazysim"."""
    if not simulated:
        return config.CALIBRATION_DIR / f"{drone_name}.json"
    name = f"{drone_name}_crazysim.json" if simulated == "crazysim" else f"{drone_name}.json"
    return config.DATA_DIR / "_dry_run" / "calibration" / name


def load(drone_name, simulated=False):
    path = file_for(drone_name, simulated)
    if not path.exists():
        return {"drone": drone_name, "values": {}, "history": []}
    return json.loads(path.read_text())


def get(drone_name, key, default=None, simulated=False):
    """The latest saved value called `key` (e.g. "e01.warmup_s"), or `default`."""
    entry = load(drone_name, simulated)["values"].get(key)
    return default if entry is None else entry["value"]


def about(drone_name, key, simulated=False):
    """Where a saved value came from: {"run", "date", "hat_fit", ...}, or {}."""
    entry = load(drone_name, simulated)["values"].get(key) or {}
    return {k: v for k, v in entry.items() if k not in ("value", "unit", "used_by")}


def last_saved(drone_name, experiment, simulated=False):
    """The newest saved run of one experiment: {"run", "date", "hat_fit",
    "forced", ...}, or None if none was ever saved."""
    runs = history(drone_name, experiment, simulated)
    return runs[-1] if runs else None


def not_numbers(values):
    """The keys of `values` whose value is NaN or infinite (or a list holding one)."""
    def bad(value):
        if isinstance(value, (list, tuple)):
            return any(bad(v) for v in value)
        return isinstance(value, float) and not math.isfinite(value)
    return [key for key, (value, _, _) in values.items() if bad(value)]


def show(values, title="Values for later experiments"):
    """Print a block of values. `values` is {key: (value, unit, used by)}."""
    print(f"\n=== {title} ===")
    for key, (value, unit, used_by) in values.items():
        if isinstance(value, (list, tuple)):
            text = "[" + ", ".join(_number(v) for v in value) + "]"
        else:
            text = _number(value)
        print(f"  {key:30s} {text:>24s} {unit:8s} -> {used_by}")


def _number(value):
    """A number as short text: 15996, 0.0072, -0.518."""
    if not isinstance(value, float):
        return str(value)
    if not math.isfinite(value):
        return "no value"
    text = f"{value:.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    return "0" if float(text) == 0 else text          # never "-0"


def save(drone_name, experiment, values, meta, simulated=False, forced=False):
    """Write `values` ({key: (value, unit, used by)}) into the drone's file.

    `meta` is the run's run.json (for the run name, date, battery and hat fit).
    `forced` marks values saved although a check had not passed.
    Saving the same run again replaces its earlier entry in the history.
    Returns the path written.
    """
    bad = not_numbers(values)
    if bad:
        raise ValueError(f"Not saving values that are not numbers: {', '.join(bad)}")
    path = file_for(drone_name, simulated)
    data = load(drone_name, simulated)
    stamp = {"run": meta.get("run", ""), "date": meta.get("started", "")[:10],
             "hat_fit": meta.get("hat_fit", ""),
             "saved": datetime.now().isoformat(timespec="seconds")}
    if forced:
        stamp["forced"] = True
    plain = {}
    for key, (value, unit, used_by) in values.items():
        plain[key] = value
        data["values"][key] = {"value": value, "unit": unit, "used_by": used_by, **stamp}
    if stamp["run"]:
        data["history"] = [h for h in data["history"]
                           if (h["experiment"], h.get("run")) != (experiment, stamp["run"])]
    data["history"].append({"experiment": experiment, **stamp,
                            "battery": meta.get("battery", ""),
                            "notes": meta.get("notes", ""), "values": plain})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def history(drone_name, experiment, simulated=False):
    """Every saved run of one experiment, oldest first."""
    return [h for h in load(drone_name, simulated)["history"]
            if h["experiment"] == experiment]
