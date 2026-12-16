"""Run folders, the CSV file format, and loading a recorded run for analysis.

A run folder holds:
    cf.csv        the drone's log (100 Hz)          cf_slow.csv   slow values (10 Hz)
    vicon.csv     every Vicon frame                 events.csv    what the script did, and when
    run.json      who, what, which battery ...      notes.txt     free text

File format (cf.csv, cf_slow.csv, vicon.csv, events.csv):

    # key: value          <- metadata, written when recording starts
    # ...
    t_host,tick_ms,...    <- column names
    1797.1,5000,...       <- one row per packet / frame, never resampled
    # key: value          <- summary, written when recording stops

`pandas.read_csv(path, comment="#")` reads it directly.
"""
import csv
import json
import os
import re
import threading
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version   # reads installed versions
from pathlib import Path

from . import config


def software():
    """Which versions of this package and of cflib made a recording."""
    def of(name):
        try:
            return version(name)
        except PackageNotFoundError:      # run straight from a clone, not pip-installed
            return "(not installed)"
    return f"windmap_hw {of('windmap-hw')}, cflib {of('cflib')}"


def new_run(label, notes="", data_dir=None, dry_run=False):
    """Create data/<date>/<time>_<label>/ and return its Path.

    The notes go into notes.txt in that folder; every CSV written there copies
    them into its header. Add observations to notes.txt afterwards if you like.
    Dry runs go to data/_dry_run/ and are marked as simulated in the notes.
    """
    now = datetime.now()
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "run"
    root = Path(data_dir or config.DATA_DIR)
    if dry_run:
        root = root / "_dry_run"
        notes = f"[DRY RUN: simulated data, not from hardware] {notes}"
    day = root / now.strftime("%Y-%m-%d")
    folder = day / f"{now.strftime('%H%M%S')}_{safe}"
    n = 1
    while folder.exists():                 # two runs in the same second
        n += 1
        folder = day / f"{now.strftime('%H%M%S')}_{safe}_{n}"
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text(notes.strip() + "\n")
    return folder


def notes_for(csv_path):
    """Notes of the run a CSV belongs to (contents of the sibling notes.txt)."""
    f = Path(csv_path).parent / "notes.txt"
    return f.read_text().strip() if f.exists() else ""


def _one_line(value):
    return str(value).replace("\r", "").replace("\n", " | ")


class CsvLog:
    """A CSV file with '# key: value' lines above the header and below the data.

    write() may be called from any thread. Data reaches the disk at least once
    a second, so a crash loses at most the last second.
    """

    def __init__(self, path, columns, meta):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = 0
        self._lock = threading.Lock()
        self._f = open(self.path, "w", newline="")
        for key, value in meta.items():
            self._f.write(f"# {key}: {_one_line(value)}\n")
        self._w = csv.writer(self._f)
        self._w.writerow(columns)
        self._f.flush()
        self._last_flush = time.time()

    def write(self, row):
        with self._lock:
            if self._f is None:            # a late packet after close()
                return
            self._w.writerow(row)
            self.rows += 1
            now = time.time()
            if now - self._last_flush > 1.0:
                self._f.flush()
                self._last_flush = now

    def close(self, footer=None):
        with self._lock:
            if self._f is None:
                return
            for key, value in (footer or {}).items():
                self._f.write(f"# {key}: {_one_line(value)}\n")
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
            self._f = None


class EventLog:
    """What the script did and when: one row per step, with start and end time
    on the laptop clock. The analysis uses it to find, say, the 45 s the drone
    hovered facing 90 degrees, instead of guessing from the data.

        events.add("hold", "heading_90", t0=start, t1=end, yaw_deg=90)

    Without a path the rows are only kept in memory (`.rows`).
    """
    COLUMNS = ["t0", "t1", "kind", "label", "info"]

    def __init__(self, path=None, meta=None):
        self.rows = []
        self._csv = CsvLog(path, self.COLUMNS, meta or {}) if path is not None else None

    def add(self, kind, label="", t0=None, t1=None, **info):
        t0 = time.time() if t0 is None else t0
        t1 = t0 if t1 is None else t1
        self.rows.append({"t0": t0, "t1": t1, "kind": kind, "label": label, "info": info})
        if self._csv is not None:
            self._csv.write([f"{t0:.4f}", f"{t1:.4f}", kind, label,
                             json.dumps(info, default=str)])

    def close(self):
        if self._csv is not None:
            self._csv.close()


# ---------------------------------------------------------------------------
# Loading (analysis side; needs numpy and pandas, recording does not)
# ---------------------------------------------------------------------------

def load_events(path):
    """events.csv as a table; the `info` column becomes a dict per row."""
    import pandas as pd
    events = pd.read_csv(path, comment="#")
    events["label"] = events["label"].fillna("")
    events["info"] = [json.loads(text) if isinstance(text, str) else {}
                      for text in events["info"]]
    return events


def read_meta(path):
    """All '# key: value' lines of a CSV as a dict of strings."""
    meta = {}
    with open(path) as f:
        for line in f:
            if line.startswith("# ") and ": " in line:
                key, value = line[2:].rstrip("\n").split(": ", 1)
                meta[key] = value
    return meta


def tick_to_host_time(tick_ms, t_host):
    """Turn the drone's tick into laptop time (seconds, same clock as t_host).

    The tick says exactly when the drone took the sample; t_host says when the
    packet reached the laptop, a few variable milliseconds later. The packets
    with the smallest (t_host - tick) crossed the radio fastest, so a line
    through those minima (one per 5 s, to follow clock drift) gives the offset
    between the two clocks.
    """
    import numpy as np
    tick = np.asarray(tick_ms, dtype=float)
    offset = np.asarray(t_host, dtype=float) - tick / 1000.0
    window = ((tick - tick[0]) // 5000).astype(int)
    ids = np.unique(window)
    mins = np.array([offset[window == i].min() for i in ids])
    centres = np.array([tick[window == i].mean() for i in ids])
    if len(ids) >= 3:
        x0 = centres.mean()
        slope, intercept = np.polyfit(centres - x0, mins, 1)
        return tick / 1000.0 + slope * (tick - x0) + intercept
    return tick / 1000.0 + mins.min()


def load_cf(path, merge=True):
    """Load a drone log.

    merge=False: the raw table, one row per radio packet, blanks for the
    variables that travelled in other packets.
    merge=True: one row per sample of block 0, with every other block joined
    to its nearest tick (blocks tick a few ms apart). Adds column `t`, the
    sample time on the laptop clock, comparable with `t` from load_vicon().
    """
    import pandas as pd
    raw = pd.read_csv(path, comment="#")
    if not merge or raw.empty:
        return raw
    meta = read_meta(path)
    tolerance = max(1, int(float(meta.get("period_ms", 10)) // 2))
    parts = []
    for block, rows in raw.groupby("block"):
        names = meta.get(f"block{block}", "").split()
        if names:
            rows = rows[["t_host", "tick_ms"] + names]
        else:
            rows = rows.drop(columns=["block"]).dropna(axis=1, how="all")
        parts.append(rows.sort_values("tick_ms"))
    merged = parts[0]
    for other in parts[1:]:
        merged = pd.merge_asof(merged, other.drop(columns=["t_host"]),
                               on="tick_ms", direction="nearest",
                               tolerance=tolerance)
    merged = merged.reset_index(drop=True)
    merged.insert(0, "t", tick_to_host_time(merged["tick_ms"], merged["t_host"]))
    return merged


def load_vicon(path, rpy=True):
    """Load a Vicon log. Adds `t` (capture time on the laptop clock) and, if
    rpy, roll/pitch/yaw in degrees from the quaternion (right-handed, ZYX).

    Note the Crazyflie reports stateEstimate.pitch with the OPPOSITE sign.
    """
    import numpy as np
    import pandas as pd
    df = pd.read_csv(path, comment="#")
    df.insert(0, "t", df["t_host"] - df["latency_s"])
    if rpy and not df.empty:
        x, y, z, w = (df[c].to_numpy(dtype=float) for c in ("qx", "qy", "qz", "qw"))
        df["roll"] = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        df["pitch"] = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        df["yaw"] = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return df


def load_run(folder):
    """Everything in a run folder, as a dict: 'cf', 'slow' and 'vicon' tables,
    'events', 'meta' (run.json) and 'notes'.

    Keys are present only for the files that exist.
    """
    folder = Path(folder)
    out = {"notes": notes_for(folder / "x")}
    if (folder / "cf.csv").exists():
        out["cf"] = load_cf(folder / "cf.csv")
    if (folder / "cf_slow.csv").exists():
        out["slow"] = load_cf(folder / "cf_slow.csv")
    if (folder / "vicon.csv").exists():
        out["vicon"] = load_vicon(folder / "vicon.csv")
    if (folder / "events.csv").exists():
        out["events"] = load_events(folder / "events.csv")
    if (folder / "run.json").exists():
        out["meta"] = json.loads((folder / "run.json").read_text())
    return out
