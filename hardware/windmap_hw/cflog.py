"""Log drone variables over the radio to a CSV file.

    with CfLogger(cf, ["acc.x", "acc.y", "acc.z", "pm.vbat"], rate_hz=100,
                  path=run / "cf.csv"):
        time.sleep(60)

The drone sends variables in "blocks": one radio packet of at most 26 bytes
per sample. This module checks every name against the drone, splits the list
into as few blocks as possible, and writes one CSV row per packet received.
"""
import difflib
import threading
import time
from datetime import datetime

from cflib.crazyflie.log import LogConfig

from . import config, drone
from .recording import CsvLog, notes_for, software

SIZES = {"uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "FP16": 2,
         "uint32_t": 4, "int32_t": 4, "float": 4}
MAX_BLOCK_BYTES = LogConfig.MAX_LEN       # 26
MAX_BLOCKS, MAX_VARIABLES = 16, 128       # cflib / firmware limits
_WRAP = 1 << 24                           # the drone's tick is 24 bits of ms


class LogSetupError(ValueError):
    pass


def toc_types(cf):
    """{name: type} of every variable the connected drone can log."""
    return {f"{group}.{name}": element.ctype
            for group, members in cf.log.toc.toc.items()
            for name, element in members.items()}


def check_names(names, types):
    """Raise LogSetupError naming every variable the drone does not have."""
    repeated = sorted({n for n in names if list(names).count(n) > 1})
    if repeated:
        raise LogSetupError("Listed more than once: " + ", ".join(repeated))
    missing = [n for n in names if n not in types]
    if missing:
        lines = []
        for name in missing:
            close = difflib.get_close_matches(name, types, n=3, cutoff=0.6)
            lines.append(f"  {name}" + (f"   (did you mean {', '.join(close)}?)"
                                        if close else ""))
        raise LogSetupError("Not loggable on this drone:\n" + "\n".join(lines))
    if len(names) > MAX_VARIABLES:
        raise LogSetupError(f"{len(names)} variables; the drone allows {MAX_VARIABLES}")


def pack_blocks(names, types, max_bytes=MAX_BLOCK_BYTES):
    """Split names into blocks of at most max_bytes; returns a list of lists.

    Neighbouring names of the same group (acc.x, acc.y, acc.z) are kept in the
    same block whenever they fit, so they are sampled at the same instant.
    Groups are then placed first-fit, in the order given.
    """
    chunks = []                            # [group, bytes, names]
    for name in names:
        group, size = name.split(".")[0], SIZES[types[name]]
        if chunks and chunks[-1][0] == group and chunks[-1][1] + size <= max_bytes:
            chunks[-1][1] += size
            chunks[-1][2].append(name)
        else:
            chunks.append([group, size, [name]])
    blocks = []                            # [bytes, names]
    for _, size, members in chunks:
        for block in blocks:
            if block[0] + size <= max_bytes:
                block[0] += size
                block[1].extend(members)
                break
        else:
            blocks.append([size, list(members)])
    if len(blocks) > MAX_BLOCKS:
        raise LogSetupError(f"Needs {len(blocks)} blocks; the drone allows {MAX_BLOCKS}")
    return [members for _, members in blocks]


def block_bytes(block, types):
    return sum(SIZES[types[name]] for name in block)


def period_ms_for(rate_hz):
    """The drone's log period comes in 10 ms steps: 100, 50, 33.3, 25 ... Hz."""
    period = int(round(1000.0 / rate_hz / 10.0)) * 10
    if not 10 <= period <= 2540:
        raise LogSetupError(f"{rate_hz} Hz is outside what the radio log can do "
                            "(0.4 to 100 Hz)")
    return period


class CfLogger:
    """Logs `variables` at `rate_hz`. With a `path`, writes a CSV; without one
    it only keeps the newest values in `.latest` (handy for live monitoring).
    """

    def __init__(self, cf, variables, rate_hz=config.LOG_RATE_HZ, path=None,
                 notes=None, quiet=False):
        self.cf = cf
        self.variables = list(variables)
        self.period_ms = period_ms_for(rate_hz)
        self.rate_hz = 1000.0 / self.period_ms
        self.path = path
        self.notes = notes
        self.quiet = quiet
        self.latest = {}                 # newest value of every variable
        self.latest_t = None             # laptop time of the newest packet
        self.latest_tick_ms = None       # drone clock of the newest packet (ms since power-on)
        self.blocks = []
        self.errors = []
        self._configs = []
        self._csv = None
        self._lock = threading.Lock()
        self._raw_last = self._tick_last = None
        self._started = self._stopped = None

    # --- start / stop ------------------------------------------------------
    def start(self):
        types = toc_types(self.cf)
        check_names(self.variables, types)
        self.blocks = pack_blocks(self.variables, types)
        n = len(self.blocks)
        self._count, self._lost = [0] * n, [0] * n
        self._last_tick = [None] * n
        self._first_t, self._last_t = [None] * n, [None] * n
        self._last_mono = [None] * n     # the same, on the steady clock (see age())
        self._column = {name: i for i, name in enumerate(self.variables)}
        self._stats = {name: [0, 0.0, 0.0, float("inf"), float("-inf")]
                       for name in self.variables}
        packets = n * self.rate_hz
        if packets > config.RADIO_BUDGET_PPS and not self.quiet:
            print(f"WARNING: {n} blocks x {self.rate_hz:g} Hz = {packets:g} packets/s, "
                  f"above the ~{config.RADIO_BUDGET_PPS} the radio carries reliably. "
                  "Expect lost samples; log fewer variables or a lower rate.")
        if self.path is not None:
            self._csv = CsvLog(self.path, ["t_host", "tick_ms", "block"] + self.variables,
                               self._header(types))
        for index, names in enumerate(self.blocks):
            block = LogConfig(name=f"wm{index}", period_in_ms=self.period_ms)
            for name in names:
                block.add_variable(name, types[name])
            self.cf.log.add_config(block)            # cflib validates again
            block.windmap_index = index
            block.data_received_cb.add_callback(self._on_data)
            block.error_cb.add_callback(self._on_error)
            self._configs.append(block)
        self._started = time.time()
        for block in self._configs:
            block.start()
        return self

    def stop(self):
        if self._stopped is not None or self._started is None:
            return
        self._stopped = time.time()
        for block in self._configs:
            try:
                block.stop()
                block.delete()
            except Exception:
                pass                                  # link already gone
        if self._csv is not None:
            s = self.summary()
            footer = {"stopped": datetime.now().isoformat(timespec="seconds"),
                      "duration_s": f"{s['duration_s']:.2f}", "rows": s["rows"]}
            for i, b in enumerate(s["blocks"]):
                footer[f"block{i}_result"] = (
                    f"{b['rows']} rows, {b['rate_hz']:.1f} Hz, {b['lost']} lost "
                    f"({b['lost_pct']:.2f} %)")
            if self.errors:
                footer["errors"] = "; ".join(self.errors)
            self._csv.close(footer)

    def __enter__(self):
        self.start()
        if not self.wait_for_data() and not self.quiet:
            print("WARNING: not every log block is delivering data yet.")
        return self

    def __exit__(self, *exc):
        self.stop()

    def wait_for_data(self, timeout=2.0):
        """True once every block has delivered at least one packet."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all(self._count):
                return True
            time.sleep(0.01)
        return all(self._count)

    # --- incoming packets (called on cflib's receive thread) ---------------
    def _on_data(self, raw_tick, data, block):
        t_host = time.time()
        i = block.windmap_index
        with self._lock:
            tick = self._unwrap(raw_tick)
            last = self._last_tick[i]
            if last is not None:
                steps = int(round((tick - last) / self.period_ms))
                if steps > 1:
                    self._lost[i] += steps - 1
            self._last_tick[i] = tick
            self._count[i] += 1
            if self._first_t[i] is None:
                self._first_t[i] = t_host
            self._last_t[i] = t_host
            self._last_mono[i] = time.monotonic()
            self.latest.update(data)
            self.latest_t = t_host
            self.latest_tick_ms = tick
            for name, value in data.items():
                s = self._stats[name]
                s[0] += 1
                s[1] += value
                s[2] += value * value
                s[3] = min(s[3], value)
                s[4] = max(s[4], value)
            if self._csv is not None:
                row = [f"{t_host:.6f}", tick, i] + [""] * len(self.variables)
                for name, value in data.items():
                    row[3 + self._column[name]] = (
                        f"{value:.9g}" if isinstance(value, float) else value)
                self._csv.write(row)

    def _on_error(self, block, message):
        self.errors.append(f"{block.name}: {message}")
        print(f"!! Log block {block.name} was rejected by the drone: {message}")

    def _unwrap(self, raw):
        """24-bit tick -> ever-increasing ms (it wraps every 4.66 hours)."""
        if self._raw_last is None:
            tick = raw
        else:
            delta = (raw - self._raw_last + _WRAP // 2) % _WRAP - _WRAP // 2
            tick = self._tick_last + delta
        self._raw_last, self._tick_last = raw, tick
        return tick

    # --- results -----------------------------------------------------------
    def age(self):
        """Seconds since the STALEST block last arrived; None until every
        block has arrived once. The variables travel in several radio packets
        ("blocks"); if one of them stops, its values in .latest go stale while
        the others carry on, and this is what notices."""
        last = getattr(self, "_last_mono", None)
        if not last or any(t is None for t in last):
            return None
        return time.monotonic() - min(last)

    def summary(self):
        """Rows, achieved rate and lost packets, per block and in total."""
        end = self._stopped or time.time()
        blocks = []
        for i, names in enumerate(self.blocks):
            rows, lost = self._count[i], self._lost[i]
            span = (self._last_t[i] - self._first_t[i]) if rows > 1 else 0.0
            blocks.append({
                "variables": names, "rows": rows, "lost": lost,
                "rate_hz": (rows - 1) / span if span > 0 else 0.0,
                "lost_pct": 100.0 * lost / (rows + lost) if rows + lost else 0.0,
                # How long before the end the last packet came. "Lost" counts
                # gaps between packets, so a link that dies shows up only here.
                "silent_s": max(end - self._last_t[i], 0.0) if rows else end - self._started,
            })
        return {"duration_s": end - self._started, "rows": sum(self._count),
                "lost": sum(self._lost), "blocks": blocks}

    def stats(self):
        """{name: (mean, std, min, max, count)} over everything received."""
        out = {}
        with self._lock:
            for name, (n, total, squares, low, high) in self._stats.items():
                if n:
                    mean = total / n
                    std = max(squares / n - mean * mean, 0.0) ** 0.5
                    out[name] = (mean, std, low, high, n)
        return out

    def _header(self, types):
        meta = {"file": "WindMap drone log, one row per radio packet",
                "started": datetime.now().isoformat(timespec="seconds")}
        meta.update(drone.info(self.cf))
        meta["rate_hz"] = f"{self.rate_hz:g}"
        meta["period_ms"] = self.period_ms
        meta["blocks"] = len(self.blocks)
        for i, names in enumerate(self.blocks):
            meta[f"block{i}"] = " ".join(names)
        meta["types"] = " ".join(f"{n}:{types[n]}" for n in self.variables)
        meta["columns"] = ("t_host = laptop time the packet arrived (s since 1970); "
                           "tick_ms = drone clock when sampled (ms since boot)")
        meta["software"] = software()
        meta["notes"] = self.notes if self.notes is not None else notes_for(self.path)
        return meta
