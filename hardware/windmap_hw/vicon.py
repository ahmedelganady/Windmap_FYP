"""Read ONE Vicon object: pose in metres, with timestamps and dropout handling.

    with ViconReader() as vicon:
        vicon.require_object()
        s = vicon.latest()          # s.pos (m), s.quat (qx, qy, qz, qw), s.valid

The Vicon library blocks Python while it waits for each frame, and can hang
if the WiFi drops. So the reading happens in a separate process: the radio
threads talking to the drone are never slowed down, and a stuck reader can be
killed. This process just receives the finished samples through a pipe.

Only the object named in the drone's profile (drones.py) is ever read.
"""
import math
import multiprocessing
import socket
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from . import arena, config, drones
from .recording import CsvLog, notes_for

VICON_COLUMNS = ["t_host", "frame", "latency_s", "valid",
                 "x", "y", "z", "qx", "qy", "qz", "qw"]


class ViconError(RuntimeError):
    pass


@dataclass(frozen=True)
class ViconSample:
    seq: int               # counts every frame since the reader started
    t_host: float          # laptop time the frame arrived (s since 1970)
    frame: int             # Vicon's own frame number
    latency: float         # s between capture and arrival, as Vicon reports it
    valid: bool            # False = object occluded / not tracked in this frame
    pos: tuple = None      # (x, y, z) in metres, Vicon world frame
    quat: tuple = None     # (qx, qy, qz, qw), body -> world
    t_mono: float = None   # arrival on the laptop's steady clock (time.monotonic)

    def age(self):
        """Seconds since this sample arrived. Uses the steady clock, so the
        laptop's date being corrected in mid-flight cannot make an old sample
        look fresh."""
        if self.t_mono is not None:
            return time.monotonic() - self.t_mono
        return time.time() - self.t_host

    @property
    def rpy_deg(self):
        return quat_to_rpy_deg(*self.quat) if self.valid else None


def quat_to_rpy_deg(qx, qy, qz, qw):
    """Roll, pitch, yaw in degrees (right-handed, yaw-pitch-roll order).

    The Crazyflie's stateEstimate.pitch has the OPPOSITE sign to this pitch.
    """
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def parse_pose(translation_mm, quat_wxyz):
    """Vicon's millimetres and (w, x, y, z) -> ((x, y, z) m, (qx, qy, qz, qw)).

    Returns None when the object is not tracked: the library gives None, and
    the underlying SDK can also report occlusion as a position of exactly 0.
    """
    if translation_mm is None or quat_wxyz is None:
        return None
    x, y, z = (float(v) / 1000.0 for v in translation_mm)
    w, qx, qy, qz = (float(v) for v in quat_wxyz)
    if x == 0.0 and y == 0.0 and z == 0.0:
        return None
    norm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    if not all(map(math.isfinite, (x, y, z, norm))) or abs(norm - 1.0) > 0.01:
        return None
    return (x, y, z), (qx / norm, qy / norm, qz / norm, w / norm)


def _worker(address, object_name, conn, stop, fake):
    """Runs in the child process: Vicon frames in, plain tuples out."""
    import signal
    # Ctrl-C, a closed terminal window (SIGHUP) and `kill` reach every process
    # of the program at once. Dealing with them is the parent's job (it lands
    # the drone); this process must go on reading Vicon meanwhile, or that
    # landing would have to be flown without Vicon. The parent stops it.
    for name in ("SIGINT", "SIGHUP", "SIGTERM", "SIGQUIT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    try:
        if fake is None:
            # The real Vicon library. Imported here and nowhere else, so that
            # simulated runs work on a machine that does not have it.
            try:
                import pyvicon_datastream as pv
            except ImportError:
                conn.send(("error", "The Vicon library is not installed on this computer "
                                    "(pip install pyvicon-datastream). Simulated runs "
                                    "(--dry-run) do not need it."))
                return
            client = pv.PyViconDatastream()
        else:
            from .fakes import FakeViconClient, ViconNames as pv
            client = FakeViconClient(ours=object_name, **fake)
        result = client.connect(address)
        if result != pv.Result.Success:
            conn.send(("error", f"Vicon refused the connection ({result.name})"))
            return
        client.enable_segment_data()
        client.set_stream_mode(pv.StreamMode.ServerPush)   # every frame, lowest latency
        client.set_axis_mapping(pv.Direction.Forward, pv.Direction.Left,
                                pv.Direction.Up)           # x forward, y left, z up
        conn.send(("connected",))
        subjects, segment, count = None, None, 0
        while not stop.is_set():
            if client.get_frame() != pv.Result.Success:
                time.sleep(0.002)
                continue
            t_host = time.time()
            if count % 200 == 0:                 # about once a second
                names = [client.get_subject_name(i)
                         for i in range(client.get_subject_count())]
                if names != subjects:
                    subjects = names
                    conn.send(("subjects", names))
                if segment is None and object_name in names:
                    segment = (client.get_subject_root_segment_name(object_name)
                               or object_name)
            count += 1
            pose = None
            if segment is not None:
                pose = parse_pose(
                    client.get_segment_global_translation(object_name, segment),
                    client.get_segment_global_quaternion(object_name, segment))
            conn.send(("sample", t_host, client.get_frame_number(),
                       client.get_latency_total(), pose))
        client.disconnect()
    except (BrokenPipeError, EOFError):
        pass                                     # the parent has gone
    except Exception as e:                       # report, never die silently
        try:
            conn.send(("error", f"{type(e).__name__}: {e}"))
        except Exception:
            pass


class ViconReader:
    """Streams the Vicon object of one drone. `drone` is a profile from
    drones.py or its name (default: the default drone). `fake` (a dict of
    FakeViconClient options) replaces the Vicon PC with a simulated one for
    --dry-run and tests."""

    def __init__(self, drone=None, room=None, fake=None):
        if not isinstance(drone, drones.DroneProfile):
            drone = drones.get(drone)
        if drone.vicon_object not in drones.vicon_objects():
            raise ViconError(f"'{drone.vicon_object}' does not belong to a drone listed "
                             "in drones.py, so it will not be read.")
        self.room = room or arena.ARENA
        self.ip = self.room.vicon_ip
        self.port = self.room.vicon_port
        self.object_name = drone.vicon_object
        self.fake = fake
        self.subjects = []               # every object name Vicon is streaming
        self.frames = 0                  # frames received
        self.invalid = 0                 # frames where our object was not tracked
        self.dropouts = 0                # times tracking was lost
        self.longest_gap_s = 0.0         # longest stretch without a valid sample
        self._latency_sum = 0.0
        self._latest = None
        self._last_valid_t = None
        self._cond = threading.Condition()
        self._listeners = []
        self.listener_errors = 0         # frames a listener (the CSV writer) failed on
        self.listener_error = None       # the last such failure, as text
        self._recent = deque(maxlen=1000)
        self._error = None
        self._connected = threading.Event()
        self._have_subjects = threading.Event()
        self._closing = False
        self._proc = self._thread = self._conn = self._stop = None

    # --- start / stop ------------------------------------------------------
    def start(self, timeout=10.0):
        if self.fake is None:
            if config.hardware_forbidden():
                raise ViconError(f"{config.NO_HARDWARE_ENV} is set: not connecting to the "
                                 "real Vicon. Use --dry-run, or unset it.")
            self._check_reachable()
        else:
            print("[dry-run] simulated Vicon, no network used")
        ctx = multiprocessing.get_context("spawn")
        self._conn, child_end = ctx.Pipe(duplex=False)
        self._stop = ctx.Event()
        self._proc = ctx.Process(
            target=_worker, name="ViconReader", daemon=True,
            args=(f"{self.ip}:{self.port}", self.object_name, child_end,
                  self._stop, self.fake))
        self._proc.start()
        child_end.close()
        self._thread = threading.Thread(target=self._drain, name="ViconDrain",
                                        daemon=True)
        self._thread.start()
        deadline = time.time() + timeout
        while time.time() < deadline and self._error is None:
            if self._have_subjects.is_set():
                return self
            if not self._proc.is_alive():
                break
            time.sleep(0.02)
        error = self._error
        connected = self._connected.is_set()
        exit_code = self._proc.exitcode
        self.stop()
        if error:
            raise ViconError(error)
        if connected:
            raise ViconError(f"Connected to Vicon at {self.ip} but no frames arrived "
                             f"in {timeout:.0f} s. Is the system live (not paused)?")
        if exit_code is not None:
            raise ViconError("The Vicon reader process stopped while starting (exit "
                             f"code {exit_code}); see the message above. Run this from "
                             "a script file, not from pasted or piped code.")
        raise ViconError(f"No answer from Vicon at {self.ip} within {timeout:.0f} s.")

    def stop(self):
        if self._proc is None:
            return
        self._stop.set()
        self._proc.join(timeout=1.0)
        if self._proc.is_alive():        # stuck waiting for a frame: kill it
            self._proc.kill()            # (it ignores the polite signals, see _worker)
            self._proc.join(timeout=1.0)
        self._closing = True
        self._thread.join(timeout=1.0)
        self._conn.close()
        self._proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _check_reachable(self):
        try:
            socket.create_connection((self.ip, self.port), timeout=2.0).close()
        except OSError as e:
            raise ViconError(f"Cannot reach the Vicon PC at {self.ip}:{self.port} "
                             f"({e}). Are you on the arena WiFi?") from None

    # --- receiving ---------------------------------------------------------
    def _drain(self):
        while not self._closing:
            try:
                if not self._conn.poll(0.1):
                    continue
                message = self._conn.recv()
            except (EOFError, OSError):
                return
            self._ingest(message)

    def _ingest(self, message):
        kind = message[0]
        if kind == "sample":
            _, t_host, frame, latency, pose = message
            t_mono = time.monotonic()
            with self._cond:
                was_valid = self._latest is not None and self._latest.valid
                if pose is None:
                    sample = ViconSample(self.frames, t_host, frame, latency, False,
                                         t_mono=t_mono)
                    self.invalid += 1
                    self.dropouts += was_valid
                else:
                    sample = ViconSample(self.frames, t_host, frame, latency, True,
                                         pose[0], pose[1], t_mono)
                    if self._last_valid_t is not None:
                        self.longest_gap_s = max(self.longest_gap_s,
                                                 t_host - self._last_valid_t)
                    self._last_valid_t = t_host
                self.frames += 1
                self._latency_sum += latency
                self._latest = sample
                self._recent.append(t_host)
                self._cond.notify_all()
            for listener in list(self._listeners):
                try:
                    listener(sample)
                except Exception as e:           # e.g. the disk is full: the recording
                    self.listener_errors += 1    # suffers, the stream to the drone must not
                    self.listener_error = f"{type(e).__name__}: {e}"
        elif kind == "subjects":
            self.subjects = list(message[1])
            self._have_subjects.set()
        elif kind == "connected":
            self._connected.set()
        elif kind == "error":
            self._error = message[1]

    # --- using the data ----------------------------------------------------
    def latest(self):
        """The newest sample (check .valid and .age()), or None before the first."""
        return self._latest

    def wait_new(self, after_seq=-1, timeout=0.1):
        """Block until a sample newer than after_seq arrives; None on timeout."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._latest is not None and self._latest.seq > after_seq,
                timeout)
            sample = self._latest
        return sample if sample is not None and sample.seq > after_seq else None

    def require_object(self, timeout=3.0):
        """Raise ViconError unless our object exists and is being tracked now."""
        name = self.object_name
        if name not in self.subjects:
            seen = ", ".join(self.subjects) or "none"
            raise ViconError(
                f"Vicon is not streaming an object named '{name}'. Objects streaming "
                f"now: {seen}. Create and enable '{name}' in Vicon Tracker. "
                "(windmap_hw never reads any other object.)")
        deadline = time.time() + timeout
        while time.time() < deadline:
            sample = self._latest
            if sample is not None and sample.valid and sample.age() < config.VICON_MAX_AGE_S:
                return sample
            time.sleep(0.02)
        raise ViconError(f"'{name}' exists in Vicon but is not being tracked "
                         "(markers hidden or out of the cameras' view).")

    def add_listener(self, function):
        """Call function(sample) for every frame, on the reader's thread."""
        self._listeners.append(function)

    def remove_listener(self, function):
        if function in self._listeners:
            self._listeners.remove(function)

    @property
    def rate_hz(self):
        """Frames received during the last second."""
        cutoff = time.time() - 1.0
        return float(sum(1 for t in self._recent if t > cutoff))

    def summary(self):
        frames = self.frames
        latest = self._latest
        tracked_at_end = latest is not None and latest.valid
        gap = self.longest_gap_s
        if latest is not None and not latest.valid and self._last_valid_t is not None:
            # A loss that never ended is a gap too (it has no end to be measured at).
            gap = max(gap, latest.t_host - self._last_valid_t)
        return {"frames": frames, "invalid": self.invalid, "dropouts": self.dropouts,
                "not_recorded": self.listener_errors,
                "invalid_pct": 100.0 * self.invalid / frames if frames else 0.0,
                "longest_gap_s": gap, "tracked_at_end": tracked_at_end,
                "mean_latency_ms": 1000.0 * self._latency_sum / frames if frames else 0.0}

    @contextmanager
    def record(self, path, notes=None):
        """Write every frame to a CSV while the block runs (invalid ones too,
        with empty pose columns, so dropouts stay visible in the file)."""
        meta = {
            "file": "WindMap Vicon log, one row per Vicon frame",
            "started": datetime.now().isoformat(timespec="seconds"),
            "vicon": f"{self.ip}:{self.port}" if self.fake is None else "simulated",
            "object": self.object_name,
            "units": "x y z in metres (Vicon world, z up); quaternion body->world",
            "columns": ("t_host = laptop time the frame arrived (s since 1970); "
                        "latency_s = capture-to-arrival delay reported by Vicon; "
                        "valid = 0 when the object was not tracked"),
            "notes": notes if notes is not None else notes_for(path),
        }
        log = CsvLog(path, VICON_COLUMNS, meta)
        before = (self.frames, self.invalid, time.time())

        def write(s):
            head = [f"{s.t_host:.6f}", s.frame, f"{s.latency:.6f}"]
            if s.valid:
                log.write(head + [1] + [f"{v:.6f}" for v in s.pos]
                          + [f"{v:.7f}" for v in s.quat])
            else:
                log.write(head + [0] + [""] * 7)

        self.add_listener(write)
        try:
            yield log
        finally:
            self.remove_listener(write)
            frames, invalid = self.frames - before[0], self.invalid - before[1]
            duration = time.time() - before[2]
            log.close({
                "stopped": datetime.now().isoformat(timespec="seconds"),
                "duration_s": f"{duration:.2f}", "rows": log.rows,
                "result": (f"{frames / duration:.1f} Hz, {invalid} frames not tracked "
                           f"({100.0 * invalid / frames if frames else 0:.2f} %)"),
            })
