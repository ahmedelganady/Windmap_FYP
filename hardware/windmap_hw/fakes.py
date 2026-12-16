"""Stand-ins for the radio and for the Vicon PC, used by --dry-run and the tests.

Only the lowest layer is faked. The fake drone uses cflib's real log classes
and the variable table copied from the real drone (reference/*.txt), so name
checks, packet-size limits and value decoding run exactly as they will on
hardware. Anything that would be a flight command raises immediately.
"""
import enum
import errno
import math
import queue
import random
import struct
import threading
import time
from pathlib import Path

from cflib.crazyflie.log import Log, LogTocElement
from cflib.crazyflie.param import ParamTocElement
from cflib.crazyflie.toc import Toc
from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
from cflib.utils.callbacks import Caller

from . import drones

REFERENCE = Path(__file__).parent / "reference"

# Log-port commands (cflib/crazyflie/log.py)
_CREATE, _APPEND, _DELETE, _START, _STOP, _RESET, _CREATE_V2, _APPEND_V2 = range(8)
_FLIGHT_PORTS = (CRTPPort.COMMANDER, CRTPPort.COMMANDER_GENERIC,
                 CRTPPort.SETPOINT_HL)


def read_reference(filename):
    """Lines of a reference table as lists of fields, comments skipped."""
    lines = (REFERENCE / filename).read_text().splitlines()
    return [ln.split() for ln in lines if ln and not ln.startswith("#")]


def reference_log_types():
    """{name: type} of every loggable variable on the real drone."""
    return {name: ctype for name, ctype in read_reference("log_toc.txt")}


class FlightCommandAttempted(AssertionError):
    pass


class _Forbidden:
    """Stands where cflib has its flight-command objects. Touching it fails."""

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise FlightCommandAttempted(
            f"{self._what}.{name} was used: windmap_hw must not send flight commands")


class _FakePlatform:
    def get_protocol_version(self):
        return 12


class _FakeExtpos:
    def __init__(self, cf):
        self._cf = cf

    def send_extpos(self, x, y, z):
        self._cf._external_position((x, y, z), None)

    def send_extpose(self, x, y, z, qx, qy, qz, qw):
        self._cf._external_position((x, y, z), (qx, qy, qz, qw))


class FakeParam:
    """Parameters with cflib's behaviour: values are strings, a write is
    confirmed a few milliseconds later through an update callback."""

    def __init__(self, cf):
        self._cf = cf
        self.toc = Toc()
        self.values = {}
        self._callbacks = {}
        ptypes = {name: fmt for name, fmt in ParamTocElement.types.values()}
        for ident, (name, ctype, access) in enumerate(read_reference("param_toc.txt")):
            el = ParamTocElement()
            el.ident = ident
            el.group, el.name = name.split(".")
            el.ctype, el.pytype = ctype, ptypes[ctype]
            el.access = (ParamTocElement.RO_ACCESS if access == "ro"
                         else ParamTocElement.RW_ACCESS)
            el.extended = False
            self.toc.add_element(el)
            self.values.setdefault(el.group, {})[el.name] = (
                "0.0" if el.pytype in ("<f", "<d", "<e") else "0")
        self.values["stabilizer"]["estimator"] = "1"       # complementary
        self.values["stabilizer"]["controller"] = "1"
        self.values["firmware"]["revision0"] = str(0xFA4E0000)
        self.values["firmware"]["revision1"] = str(0xD207)
        self.values["locSrv"]["extPosStdDev"] = "0.01"
        self.values["locSrv"]["extQuatStdDev"] = "0.0045"

    def get_value(self, complete_name, timeout=60):
        group, name = complete_name.split(".")
        return self.values[group][name]

    def set_value(self, complete_name, value):
        element = self.toc.get_element_by_complete_name(complete_name)
        if not element:
            raise KeyError(f"{complete_name} not in param TOC")
        if element.access == ParamTocElement.RO_ACCESS:
            raise AttributeError(f"{complete_name} is read-only!")
        number = float(value) if element.pytype in ("<f", "<d", "<e") else int(value)
        # Round-trip through the on-air type, as the real drone's answer does.
        text = str(struct.unpack(element.pytype, struct.pack(element.pytype, number))[0])
        threading.Timer(0.005, self._apply, (complete_name, text)).start()

    def _apply(self, complete_name, text):
        group, name = complete_name.split(".")
        self.values[group][name] = text
        self._cf._param_changed(complete_name, text)
        if complete_name in self._callbacks:
            self._callbacks[complete_name].call(complete_name, text)

    def add_update_callback(self, group=None, name=None, cb=None):
        self._callbacks.setdefault(f"{group}.{name}", Caller()).add_callback(cb)

    def remove_update_callback(self, group, name=None, cb=None):
        key = f"{group}.{name}"
        if cb and key in self._callbacks and cb in self._callbacks[key].callbacks:
            self._callbacks[key].remove_callback(cb)


class FakeCrazyflie:
    """A drone on the desk: motors off, IMU noise, battery slowly draining.

    Its position estimate stays at zero until the Kalman estimator is selected
    and external positions arrive; then it follows them with a short lag.
    """

    def __init__(self, boot_tick_ms=600_000, armed=False, missing=(), drop_every=0):
        self.link = "fake-link"
        self.link_uri = "fake://dry-run"
        self.connection_lost = Caller()
        self.disconnected = Caller()
        self.platform = _FakePlatform()
        self.commander = _Forbidden("cf.commander")
        self.high_level_commander = _Forbidden("cf.high_level_commander")
        self.supervisor = _Forbidden("cf.supervisor")
        self.packets = []            # (port, channel, bytes) of everything sent
        self.extpos_sent = []        # (time, (x, y, z), quaternion or None)
        self.armed = armed
        self.boot_tick_ms = boot_tick_ms
        self.drop_every = drop_every     # lose every Nth log packet (0 = none)
        self._port_callbacks = {}        # port -> functions given every packet from it
        self._blocks = set()             # ids of the log blocks that exist on the "drone"

        toc = Toc()
        for ident, (name, ctype) in enumerate(read_reference("log_toc.txt")):
            if name in missing:
                continue
            el = LogTocElement()
            el.ident = ident
            el.group, el.name = name.split(".")
            el.ctype = ctype
            el.pytype = LogTocElement.get_unpack_string_from_id(
                LogTocElement.get_id_from_cstring(ctype))
            el.access = 0
            toc.add_element(el)
        self.log = Log(self)             # cflib's real log class
        self.log.toc = toc
        self.log._useV2 = True
        self.param = FakeParam(self)
        self.extpos = _FakeExtpos(self)

        self._est = [0.0, 0.0, 0.0]
        self._ext = [0.0, 0.0, 0.0]
        self._running = {}               # block id -> [period_ms, next_tick, sent]
        self._inbox = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FakeCrazyflie",
                                        daemon=True)

    # --- what cflib's classes call on the Crazyflie object -----------------
    def add_port_callback(self, port, cb):
        self._port_callbacks.setdefault(port, []).append(cb)

    def remove_port_callback(self, port, cb):
        if cb in self._port_callbacks.get(port, []):
            self._port_callbacks[port].remove(cb)

    def is_called_by_incoming_handler_thread(self):
        return threading.current_thread() is self._thread

    def send_packet(self, pk, expected_reply=(), resend=False, timeout=0.2):
        if self.link is None:
            return
        data = bytes(pk.data)
        self.packets.append((pk.port, pk.channel, data))
        if pk.port in _FLIGHT_PORTS:
            raise FlightCommandAttempted(f"packet sent on flight port {pk.port}")
        if pk.port == CRTPPort.LOGGING and pk.channel == 1:
            self._inbox.put(data)

    # --- lifecycle ---------------------------------------------------------
    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1)
        self.link = None

    # --- behaviour ---------------------------------------------------------
    def _external_position(self, pos, quat):
        self.extpos_sent.append((time.time(), pos, quat))
        self._ext = list(pos)

    def _param_changed(self, name, text):
        if name == "kalman.resetEstimation" and text == "1":
            self._est = [float(self.param.values["kalman"][k])
                         for k in ("initialX", "initialY", "initialZ")]

    def forget_log_blocks(self):
        """What the real firmware does when it hears no radio packet for 1 s
        (log.c, logRunBlock): it deletes every log block and tells nobody. The
        link stays open, the data just stops."""
        self._running.clear()
        self._blocks.clear()

    def _reply(self, cmd, block_id, status=0):       # 0 = no error
        pk = CRTPPacket()
        pk.set_header(CRTPPort.LOGGING, 1)
        pk.data = bytes([cmd, block_id, status])
        # cflib's real log handler registered itself for this port, like any
        # other listener
        for cb in list(self._port_callbacks.get(CRTPPort.LOGGING, [])):
            cb(pk)

    def _handle_inbox(self, tick):
        while True:
            try:
                data = self._inbox.get_nowait()
            except queue.Empty:
                return
            cmd = data[0]
            if cmd == _RESET:
                self.forget_log_blocks()
                continue
            block_id = data[1]
            if cmd in (_CREATE, _CREATE_V2):
                self._blocks.add(block_id)
                self._reply(cmd, block_id)           # cflib answers with START
            elif cmd == _START:
                period = data[2] * 10
                self._running[block_id] = [period, tick + period, 0]
                self._reply(cmd, block_id)
            elif cmd in (_STOP, _DELETE):
                # like the firmware: "no such block" for one it does not have
                status = 0 if block_id in self._blocks else errno.ENOENT
                self._running.pop(block_id, None)
                if cmd == _DELETE:
                    self._blocks.discard(block_id)
                self._reply(cmd, block_id, status)

    def _signal(self, name, t):
        if name in ("acc.x", "acc.y"):
            return random.gauss(0.0, 0.005)
        if name == "acc.z":
            return 1.0 + random.gauss(0.0, 0.005)
        if name.startswith("gyro.") and len(name) == 6:
            return random.gauss(0.0, 0.3)
        if name in ("stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",
                    "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw"):
            return random.gauss(0.0, 0.05)
        if name == "pm.vbat":
            return 4.10 - 0.0005 * t
        if name == "pm.batteryLevel":
            return 90
        if name == "supervisor.info":
            return 0b01 | (0b10 if self.armed else 0)
        axis = {"x": 0, "y": 1, "z": 2}.get(name[-1].lower())
        if name in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                    "kalman.stateX", "kalman.stateY", "kalman.stateZ"):
            return self._est[axis]
        if name in ("ext_pos.X", "ext_pos.Y", "ext_pos.Z"):
            return self._ext[axis]
        if name.startswith("kalman.varP"):
            return 1e-4
        return 0.0                       # motors off, everything else quiet

    def _emit(self, block, tick, t):
        payload = b""
        for var in block.variables:
            fmt = LogTocElement.get_unpack_string_from_id(var.fetch_as)
            value = self._signal(var.name, t)
            payload += struct.pack(fmt, value if fmt in ("<f", "<e") else int(round(value)))
        block.unpack_log_data(payload, tick & 0xFFFFFF)    # cflib's real decoder

    def _run(self):
        t0 = last = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            t = now - t0
            tick = self.boot_tick_ms + int(t * 1000)
            if self.param.values["stabilizer"]["estimator"] == "2" and self.extpos_sent:
                gain = 1.0 - math.exp(-(now - last) / 0.05)
                self._est = [e + gain * (x - e) for e, x in zip(self._est, self._ext)]
            last = now
            self._handle_inbox(tick)
            for block_id, state in list(self._running.items()):
                period, due, sent = state
                if tick < due:
                    continue
                state[1] = due + period
                state[2] = sent + 1
                block = self.log._find_block(block_id)
                dropped = self.drop_every and state[2] % self.drop_every == 0
                if block is not None and not dropped:
                    self._emit(block, due, t)
            time.sleep(0.0005)


class ViconNames:
    """The few names of the pyvicon_datastream library that vicon.py uses, with
    the library's own values. The simulated Vicon uses these, so that nothing
    simulated needs the real library installed. (It is published as source
    code only, and a machine that runs CrazySim has no Vicon to talk to.)
    A test checks them against the real library wherever that is installed."""

    class Result(enum.Enum):
        Success = 2
        ClientConnectionFailed = 6
        NoFrame = 10

    class StreamMode(enum.Enum):
        ServerPush = 2

    class Direction(enum.Enum):
        Up = 0
        Left = 2
        Forward = 4


class FakeViconClient:
    """Mimics the pyvicon_datastream.PyViconDatastream calls vicon.py makes.

    Streams our object flying a slow circle, plus someone else's object parked
    at (9, 9, 9) m. If code ever reads the wrong object, 9 m shows up at once.

    dropouts:    [(start_s, end_s), ...] during which our object is occluded
    stall_at:    after this many seconds get_frame() never returns (dead WiFi)
    zero_bug:    report occlusion as position (0, 0, 0) instead of None
    pose_source: instead of the circle, report the pose the simulated world in
                 sim.py writes into shared memory (x, y, z in metres, then
                 qw, qx, qy, qz, then 1 if the cameras can see the object)
    """

    OTHER = "Crazyflie_R"

    def __init__(self, rate_hz=200, objects=None, dropouts=(), stall_at=None,
                 zero_bug=False, reachable=True, ours=None, pose_source=None):
        self._pv = ViconNames
        self.rate_hz = rate_hz
        self.ours = ours or drones.get().vicon_object
        if objects is None:              # ours (whatever its profile names it) and two others
            objects = (self.OTHER, self.ours, "Wand")
        self.objects = list(objects)
        self.pose_source = pose_source   # shared memory written by sim.py, or None
        self.dropouts = [tuple(d) for d in dropouts]
        self.stall_at = stall_at
        self.zero_bug = zero_bug
        self.reachable = reachable
        self._t0 = time.time()
        self._frame = 0
        self._t = 0.0
        self._pose = [0.0] * 8

    def connect(self, address):
        if not self.reachable:
            return self._pv.Result.ClientConnectionFailed
        self._t0 = time.time()
        return self._pv.Result.Success

    def disconnect(self):
        return self._pv.Result.Success

    def enable_segment_data(self):
        return self._pv.Result.Success

    def set_stream_mode(self, mode):
        return self._pv.Result.Success

    def set_axis_mapping(self, x, y, z):
        return self._pv.Result.Success

    def get_frame_number(self):
        return 100_000 + self._frame

    def get_latency_total(self):
        if self.pose_source is not None and len(self._pose) > 8:
            return self._pose[8]             # what the simulated world says
        return 0.014

    def get_frame_rate(self):
        return float(self.rate_hz)

    def get_subject_count(self):
        return len(self.objects)

    def get_subject_name(self, index):
        return self.objects[index]

    def get_subject_root_segment_name(self, name):
        return name

    def get_frame(self):
        self._frame += 1
        due = self._t0 + self._frame / self.rate_hz
        if self.stall_at is not None and due - self._t0 > self.stall_at:
            while True:                              # blocks like a dead link
                time.sleep(0.05)
        delay = due - time.time()
        if delay > 0:
            time.sleep(delay)
        self._t = due - self._t0
        if self.pose_source is not None:             # one consistent copy per frame
            with self.pose_source.get_lock():
                self._pose = list(self.pose_source)
        return self._pv.Result.Success

    def _occluded(self):
        if self.pose_source is not None and self._pose[7] < 0.5:
            return True
        return any(a <= self._t < b for a, b in self.dropouts)

    def get_segment_global_translation(self, subject, segment):
        import numpy as np
        if subject == self.OTHER:
            return np.array([9000.0, 9000.0, 9000.0])
        if self._occluded():
            return np.zeros(3) if self.zero_bug else None
        if self.pose_source is not None:
            return 1000.0 * np.array(self._pose[0:3])            # metres -> millimetres
        t = self._t
        return np.array([500.0 * math.cos(0.5 * t), 500.0 * math.sin(0.5 * t),
                         1000.0 + 100.0 * math.sin(t)])           # millimetres

    def get_segment_global_quaternion(self, subject, segment):
        import numpy as np
        if subject != self.OTHER and self._occluded():
            return np.array([1.0, 0, 0, 0]) if self.zero_bug else None
        if self.pose_source is not None:
            return np.array(self._pose[3:7])                     # w, x, y, z
        yaw = 0.3 * self._t
        return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])  # w, x, y, z
