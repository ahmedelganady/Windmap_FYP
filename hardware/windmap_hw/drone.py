"""Connecting to the Crazyflie safely, and small helpers to read its state.

Nothing in this module arms the drone or sends a setpoint. The only module
that does is flight.py.
"""
import logging
import threading
import time
from contextlib import contextmanager

from . import config, drones

ESTIMATORS = {"0": "auto", "1": "complementary", "2": "kalman"}
# Meaning of each bit of the supervisor.info log variable (firmware 2026.08).
SUPERVISOR_BITS = ["can be armed", "armed", "auto armed", "can fly", "flying",
                   "tumbled", "locked", "crashed", "trajectory running",
                   "trajectory finished", "trajectory control off", "deck fault"]
_BATTERY_STATES = {0: "on battery", 1: "charging", 2: "charged",
                   3: "low power", 4: "shutdown"}
_drivers_ready = False


class DroneError(RuntimeError):
    pass


def _explain(message, uri):
    first = message.strip().splitlines()[0] if message.strip() else "no details"
    if "Cannot find a Crazyradio" in message:
        return ("No Crazyradio dongle found. Plug it in, and close cfclient "
                "if it is open (only one program can use the dongle).")
    if "Too many packets lost" in message or "No answer" in message:
        return (f"No reply from the drone at {uri}. Is it switched on? Is "
                "cfclient or another script still connected to it? Does the "
                "address in drones.py match?")
    return f"Could not connect to {uri}: {first}"


@contextmanager
def connect(drone=None, uri=None, dry_run=False, simulated=None):
    """Open the radio link, hand over the cflib Crazyflie object, and always
    close the link again:

        with connect() as cf:
            ...

    `drone` is a profile from drones.py or its name (default: the default
    drone); `uri` overrides its radio address, e.g. to reach a simulator.
    Waits until the drone's parameters are downloaded, so parameters can be
    read and the radio is free for logging.

    With dry_run=True no radio is touched and a simulated drone is used:
    `simulated` if one is given, otherwise one sitting on a desk.
    """
    if not isinstance(drone, drones.DroneProfile):
        drone = drones.get(drone)
    uri = uri or drone.uri
    if dry_run or simulated is not None:
        if simulated is None:
            from .fakes import FakeCrazyflie
            simulated = FakeCrazyflie()
        cf = simulated
        cf.start()
        print("[dry-run] simulated drone, no radio used")
        try:
            yield cf
        finally:
            cf.stop()
        return

    if config.hardware_forbidden():
        raise DroneError(f"{config.NO_HARDWARE_ENV} is set: not connecting to a real drone. "
                         "Use --dry-run, or unset it.")
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    global _drivers_ready
    if not _drivers_ready:
        cflib.crtp.init_drivers()
        _drivers_ready = True
    config.TOC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cf = Crazyflie(rw_cache=str(config.TOC_CACHE_DIR))
    cf.connection_lost.add_callback(
        lambda _uri, msg: print(f"\n!! Radio link to the drone lost: {msg}"))
    scf = SyncCrazyflie(uri, cf=cf)

    print(f"Connecting to {uri} ...")
    cflib_log = logging.getLogger("cflib")
    level = cflib_log.level
    cflib_log.setLevel(logging.CRITICAL)     # its traceback is replaced by one line below
    try:
        scf.open_link()
    except Exception as e:
        raise DroneError(_explain(str(e), uri)) from None
    finally:
        cflib_log.setLevel(level)
    try:
        deadline = time.time() + config.CONNECT_TIMEOUT_S
        while not scf.is_params_updated():
            if cf.link is None:
                raise DroneError("The radio link dropped while connecting.")
            if time.time() > deadline:
                raise DroneError(
                    "Connected, but the parameter download did not finish in "
                    f"{config.CONNECT_TIMEOUT_S:.0f} s. Poor radio link? "
                    "Move the dongle closer and retry.")
            time.sleep(0.05)
        print("Connected.")
        yield cf
    finally:
        try:
            scf.close_link()
        except Exception as e:
            print(f"(problem while closing the radio link: {e})")
        print("Disconnected from the drone.")


def is_connected(cf):
    return cf.link is not None


def get_param(cf, name):
    """Current value of a parameter, as cflib stores it (a string)."""
    return cf.param.get_value(name)


def set_param(cf, name, value, timeout=2.0):
    """Set a parameter and wait until the drone confirms the new value."""
    group, pname = name.split(".")
    confirmed = threading.Event()

    def on_update(_name, _value):
        confirmed.set()

    cf.param.add_update_callback(group=group, name=pname, cb=on_update)
    try:
        cf.param.set_value(name, value)
        if not confirmed.wait(timeout):
            raise DroneError(f"The drone did not confirm {name} = {value}")
    finally:
        cf.param.remove_update_callback(group=group, name=pname, cb=on_update)
    got, want = float(get_param(cf, name)), float(value)
    if abs(got - want) > 1e-4 * max(1.0, abs(want)):
        raise DroneError(f"{name} reads back {got}, expected {want}")


def read_once(cf, names, timeout=2.0):
    """One reading of a few log variables (at most 26 bytes), as a dict."""
    from cflib.crazyflie.log import LogConfig
    block = LogConfig(name="wm_once", period_in_ms=100)
    for name in names:
        element = cf.log.toc.get_element_by_complete_name(name)
        if element is None:
            raise DroneError(f"{name} is not a loggable variable on this drone")
        block.add_variable(name, element.ctype)
    values, arrived = {}, threading.Event()

    def on_data(_tick, data, _block):
        values.update(data)
        arrived.set()

    block.data_received_cb.add_callback(on_data)
    cf.log.add_config(block)
    block.start()
    ok = arrived.wait(timeout)
    block.stop()
    block.delete()
    if not ok:
        raise DroneError(f"No data from the drone within {timeout} s")
    return values


def supervisor_flags(value):
    """Names of the bits set in the supervisor.info log variable."""
    return [name for bit, name in enumerate(SUPERVISOR_BITS) if int(value) >> bit & 1]


def is_armed(cf):
    return "armed" in supervisor_flags(read_once(cf, ["supervisor.info"])["supervisor.info"])


def info(cf):
    """Facts about the connected drone for file headers and for printing.

    Never raises: a value that cannot be read is reported as 'unknown'.
    """
    def param(name):
        try:
            return get_param(cf, name)
        except Exception:
            return None

    out = {"uri": getattr(cf, "link_uri", "") or "unknown"}
    rev0, rev1, modified = (param(f"firmware.{k}")
                            for k in ("revision0", "revision1", "modified"))
    if rev0 is None or rev1 is None:
        out["firmware"] = "unknown"
    else:
        out["firmware"] = f"{int(rev0):08x}{int(rev1):04x}" + (
            " (modified build)" if modified not in (None, "0") else "")
    estimator = param("stabilizer.estimator")
    out["estimator"] = ESTIMATORS.get(estimator, estimator or "unknown")
    out["controller"] = param("stabilizer.controller") or "unknown"
    try:
        live = read_once(cf, ["pm.vbat", "pm.state", "pm.batteryLevel", "supervisor.info"])
        out["battery_v"] = f"{live['pm.vbat']:.2f}"
        out["battery_level_pct"] = live["pm.batteryLevel"]
        out["battery_state"] = _BATTERY_STATES.get(live["pm.state"], live["pm.state"])
        out["supervisor"] = ", ".join(supervisor_flags(live["supervisor.info"])) or "none"
    except Exception as e:
        out["battery_v"] = out["supervisor"] = f"unknown ({e})"
    try:
        decks = [n[2:] for n, v in cf.param.values.get("deck", {}).items() if v == "1"]
        out["decks"] = ", ".join(sorted(decks)) or "none"
    except Exception:
        out["decks"] = "unknown"
    out["log_variables"] = sum(len(g) for g in cf.log.toc.toc.values())
    return out


def print_info(cf):
    facts = info(cf)
    for key, value in facts.items():
        print(f"  {key:18s} {value}")
    return facts
