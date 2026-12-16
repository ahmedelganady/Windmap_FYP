"""WindMap hardware layer.

    from windmap_hw import connect, CfLogger, ViconReader, ViconBridge, new_run, config

    run = new_run("desk_test", notes="drone on the desk")
    with connect() as cf, ViconReader() as vicon:
        with ViconBridge(cf, vicon), \\
             CfLogger(cf, config.PRESETS["flight"], path=run / "cf.csv"), \\
             vicon.record(run / "vicon.csv"):
            time.sleep(60)

Experiments live in hardware/experiments/ and start from session.py instead.
"""
import importlib

# name -> module it lives in. They are imported the first time they are used,
# so `import windmap_hw.drones` works without the radio and Vicon libraries.
_WHERE = {
    "connect": "drone", "DroneError": "drone",
    "CfLogger": "cflog", "LogSetupError": "cflog",
    "ViconReader": "vicon", "ViconError": "vicon",
    "ViconBridge": "bridge", "BridgeError": "bridge",
    "new_run": "recording", "load_cf": "recording", "load_vicon": "recording",
    "load_run": "recording",
}
__all__ = ["config", "drones", "arena"] + sorted(_WHERE)


def __getattr__(name):
    if name in _WHERE:
        return getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)
    raise AttributeError(f"module 'windmap_hw' has no attribute '{name}'")
