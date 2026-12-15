"""WindMap hardware layer.

    from windmap_hw import connect, CfLogger, ViconReader, ViconBridge, new_run, config

    run = new_run("hover_fan_50pct", notes="fan at 50 %")
    with connect() as cf, ViconReader() as vicon:
        with ViconBridge(cf, vicon), \\
             CfLogger(cf, config.PRESETS["wind"], path=run / "cf.csv"), \\
             vicon.record(run / "vicon.csv"):
            time.sleep(60)
"""
from . import config
from .bridge import BridgeError, ViconBridge
from .cflog import CfLogger, LogSetupError
from .drone import DroneError, connect
from .recording import load_cf, load_run, load_vicon, new_run
from .vicon import ViconError, ViconReader

__all__ = ["config", "connect", "CfLogger", "ViconReader", "ViconBridge", "new_run",
           "load_cf", "load_vicon", "load_run",
           "DroneError", "LogSetupError", "ViconError", "BridgeError"]
