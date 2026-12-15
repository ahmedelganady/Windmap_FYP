"""Logger checks that need no hardware: packing, name checks, CSV contents."""
import time

import pytest

from windmap_hw import cflog, config
from windmap_hw.cflog import CfLogger, LogSetupError
from windmap_hw.fakes import FakeCrazyflie, reference_log_types
from windmap_hw.recording import load_cf, new_run, read_meta

TYPES = reference_log_types()


@pytest.fixture
def cf():
    drone = FakeCrazyflie()
    drone.start()
    yield drone
    drone.stop()


# --- names -------------------------------------------------------------------

def test_every_preset_name_exists_on_the_real_drone():
    for names in config.PRESETS.values():
        cflog.check_names(names, TYPES)


def test_rpm_variables_are_the_dshot_ones():
    for motor in "1234":
        assert TYPES[f"motor.m{motor}_rpm"] == "uint16_t"
        assert f"motor.m{motor}_rpm" in config.PRESETS["wind"]


def test_unknown_name_is_rejected_with_a_suggestion():
    with pytest.raises(LogSetupError) as error:
        cflog.check_names(["acc.x", "motor.m1_erpm"], TYPES)
    assert "motor.m1_erpm" in str(error.value)
    assert "motor.m1_rpm" in str(error.value)
    assert "acc.x" not in str(error.value)


def test_duplicate_name_is_rejected():
    with pytest.raises(LogSetupError):
        cflog.check_names(["acc.x", "acc.x"], TYPES)


# --- packing -----------------------------------------------------------------

def test_no_block_exceeds_26_bytes_and_nothing_is_lost():
    for names in config.PRESETS.values():
        blocks = cflog.pack_blocks(names, TYPES)
        assert all(cflog.block_bytes(b, TYPES) <= 26 for b in blocks)
        assert sorted(n for b in blocks for n in b) == sorted(names)


def test_wind_preset_fits_the_radio_budget():
    blocks = cflog.pack_blocks(config.PRESETS["wind"], TYPES)
    assert len(blocks) == 3
    assert len(blocks) * config.LOG_RATE_HZ <= config.RADIO_BUDGET_PPS


def test_axes_of_one_sensor_share_a_block():
    blocks = cflog.pack_blocks(config.PRESETS["wind"], TYPES)
    for group in ("acc", "gyro"):
        homes = {i for i, b in enumerate(blocks) for n in b if n.startswith(group + ".")}
        assert len(homes) == 1
    imu = next(b for b in blocks if "acc.x" in b)
    assert "gyro.x" in imu          # accelerometer and gyro sampled together


def test_a_group_larger_than_one_block_is_split():
    names = [f"stateEstimate.{k}" for k in
             ("x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw")]   # 36 bytes
    blocks = cflog.pack_blocks(names, TYPES)
    assert [len(b) for b in blocks] == [6, 3]


def test_period_follows_the_10ms_steps():
    assert cflog.period_ms_for(100) == 10
    assert cflog.period_ms_for(50) == 20
    assert cflog.period_ms_for(30) == 30        # really 33.3 Hz
    with pytest.raises(LogSetupError):
        cflog.period_ms_for(500)


# --- logging end to end against the simulated drone ---------------------------

def test_csv_has_header_rows_and_footer(cf, tmp_path):
    run = new_run("unit", notes="desk test, fan off", data_dir=tmp_path)
    with CfLogger(cf, config.PRESETS["wind"], rate_hz=100, path=run / "cf.csv") as log:
        time.sleep(0.6)
    meta = read_meta(run / "cf.csv")
    assert meta["notes"] == "desk test, fan off"
    assert meta["firmware"] and meta["battery_v"] == "4.10"
    assert meta["estimator"] == "complementary"
    assert meta["block0"].split()[0] == "acc.x"
    assert "lost" in meta["block0_result"]

    raw = load_cf(run / "cf.csv", merge=False)
    assert list(raw.columns) == ["t_host", "tick_ms", "block"] + config.PRESETS["wind"]
    assert set(raw["block"]) == {0, 1, 2}
    assert len(raw) == log.summary()["rows"] > 120
    # each row carries only the variables of its own block
    assert raw[raw.block == 0]["pm.vbat"].isna().all()
    assert raw[raw.block == 0]["acc.z"].notna().all()

    merged = load_cf(run / "cf.csv")
    assert abs(merged["acc.z"].mean() - 1.0) < 0.01
    assert merged["motor.m1_rpm"].dropna().eq(0).all()
    assert merged[config.PRESETS["wind"]].isna().mean().max() < 0.1
    assert abs(merged["t"].diff().median() - 0.010) < 0.001


def test_summary_reports_rate_and_no_loss(cf):
    with CfLogger(cf, ["acc.x", "acc.y", "acc.z"], rate_hz=50) as log:
        time.sleep(0.6)
    block = log.summary()["blocks"][0]
    assert abs(block["rate_hz"] - 50) < 3
    assert block["lost"] == 0
    assert set(log.latest) == {"acc.x", "acc.y", "acc.z"}


def test_lost_packets_are_counted():
    cf = FakeCrazyflie(drop_every=5)
    cf.start()
    try:
        with CfLogger(cf, ["acc.x"], rate_hz=100) as log:
            time.sleep(0.8)
        block = log.summary()["blocks"][0]
        assert 15 < block["lost_pct"] < 25         # every 5th = 20 %
    finally:
        cf.stop()


def test_tick_is_unwrapped_across_the_24_bit_limit():
    cf = FakeCrazyflie(boot_tick_ms=(1 << 24) - 250)
    cf.start()
    try:
        with CfLogger(cf, ["acc.x", "pm.vbat"], rate_hz=100) as log:
            time.sleep(0.7)
        assert log._tick_last > (1 << 24)
        assert log.summary()["lost"] == 0
    finally:
        cf.stop()


def test_unwrap_handles_out_of_order_packets_near_the_limit(cf):
    log = CfLogger(cf, ["acc.x"])
    top = (1 << 24) - 5
    ticks = [log._unwrap(raw) for raw in (top, 3, top + 2, 13)]
    assert ticks == [top, top + 8, top + 2, top + 18]


def test_variable_missing_on_this_firmware_stops_before_any_file(tmp_path):
    cf = FakeCrazyflie(missing=("motor.m1_rpm",))
    cf.start()
    try:
        with pytest.raises(LogSetupError, match="motor.m1_rpm"):
            CfLogger(cf, config.PRESETS["wind"], path=tmp_path / "cf.csv").start()
        assert not (tmp_path / "cf.csv").exists()
    finally:
        cf.stop()


def test_logger_sends_nothing_but_log_packets(cf):
    with CfLogger(cf, config.PRESETS["wind"]):
        time.sleep(0.2)
    assert {port for port, _, _ in cf.packets} == {5}       # 5 = log port
