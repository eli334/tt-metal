# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of telemetry decoding, batch summaries and the background sampler."""

import csv
import time

import pytest

from research.gemm.telemetry import BATCH_COLUMNS, LIMITS, RAW_COLUMNS, TelemetrySampler

# Raw entries as read from a p150 at idle.
IDLE = dict(
    TDP=53,
    TDC=66,
    AICLK=1350,
    VCORE=817,
    ASIC_TEMPERATURE=2555786,
    AICLK_ARB_MAX=0x80546,
    TDP_LIMIT_MAX=150,
    TDC_LIMIT_MAX=200,
    BOARD_POWER_LIMIT=300,
    AICLK_LIMIT_MAX=1350,
    VDD_LIMITS=58983100,
    THM_LIMIT_THROTTLE=90,
    UPDATE_TELEM_SPEED=100,
    ENABLED_MAX_ARB=465,
    INPUT_POWER=174,
    AICLK_PPM_INFO=1,
    NOP_START_COUNT=0,
    NOP_ON_DURATION=0,
    FLASH_BUNDLE_VERSION=0x130F0000,
    KERNEL_THROTTLER=0,
    FW_ACTIVE_CONFIG_0=0,
)


def test_decodes_packed_entries():
    sampler = TelemetrySampler(IDLE.__getitem__)
    sample = sampler.sample()
    assert sample == dict(
        tdp_w=53,
        tdc_a=66,
        aiclk_mhz=1350,
        vcore_mv=817,
        asic_temp_c=pytest.approx(39.0, abs=0.01),
        arb_max_mhz=1350,
        arb_max_index=8,
        input_w=174,
        ppm_reason=0,
        ppm_arbiter=1,
        nop_starts=0,
        nop_on_ms=0,
    )
    limits = sampler.limits()
    assert set(limits) == set(LIMITS)
    assert (limits["vdd_max_mv"], limits["vdd_min_mv"]) == (900, 700)
    assert limits["enabled_max_arbiters"] == "0x1d1"
    # Doppler mode: TDP, TDC and board-power arbiters are off; doppler_slow is on.
    assert limits["enabled_max_arbiter_names"] == "fmax+thm+voltage+gddr_thm+doppler_slow"
    assert limits["flash_bundle_version"] == "19.15.0.0"


def test_summary_uses_only_the_window_and_names_the_limiting_arbiter():
    sampler = TelemetrySampler(IDLE.__getitem__)
    samples = [
        (
            0.5,
            dict(
                tdp_w=200,
                tdc_a=150,
                aiclk_mhz=1350,
                vcore_mv=850,
                asic_temp_c=50,
                arb_max_mhz=1350,
                arb_max_index=8,
                input_w=250,
                nop_starts=0,
            ),
        ),
        (
            1.0,
            dict(
                tdp_w=140,
                tdc_a=190,
                aiclk_mhz=1000,
                vcore_mv=800,
                asic_temp_c=55,
                arb_max_mhz=1000,
                arb_max_index=3,
                input_w=290,
                nop_starts=0,
            ),
        ),
        (
            2.0,
            dict(
                tdp_w=150,
                tdc_a=200,
                aiclk_mhz=900,
                vcore_mv=780,
                asic_temp_c=57,
                arb_max_mhz=900,
                arb_max_index=2,
                input_w=310,
                nop_starts=1,
            ),
        ),
        (
            3.5,
            dict(
                tdp_w=10,
                tdc_a=10,
                aiclk_mhz=1350,
                vcore_mv=700,
                asic_temp_c=40,
                arb_max_mhz=1350,
                arb_max_index=8,
                input_w=180,
                nop_starts=1,
            ),
        ),
    ]
    sampler._recent.extend(samples)
    summary = sampler.summarize(1.0, 2.0)
    assert set(summary) == set(BATCH_COLUMNS)
    assert summary["telemetry_samples"] == 2
    assert summary["tdp_w_mean"] == 145 and summary["tdp_w_max"] == 150
    assert summary["tdc_a_max"] == 200 and summary["aiclk_mhz_min"] == 900
    assert (summary["arb_max_mhz_min"], summary["arb_max_index"]) == (900, 2)
    assert (summary["input_w_mean"], summary["input_w_max"], summary["nop_starts"]) == (300, 310, 1)
    empty = sampler.summarize(2.5, 3.0)
    assert empty["telemetry_samples"] == 0
    assert all(empty[column] == "" for column in BATCH_COLUMNS if column != "telemetry_samples")


def test_background_sampler_labels_rows_and_stops(tmp_path):
    sampler = TelemetrySampler(IDLE.__getitem__, interval_s=0.001)
    path = tmp_path / "telemetry.csv"
    sampler.set_case(4)
    sampler.start(path)
    sampler.set_phase("batch", 2)
    deadline = time.monotonic() + 5
    while len(sampler._recent) < 5 and time.monotonic() < deadline:
        sampler.check()
        time.sleep(0.001)
    sampler.stop()
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == list(RAW_COLUMNS)
    assert len(rows) >= 5
    assert {row["case"] for row in rows} == {"4"}
    assert ("batch", "2") in {(row["phase"], row["batch"]) for row in rows}
    assert {row["aiclk_mhz"] for row in rows} == {"1350.0"}


def test_read_failure_surfaces_on_check(tmp_path):
    def broken(tag):
        raise OSError("PCIe read failed")

    sampler = TelemetrySampler(broken, interval_s=0.001)
    sampler.start(tmp_path / "telemetry.csv")
    sampler._thread.join(timeout=5)
    with pytest.raises(RuntimeError, match="PCIe read failed"):
        sampler.check()
    sampler.stop()
