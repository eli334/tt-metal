# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Power, current, voltage and clock sampled from the card's ARC firmware during a sweep.

A background thread polls the tt_umd telemetry reader for the benchmarked card and
appends every sample to telemetry.csv, labelled with the case and phase. Each timed
batch also gets a summary of the samples inside its host-timed window.

Readings are only as fresh as the firmware's own updates (UPDATE_TELEM_SPEED,
apparently milliseconds; 100 on the p150s tested). A window shorter than that can
hold zero samples, or values from before the window began.

Clock throttling on these cards is decided by the ARC firmware (tenstorrent/
tt-zephyr-platforms, lib/tenstorrent/bh_arc/throttler.c and aiclk_ppm.c; checked
against v19.15.0, the bundle on the p150s tested). With Doppler enabled, the TDP,
TDC and board-power throttlers are disabled. The doppler_slow throttler instead
caps AICLK from a 1000-sample (1 ms DVFS loop, so 1 s) moving average of board
input power (INPUT_POWER) against BOARD_POWER_LIMIT.
"""

import csv
import threading
from collections import deque
from time import perf_counter

# Firmware telemetry tag numbers missing from tt_umd's TelemetryTag enum, from the
# firmware tag table (tools/scaleout/kmd_triage/kmd_triage.cpp). open_reader checks
# that tt_umd's numbering agrees with that table before using them.
FIRMWARE_TAGS = {
    "INPUT_POWER": 54,
    "AICLK_PPM_INFO": 69,
    "KERNEL_THROTTLER": 75,
    "NOP_START_COUNT": 76,
    "NOP_ON_DURATION": 77,
    "FW_ACTIVE_CONFIG_0": 79,
}
NUMBERING_CHECK = {
    "TDP": 7,
    "TDC": 8,
    "AICLK": 14,
    "FLASH_BUNDLE_VERSION": 28,
    "BOARD_POWER_LIMIT": 53,
    "AICLK_ARB_MAX": 66,
}

# enum aiclk_arb_max in the firmware's aiclk_ppm.h (order fixed for compatibility).
# The firmware reports the last enabled arbiter tied at the lowest cap, so at
# idle, with every arbiter at fmax, the index is the highest enabled one and
# means nothing; it names the limiter only when the cap is below fmax.
ARB_MAX_NAMES = (
    "fmax",
    "tdp",
    "fast_tdc",
    "tdc",
    "thm",
    "board_power",
    "voltage",
    "gddr_thm",
    "doppler_slow",
    "doppler_critical",
    "host_fmax",
)
# enum targ_freq_reason in aiclk_ppm.h.
PPM_REASONS = ("min_arb", "max_arb", "fmin", "sweep", "forced")

# Polled continuously: column -> (telemetry tag, decode from the raw 32-bit entry).
SAMPLED = {
    "tdp_w": ("TDP", float),  # Whole watts; firmware limit TDP_LIMIT_MAX.
    "tdc_a": ("TDC", float),  # Whole amps; firmware limit TDC_LIMIT_MAX.
    "aiclk_mhz": ("AICLK", float),
    "vcore_mv": ("VCORE", float),
    "asic_temp_c": ("ASIC_TEMPERATURE", lambda raw: raw / 65536),  # 16.16 fixed point.
    # The winning max arbiter caps AICLK: frequency in the low half, arbiter index in the high.
    "arb_max_mhz": ("AICLK_ARB_MAX", lambda raw: raw & 0xFFFF),
    "arb_max_index": ("AICLK_ARB_MAX", lambda raw: raw >> 16),
    # Board input power as the firmware's Doppler throttler sees it, in whole watts.
    "input_w": ("INPUT_POWER", float),
    # Why the firmware chose its AICLK target: reason in the high half, arbiter in the low.
    "ppm_reason": ("AICLK_PPM_INFO", lambda raw: raw >> 16),
    "ppm_arbiter": ("AICLK_PPM_INFO", lambda raw: raw & 0xFFFF),
    # Kernel NOP throttling, which slows Tensix cores without changing AICLK.
    "nop_starts": ("NOP_START_COUNT", int),
    "nop_on_ms": ("NOP_ON_DURATION", int),
}
# Read once per run.
LIMITS = {
    "tdp_limit_w": ("TDP_LIMIT_MAX", float),
    "tdc_limit_a": ("TDC_LIMIT_MAX", float),
    "board_power_limit_w": ("BOARD_POWER_LIMIT", float),
    "aiclk_limit_mhz": ("AICLK_LIMIT_MAX", float),
    "vdd_max_mv": ("VDD_LIMITS", lambda raw: raw >> 16),
    "vdd_min_mv": ("VDD_LIMITS", lambda raw: raw & 0xFFFF),
    "throttle_temp_c": ("THM_LIMIT_THROTTLE", float),
    "update_telem_speed": ("UPDATE_TELEM_SPEED", float),
    "enabled_max_arbiters": ("ENABLED_MAX_ARB", lambda raw: f"0x{raw:x}"),
    "enabled_max_arbiter_names": (
        "ENABLED_MAX_ARB",
        lambda raw: "+".join(name for bit, name in enumerate(ARB_MAX_NAMES) if raw >> bit & 1),
    ),
    "flash_bundle_version": (
        "FLASH_BUNDLE_VERSION",
        lambda raw: ".".join(str(raw >> s & 0xFF) for s in (24, 16, 8, 0)),
    ),
    "kernel_throttler": ("KERNEL_THROTTLER", lambda raw: f"0x{raw:x}"),
    "fw_active_config_0": ("FW_ACTIVE_CONFIG_0", lambda raw: f"0x{raw:x}"),
}
RAW_COLUMNS = ("host_s", "case", "phase", "batch", *SAMPLED)
# Per timed batch, appended to samples.csv.
BATCH_COLUMNS = (
    "telemetry_samples",
    "tdp_w_mean",
    "tdp_w_max",
    "tdc_a_mean",
    "tdc_a_max",
    "aiclk_mhz_mean",
    "aiclk_mhz_min",
    "vcore_mv_mean",
    "asic_temp_c_max",
    "arb_max_mhz_min",
    "arb_max_index",
    "input_w_mean",
    "input_w_max",
    "nop_starts",
)
DEFAULT_INTERVAL_S = 0.01
RECENT_SAMPLES = 100_000  # About 17 minutes at the default interval; far longer than any batch.


def open_reader(device_id):
    """ARC telemetry reader for ttnn device `device_id`, opened before ttnn takes the device.

    ttnn ids aren't PCI device numbers (ttnn 1 is PCI 2 on this machine), so the
    cluster descriptor gives the PCI number and the board id confirms it; reading
    another card would silently report the wrong power and clock.
    """
    import tt_umd
    import ttnn
    import yaml

    with open(ttnn.cluster.serialize_cluster_descriptor().strip()) as file:
        descriptor = yaml.safe_load(file)
    pci = {chip: p for entry in descriptor["chips_with_mmio"] for chip, p in entry.items()}[device_id]
    boards = ({key: value for entry in board for key, value in entry.items()} for board in descriptor["boards"])
    board = next(b["board_id"] for b in boards if device_id in b["chips"])
    umd = tt_umd.TTDevice.create(pci)
    umd.init_tt_device()  # Required before get_board_id() and the telemetry reader.
    if umd.get_board_id() != board:
        raise RuntimeError(f"ttnn device {device_id}: PCI {pci} has board {umd.get_board_id()}, expected {board}")
    reader = umd.get_arc_telemetry_reader()
    for name, number in NUMBERING_CHECK.items():
        if int(getattr(tt_umd.TelemetryTag, name)) != number:
            raise RuntimeError(f"tt_umd numbers {name} differently from the firmware tag table; update FIRMWARE_TAGS")
    tags = {
        name: FIRMWARE_TAGS[name] if name in FIRMWARE_TAGS else int(getattr(tt_umd.TelemetryTag, name))
        for name, _ in [*SAMPLED.values(), *LIMITS.values()]
    }
    # Keep the UMD device alive as long as its reader.
    return (lambda tag: reader.read_entry(tags[tag])), dict(pci=pci, board=f"0x{board:x}", umd=umd)


class TelemetrySampler:
    """Background poller; `read(tag)` returns one raw telemetry entry."""

    def __init__(self, read, interval_s=DEFAULT_INTERVAL_S, clock=perf_counter):
        self._read = read
        self.interval_s = interval_s
        self._clock = clock
        self._label = ("", "idle", "")
        self._recent = deque(maxlen=RECENT_SAMPLES)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._file = None
        self.error = None

    def limits(self):
        return {column: decode(self._read(tag)) for column, (tag, decode) in LIMITS.items()}

    def sample(self):
        raw = {tag: self._read(tag) for tag in dict.fromkeys(tag for tag, _ in SAMPLED.values())}
        return {column: decode(raw[tag]) for column, (tag, decode) in SAMPLED.items()}

    def set_case(self, case):
        """Tag subsequent samples with this case number, starting in the "prepare" phase."""
        self._label = (case, "prepare", "")

    def set_phase(self, phase, batch=""):
        """Tag subsequent samples of the current case, e.g. set_phase("batch", 3)."""
        self._label = (self._label[0], phase, batch)

    def start(self, path):
        self._file = open(path, "x", newline="")
        writer = csv.writer(self._file)
        writer.writerow(RAW_COLUMNS)
        self._thread = threading.Thread(target=self._run, args=(writer,), name="gemm-telemetry", daemon=True)
        self._thread.start()

    def _run(self, writer):
        last_flush = self._clock()
        while not self._stop.is_set():
            started = self._clock()
            try:
                values = self.sample()
            except Exception as error:  # Surfaced to the sweep by check().
                self.error = error
                return
            now = self._clock()
            with self._lock:
                self._recent.append((now, values))
            writer.writerow([f"{now:.6f}", *self._label, *values.values()])
            if now - last_flush > 1:
                self._file.flush()
                last_flush = now
            self._stop.wait(max(0.0, self.interval_s - (now - started)))

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Telemetry sampling failed: {self.error!r}") from self.error
        if self._thread is not None and not self._thread.is_alive() and not self._stop.is_set():
            raise RuntimeError("Telemetry sampling thread stopped unexpectedly")

    def summarize(self, start, end):
        """BATCH_COLUMNS values for samples taken in [start, end] on the sampler's clock."""
        with self._lock:
            window = [values for when, values in self._recent if start <= when <= end]
        if not window:
            return dict.fromkeys(BATCH_COLUMNS, "") | dict(telemetry_samples=0)

        def column(name):
            return [values[name] for values in window]

        # The arbiter holding the lowest cap during the window is the one that limited the clock.
        limiting = min(window, key=lambda values: values["arb_max_mhz"])
        return dict(
            telemetry_samples=len(window),
            tdp_w_mean=sum(column("tdp_w")) / len(window),
            tdp_w_max=max(column("tdp_w")),
            tdc_a_mean=sum(column("tdc_a")) / len(window),
            tdc_a_max=max(column("tdc_a")),
            aiclk_mhz_mean=sum(column("aiclk_mhz")) / len(window),
            aiclk_mhz_min=min(column("aiclk_mhz")),
            vcore_mv_mean=sum(column("vcore_mv")) / len(window),
            asic_temp_c_max=max(column("asic_temp_c")),
            arb_max_mhz_min=limiting["arb_max_mhz"],
            arb_max_index=limiting["arb_max_index"],
            input_w_mean=sum(column("input_w")) / len(window),
            input_w_max=max(column("input_w")),
            # Cumulative firmware counter: NOP-throttling episodes started during the window.
            nop_starts=window[-1]["nop_starts"] - window[0]["nop_starts"],
        )

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._file is not None:
            self._file.close()
