# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Utilization and TFLOPS per board watt: one p150 under out-of-box TTNN vs NVIDIA and AMD GPUs.

Tenstorrent numbers come from this benchmark's saved runs and the mamf-finder v5 port; GPU numbers
come from the MAMF/MSMF table in stas00/ml-engineering (compute/accelerator/README.md), which
reports each GPU's sustained matmul TFLOPS (MSMF) together with the board power it drew.

    python research/gemm/compare_platforms.py [--output-dir DIR]

Writes utilization_vs_gpus.png, perf_per_watt_vs_gpus.png and efficiency_vs_gpus.csv
(default: research/gemm/results/). The runs it reads are named below; results/ is not in git.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SUSTAINED_RUN = RESULTS / "2026-12-08_11-04-04-853639_EST"  # S=32768, held at the 300 W board limit
SWEEP_RUN = RESULTS / "2026-11-30_14-41-59-036398_EST"  # full sweep at 1.35 GHz, core-rail power only
POWER_FIT_RUNS = [SUSTAINED_RUN, RESULTS / "2026-12-08_22-03-31-874222_EST"]  # log core-rail and board power

# Vendor peak for the p150a: 120 Tensix cores, 1.35 GHz, one 32x32x32 tile per 16 cycles per fidelity pass.
# Tenstorrent lists 664 TFLOPS (BLOCKFP8), i.e. LoFi; TTNN's 11x10 compute grid uses 110 of the cores.
SPEC_CORES, GRID_CORES, FMAX_HZ, FLOP_PER_CYCLE = 120, 110, 1.35e9, 2 * 32**3 / 16
PASSES = {"BF16/HiFi4": 4, "BFP8/HiFi2": 2, "BFP4/LoFi": 1}
PAIR = {"BFLOAT16": "BF16/HiFi4", "BFLOAT8_B": "BFP8/HiFi2", "BFLOAT4_B": "BFP4/LoFi"}
CLASS = {"BF16/HiFi4": "16-bit", "BFP8/HiFi2": "8-bit", "BFP4/LoFi": "4-bit"}
# mamf-finder v5 MAMF on the p150 (ml-engineering compute/accelerator/benchmarks/results/UPDATE.md).
TT_MAMF = {"BF16/HiFi4": 139, "BFP8/HiFi2": 265, "BFP4/LoFi": 512}

# (platform, class, MAMF, MSMF, theory, MSMF board W) from ml-engineering's MAMF/MSMF table and its notes;
# power ranges are midpoints. Classes: 16-bit = BF16, 8-bit = FP8 e4m3, 4-bit = NVFP4.
GPUS = [
    ("NVIDIA A100 PCIe", "16-bit", 285, 258, 312, 299),
    ("NVIDIA H100 SXM", "16-bit", 853, 786, 989, (650 + 685) / 2),
    ("NVIDIA H100 SXM", "8-bit", 1535, 1364, 1979, (667 + 681) / 2),
    ("NVIDIA B200 SXM", "16-bit", 1737, 1439, 2250, (978 + 987) / 2),
    ("NVIDIA B200 SXM", "8-bit", 3350, 2788, 4500, (975 + 982) / 2),
    ("NVIDIA B200 SXM", "4-bit", 6746, 5627, 9000, (983 + 991) / 2),
    ("AMD MI300X", "16-bit", 634, 616, 1300, 750),
    ("AMD MI300X", "8-bit", 1230, 1182, 2600, 750),
]
TT = "Tenstorrent p150"
# Rated power: p150a TBP; GPUs from ml-engineering's power-spec table (maximum TDP/TGP, MI300X peak TBP).
SPEC_POWER_W = {TT: 300, "NVIDIA A100 PCIe": 300, "NVIDIA H100 SXM": 700, "NVIDIA B200 SXM": 1000, "AMD MI300X": 750}
PLATFORMS = [TT, "NVIDIA A100 PCIe", "NVIDIA H100 SXM", "NVIDIA B200 SXM", "AMD MI300X"]
CLASSES = [  # colors from plot.py PRECISION_STYLES, by the TT pair in each class
    ("16-bit", "#3975b4", "16-bit: BF16  (TT: BF16 / HiFi4)"),
    ("8-bit", "#d47d29", "8-bit: FP8  (TT: BFP8 / HiFi2)"),
    ("4-bit", "#45945b", "4-bit: NVFP4  (TT: BFP4 / LoFi)"),
]


def load(run):
    s = pd.read_csv(run / "samples.csv")
    s["pair"] = s.dtype.str.split(".").str[-1].map(PAIR)
    return s


def board_power_fit():
    """Board input power as a linear function of core-rail power, from runs that log both."""
    s = pd.concat(load(run) for run in POWER_FIT_RUNS)
    s = s[s.telemetry_samples >= 5]
    slope, intercept = np.polyfit(s.tdp_w_mean, s.input_w_mean, 1)
    return intercept, slope


def tt_numbers():
    intercept, slope = board_power_fit()
    rows = []
    # Sustained: S=32768 matmuls run for seconds, so the 1 s board-power average sits at the 300 W limit.
    sustained = load(SUSTAINED_RUN)
    sustained = sustained[sustained.shape_family == "grid_aligned"]
    case = sustained.groupby(["pair", "m", "k", "n"]).agg(
        tflops=("device_tflops", "median"), board_w=("input_w_mean", "mean"), mhz=("aiclk_mhz_mean", "mean")
    )
    case["per_w"] = case.tflops / case.board_w
    # Bursts at 1.35 GHz: the fastest S>=8192 shape per pair. Batches 1-2 still read the firmware's
    # lagged idle power, so only batches 3-5 are used; board power comes from the fit.
    sweep = load(SWEEP_RUN)
    sweep = sweep[(sweep.work_scale >= 8192) & (sweep.batch >= 3)]
    burst = sweep.groupby(["pair", "m", "k", "n"]).agg(
        tflops=("device_tflops", "median"), core_w=("tdp_w_mean", "mean")
    )
    burst["board_w"] = intercept + slope * burst.core_w
    burst["per_w"] = burst.tflops / burst.board_w
    for pair, cls in CLASS.items():
        spec = SPEC_CORES * FMAX_HZ * FLOP_PER_CYCLE / PASSES[pair] / 1e12
        held = case.loc[pair].sort_values("per_w").iloc[-1]
        fast = burst.loc[pair].sort_values("tflops").iloc[-1]
        rows.append(
            dict(
                platform=TT,
                cls=cls,
                pair=pair,
                mamf=TT_MAMF[pair],
                theory=spec,
                msmf=held.tflops,
                msmf_w=held.board_w,
                msmf_mhz=held.mhz,
                burst_tflops=fast.tflops,
                burst_board_w=fast.board_w,
                # At the cap, TFLOPS/W is at least the 1.35 GHz value (lower clock, lower voltage),
                # so the fastest shape would hold about 300 W x its burst TFLOPS/W.
                best_shape_per_w=max(fast.per_w, held.tflops / held.board_w),
            )
        )
    return pd.DataFrame(rows), (intercept, slope)


def table():
    tt, fit = tt_numbers()
    gpu = pd.DataFrame(GPUS, columns=["platform", "cls", "mamf", "msmf", "theory", "msmf_w"])
    t = pd.concat([tt, gpu], ignore_index=True)
    t["mamf_pct"] = 100 * t.mamf / t.theory
    t["msmf_pct"] = 100 * t.msmf / t.theory
    t["msmf_per_w"] = t.msmf / t.msmf_w
    t["spec_per_w"] = t.theory / t.platform.map(SPEC_POWER_W)
    return t, fit


FIGURES = {  # file stem: (column, title, y label, value format)
    "utilization_vs_gpus": ("mamf_pct", "GEMM utilization at the best shape", "% of vendor peak", "{:.0f}%"),
    "perf_per_watt_vs_gpus": ("msmf_per_w", "Sustained GEMM throughput per board watt", "TFLOPS / W", "{:.2f}"),
}


def plot(t, column, title, ylabel, fmt, out):
    # Styling follows research/gemm/plot.py: centered bold title, one-row legend under it,
    # bold axis labels, faint y grid, no top/right spines, 180 dpi.
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.26
    extrapolated = False
    for i, (cls, color, _) in enumerate(CLASSES):
        for p, platform in enumerate(PLATFORMS):
            row = t[(t.platform == platform) & (t.cls == cls)]
            if row.empty:
                continue
            row = row.iloc[0]
            x = p + (i - 1) * width
            top = row[column]
            ax.bar(x, top, width * 0.92, color=color, zorder=3)
            if column == "msmf_per_w" and platform == TT and row.best_shape_per_w > top * 1.05:
                extrapolated = True
                ax.bar(
                    x,
                    row.best_shape_per_w - top,
                    width * 0.92,
                    bottom=top,
                    color="white",
                    edgecolor=color,
                    hatch="////",
                    linewidth=0.8,
                    zorder=3,
                )
                # Measured value inside the solid bar, extrapolated value above the hatched part.
                ax.text(
                    x,
                    top / 2,
                    fmt.format(top),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                    zorder=4,
                )
                ax.text(
                    x,
                    row.best_shape_per_w,
                    f"~{row.best_shape_per_w:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#333333",
                )
                continue
            ax.text(x, top, fmt.format(top), ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_xticks(range(len(PLATFORMS)), [p.replace(" ", "\n", 1) for p in PLATFORMS], fontsize=9)
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_ylim(0, 105 if column == "mamf_pct" else t[column].max() * 1.12)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.998)
    handles = [Patch(color=color, label=label) for _, color, label in CLASSES]
    if extrapolated:
        handles.append(
            Patch(facecolor="white", edgecolor="#555555", hatch="////", label="TT fastest shape, extrapolated")
        )
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=len(handles), frameon=False, fontsize=8.5
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    t, (intercept, slope) = table()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.output_dir / "efficiency_vs_gpus.csv", index=False, float_format="%.3f")
    print(f"board W = {intercept:.1f} + {slope:.3f} x core-rail W")
    pd.set_option("display.width", 200)
    print(t.round(2).to_string(index=False))
    for stem, spec in FIGURES.items():
        plot(t, *spec, args.output_dir / f"{stem}.png")
        print(args.output_dir / f"{stem}.png")


if __name__ == "__main__":
    main()
