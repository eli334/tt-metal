# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Sweep matrix shapes and core grids, checking correctness and timing each batch."""

import csv
import os
from contextlib import contextmanager
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter
from zoneinfo import ZoneInfo

import pytest
import torch
import ttnn

from research.gemm.shapes import WORK_SCALES as DEFAULT_WORK_SCALES
from research.gemm.shapes import METADATA_COLUMNS, cohort_shapes, shape_metadata, write_manifest
from research.gemm.telemetry import BATCH_COLUMNS as TELEMETRY_COLUMNS
from research.gemm.telemetry import TelemetrySampler, open_reader

# --- Experiment settings ---
# Dimensions are elements; grid is (columns, rows).
# Sweep every fixed-FLOP cohort in one invocation; GEMM_SCALES=32768 (comma-separated) selects some.
WORK_SCALES = tuple(int(scale) for scale in os.getenv("GEMM_SCALES", "").split(",") if scale) or DEFAULT_WORK_SCALES
CORE_GRIDS = [None]  # Allow the full available grid; small shapes may use fewer cores.
SEED = 0

# Corresponding input/output dtype and math-fidelity pairs; no cross-product.
PRECISION_CONFIGS = (
    (ttnn.bfloat16, ttnn.MathFidelity.HiFi4),
    (ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2),
    (ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
)
# Standard 32x32 payload sizes include 64 exponent bytes in BFP8/BFP4 tiles.
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
# BFP4 output rounding alone can exceed 20% RMSE against an FP32 reference.
MAX_RELATIVE_RMSE = {ttnn.bfloat16: 0.02, ttnn.bfloat8_b: 0.03, ttnn.bfloat4_b: 0.30}
# Keep accumulation, approximate math and memory placement fixed across pairs.
FP32_DEST_ACC_EN = True
PACKER_L1_ACC = True
MATH_APPROX_MODE = False
INPUT_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
OUTPUT_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG

# "oob" lets TTNN choose the implementation and blocks, as users get by default.
# "manual" applies the fixed reuse policy below instead of TTNN's divisor search.
BLOCKING_POLICY = "oob"
OUTPUT_BLOCK_TILES = (8, 8)
MAX_K_BLOCK_TILES = 8
L1_BUFFER_BUDGET_BYTES = 2**20  # Principal buffers; excludes runtime/profiler reservations.

# --- Repetition and memory limits ---
# Large matrices use fewer repetitions and sampled output checks.
NUM_WARMUP_ITERATIONS = 5
NUM_MEASUREMENT_ITERATIONS = 20  # Maximum matmuls per timed batch; large cohorts use fewer.
NUM_MEASUREMENT_BATCHES = 5
# Keep the small-case batching, but avoid 100 repetitions of multi-second GEMMs.
MAX_FLOPS_PER_BATCH = 20 * 2 * 8192**3
FULL_CHECK_MAX_FLOPS = 2 * 2048**3
DRAM_HEADROOM_BYTES = 64 * 2**20
HOST_RANDOM_CHUNK_ELEMENTS = 16 * 2**20  # At most 64 MiB of FP32 random-generation scratch.
INPUT_GENERATION = "torch_float32_chunked_to_bfloat16"
RESULTS_DIR = Path(__file__).parent / "results"

# --- Result metadata ---
# These fields accompany every timed batch; shape metadata comes from shapes.py.
TILE_SIZE = 32
BLOCKING_COLUMNS = (
    "per_core_m_tiles",
    "per_core_n_tiles",
    "grid_padding_tiles",
    "out_block_h_tiles",
    "out_block_w_tiles",
    "out_subblock_h_tiles",
    "out_subblock_w_tiles",
    "in0_block_w_tiles",
    "estimated_l1_buffer_bytes",
)
LAYOUT_COLUMNS = (
    "padded_m",
    "padded_k",
    "padded_n",
    "measurement_iterations",
    "warmup_iterations",
    "validation_mode",
    "validation_elements",
    "dram_tensor_allocation_bytes",
    "dram_free_bytes_before",
    "input_generation",
    "input_generation_chunk_elements",
    "blocking_policy",
    *BLOCKING_COLUMNS,
    "fp32_dest_acc_en",
    "math_approx_mode",
    "packer_l1_acc",
    "max_relative_rmse",
    "precheck_relative_rmse",
)


# --- Program configuration ---


def make_program_config(shape, grid, dtype=ttnn.bfloat16):
    """Keep reusable blocks even when the natural per-core partition is prime."""
    grid_x, grid_y = grid
    mt, kt, nt = (dimension // TILE_SIZE for dimension in shape)

    def partition(tiles, cores, target_block):
        ownership = ceil(tiles / cores)
        block = min(target_block, ownership)
        # Round ownership to block multiples without exceeding the whole tensor.
        while ceil(ownership / block) * block > tiles:
            block -= 1
        return ceil(ownership / block) * block, block

    per_core_m, block_h = partition(mt, grid_y, OUTPUT_BLOCK_TILES[0])
    per_core_n, block_w = partition(nt, grid_x, OUTPUT_BLOCK_TILES[1])
    k_block = next(size for size in range(min(MAX_K_BLOCK_TILES, kt), 0, -1) if kt % size == 0)
    subblocks = [(4, 2), (2, 4), (8, 1), (1, 8), (2, 2), (4, 1), (1, 4), (3, 1), (1, 3), (2, 1), (1, 2), (1, 1)]
    sub_h, sub_w = next(
        (h, w)
        for h, w in subblocks
        if block_h % h == 0 and block_w % w == 0 and h * w <= (4 if FP32_DEST_ACC_EN else 8)
    )
    # Double-buffered inputs, matching output dtype and separate accumulation tiles.
    tile_bytes = TILE_BYTES[dtype]
    l1_bytes = 2 * k_block * (block_h + block_w) * tile_bytes
    l1_bytes += block_h * block_w * (tile_bytes + (4096 if FP32_DEST_ACC_EN else tile_bytes))
    if l1_bytes > L1_BUFFER_BUDGET_BYTES:
        raise ValueError(f"Principal L1 buffers need {l1_bytes} B, above the {L1_BUFFER_BUDGET_BYTES} B budget")
    config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        out_block_h=block_h,
        out_block_w=block_w,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        in0_block_w=k_block,
        transpose_mcast=False,
        fused_activation=None,
    )
    # Logical tensors stay unchanged; count extra output work in partial edge blocks.
    active_rows, active_columns = ceil(mt / per_core_m), ceil(nt / per_core_n)
    metadata = dict(
        per_core_m_tiles=per_core_m,
        per_core_n_tiles=per_core_n,
        grid_padding_tiles=active_rows * active_columns * per_core_m * per_core_n - mt * nt,
        out_block_h_tiles=block_h,
        out_block_w_tiles=block_w,
        out_subblock_h_tiles=sub_h,
        out_subblock_w_tiles=sub_w,
        in0_block_w_tiles=k_block,
        estimated_l1_buffer_bytes=l1_bytes,
    )
    return config, metadata


# --- Tensor preparation and correctness ---


@contextmanager
def preparation_stage(label):
    """Show progress and host elapsed time for work outside the measured GEMMs."""
    print(f"Preparation: {label} ...", flush=True)
    start = perf_counter()
    yield
    print(f"Preparation: {label} finished in {perf_counter() - start:.2f} s", flush=True)


def make_host_input(shape, generator):
    """Generate normal FP32 samples in bounded chunks, rounding into a BF16 input."""
    tensor = torch.empty(shape, dtype=torch.bfloat16)
    flat = tensor.view(-1)
    # FP32 normal generation is much faster than direct BF16 on this host. Reuse
    # one scratch buffer rather than creating a full-size FP32 copy of the input.
    scratch = torch.empty(min(flat.numel(), HOST_RANDOM_CHUNK_ELEMENTS), dtype=torch.float32)
    for start in range(0, flat.numel(), HOST_RANDOM_CHUNK_ELEMENTS):
        count = min(HOST_RANDOM_CHUNK_ELEMENTS, flat.numel() - start)
        samples = scratch[:count]
        samples.normal_(generator=generator)
        flat[start : start + count].copy_(samples)
    return tensor


def check_dram_capacity(device, shape, dtype=ttnn.bfloat16):
    """Reserve enough contiguous space per bank for three tensors of this dtype."""
    m, k, n = shape
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    banks = view.num_banks
    # DRAM interleaving rounds each allocation to whole tile pages per bank.
    allocation_per_bank = sum(
        ((elements // 1024 + banks - 1) // banks) * TILE_BYTES[dtype] for elements in (m * k, k * n, m * n)
    )
    required = allocation_per_bank + (DRAM_HEADROOM_BYTES + banks - 1) // banks
    available = min(view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank)
    if required > available:
        raise RuntimeError(
            f"Shape {shape} needs {allocation_per_bank * banks / 2**30:.3f} GiB of tiled DRAM plus "
            f"{DRAM_HEADROOM_BYTES / 2**20:.0f} MiB headroom; only "
            f"{available * banks / 2**30:.3f} GiB is contiguously available across banks."
        )
    return allocation_per_bank * banks, view.total_bytes_free_per_bank * banks


def prepare_inputs(device, shape, dtype):
    """Upload one input at a time; use actual stored values for CPU references."""
    m, k, n = shape
    full_check = 2 * m * k * n <= FULL_CHECK_MAX_FLOPS
    # Large cases check tile-aligned corners and center across the full K dimension.
    positions = (
        [(0, 0)]
        if full_check
        else list(
            dict.fromkeys(
                [
                    (0, 0),
                    (0, n - TILE_SIZE),
                    (m - TILE_SIZE, 0),
                    (m - TILE_SIZE, n - TILE_SIZE),
                    ((m // 2 // TILE_SIZE) * TILE_SIZE, (n // 2 // TILE_SIZE) * TILE_SIZE),
                ]
            )
        )
    )
    generator = torch.Generator().manual_seed(SEED)
    tensors = []
    try:
        # Upload A, retain reference rows, then release the full host allocation.
        with preparation_stage(f"generate A ({m * k * 2 / 2**30:.3f} GiB BF16)"):
            host_a = make_host_input((m, k), generator)
        with preparation_stage("A TTNN conversion/upload"):
            a = ttnn.from_torch(
                host_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=INPUT_MEMORY_CONFIG
            )
        tensors.append(a)
        with preparation_stage("A reference rows"):
            rows = {
                row: read_reference_region(
                    a,
                    (row, 0),
                    (m if full_check else row + TILE_SIZE, k),
                    host=host_a if dtype == ttnn.bfloat16 else None,
                )
                for row in dict.fromkeys(row for row, _ in positions)
            }
        del host_a

        # Stage B separately so both full host inputs need not coexist.
        with preparation_stage(f"generate B ({k * n * 2 / 2**30:.3f} GiB BF16)"):
            host_b = make_host_input((k, n), generator)
        with preparation_stage("B TTNN conversion/upload"):
            b = ttnn.from_torch(
                host_b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=INPUT_MEMORY_CONFIG
            )
        tensors.append(b)
        with preparation_stage("B reference columns"):
            columns = {
                col: read_reference_region(
                    b,
                    (0, col),
                    (k, n if full_check else col + TILE_SIZE),
                    host=host_b if dtype == ttnn.bfloat16 else None,
                )
                for col in dict.fromkeys(col for _, col in positions)
            }
        del host_b
        # References use actual quantized inputs, with FP32 CPU accumulation.
        with preparation_stage("CPU correctness references"):
            checks = [(row, col, rows[row] @ columns[col]) for row, col in positions]
        # Reuse one output allocation through compilation, warmup and timing.
        with preparation_stage(f"allocate C ({m * n // 1024 * TILE_BYTES[dtype] / 2**30:.3f} GiB {dtype})"):
            output = ttnn.empty(
                (m, n), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=OUTPUT_MEMORY_CONFIG
            )
        tensors.append(output)
        return a, b, output, checks, "full" if full_check else "sampled_tiles"
    except BaseException:
        # Release earlier uploads if a later allocation or reference step fails.
        for tensor in reversed(tensors):
            ttnn.deallocate(tensor)
        raise


def read_reference_region(tensor, start, end, host=None):
    """Read a full small input or a tile-aligned strip of a compressed large input."""
    # BF16 host values are exact; compressed formats require actual storage readback.
    if host is not None:
        return host[start[0] : end[0], start[1] : end[1]].float()
    full = start == (0, 0) and end == tuple(tensor.shape)
    sample = tensor if full else ttnn.slice(tensor, start, end, (1, 1), memory_config=INPUT_MEMORY_CONFIG)
    try:
        return ttnn.to_torch(sample).float()
    finally:
        if not full:
            ttnn.deallocate(sample)


def check_output(output, checks, max_relative_rmse=0.02):
    """Compare the whole output or selected tiles against the CPU references."""
    maximum_rmse = 0.0
    for row, col, reference in checks:
        full = tuple(output.shape) == tuple(reference.shape)
        sample = (
            output
            if full
            else ttnn.slice(
                output, (row, col), (row + TILE_SIZE, col + TILE_SIZE), (1, 1), memory_config=OUTPUT_MEMORY_CONFIG
            )
        )
        try:
            actual = ttnn.to_torch(sample).float()
        finally:
            # Sliced tiles are temporary; the full output belongs to run_case.
            if not full:
                ttnn.deallocate(sample)
        assert actual.shape == reference.shape
        relative_rmse = ((actual - reference).square().mean() / reference.square().mean()).sqrt().item()
        assert relative_rmse < max_relative_rmse, f"Relative RMSE {relative_rmse:.6f} exceeds {max_relative_rmse}"
        maximum_rmse = max(maximum_rmse, relative_rmse)
    print(
        f"Maximum relative RMSE across {len(checks)} checked output block(s): "
        f"{maximum_rmse:.6f} (limit {max_relative_rmse:.6f})"
    )
    return maximum_rmse


# --- One shape/grid case ---


def run_case(device, shape, core_grid, dtype, math_fidelity, csv_file, work_scale, source=None, telemetry=None):
    """Prepare, validate and time one case, then release its device tensors."""
    profile_with_tracy = os.getenv("GEMM_TRACY") == "1"
    if profile_with_tracy:
        from tracy import signpost

    m, k, n = shape
    # Resolve the work budget, repetition counts and allowed grid before allocating.
    metadata = shape_metadata(shape, work_scale, TILE_BYTES[dtype], source)
    iterations = max(1, min(NUM_MEASUREMENT_ITERATIONS, MAX_FLOPS_PER_BATCH // metadata["useful_flops"]))
    warmups = min(NUM_WARMUP_ITERATIONS, iterations)
    dram_allocation, dram_free = check_dram_capacity(device, shape, dtype)
    writer = csv.writer(csv_file)
    available_grid = device.compute_with_storage_grid_size()
    grid_x, grid_y = (available_grid.x, available_grid.y) if core_grid is None else core_grid
    if BLOCKING_POLICY == "manual":
        program_config, blocking = make_program_config(shape, (grid_x, grid_y), dtype)
        matmul_options = {"program_config": program_config}
        blocking_policy = "manual"
        blocking_summary = (
            f"output_tiles_per_core={blocking['per_core_m_tiles']}x{blocking['per_core_n_tiles']}, "
            f"output_block={blocking['out_block_h_tiles']}x{blocking['out_block_w_tiles']}, "
            f"output_subblock={blocking['out_subblock_h_tiles']}x{blocking['out_subblock_w_tiles']}, "
            f"K_block_tiles={blocking['in0_block_w_tiles']}, "
            f"estimated_L1_buffers_KiB={blocking['estimated_l1_buffer_bytes'] / 1024:.1f}, "
        )
    elif BLOCKING_POLICY == "oob":
        # TTNN selects blocks; its choices appear in the Tracy ops report, not here.
        blocking = dict.fromkeys(BLOCKING_COLUMNS, "")
        # Omit core_grid for the standard out-of-box path; explicit grids use TTNN's
        # constrained auto-selection path, even when they span the full device.
        matmul_options = {} if core_grid is None else {"core_grid": ttnn.CoreGrid(x=grid_x, y=grid_y)}
        blocking_policy = "oob" if core_grid is None else "auto_grid"
        blocking_summary = ""
    else:
        raise ValueError(f"Unknown BLOCKING_POLICY {BLOCKING_POLICY!r}")
    max_relative_rmse = MAX_RELATIVE_RMSE[dtype]

    print(
        f"family={metadata['shape_family']}, work_scale={work_scale}, "
        f"FLOPs={metadata['useful_flops']}, tiled_payload_GiB={metadata['logical_bytes'] / 2**30:.6f}, "
        f"dtype={dtype}, math_fidelity={math_fidelity}, "
        f"M={m}, K={k}, N={n}, grid={grid_x}x{grid_y}, "
        f"available_grid={available_grid.x}x{available_grid.y}, "
        f"blocking_policy={blocking_policy}, "
        f"{blocking_summary}"
        f"matmuls_per_batch={iterations}, warmups={warmups}, "
        f"DRAM_free_GiB={dram_free / 2**30:.3f}"
    )

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=MATH_APPROX_MODE,
        fp32_dest_acc_en=FP32_DEST_ACC_EN,
        packer_l1_acc=PACKER_L1_ACC,
    )

    # All input transfers, reference work and metadata preparation precede timing.
    a, b, output, checks, validation_mode = prepare_inputs(device, shape, dtype)
    print(f"Validation: {validation_mode}, {sum(ref.numel() for _, _, ref in checks):,} output elements")
    layout = [
        int(output.padded_shape[-2]),
        int(a.padded_shape[-1]),
        int(output.padded_shape[-1]),
        iterations,
        warmups,
        validation_mode,
        sum(ref.numel() for _, _, ref in checks),
        dram_allocation,
        dram_free,
        INPUT_GENERATION,
        HOST_RANDOM_CHUNK_ELEMENTS,
        blocking_policy,
        *[blocking[column] for column in BLOCKING_COLUMNS],
        FP32_DEST_ACC_EN,
        MATH_APPROX_MODE,
        PACKER_L1_ACC,
    ]

    def matmul():
        # The selected policy, program config or TTNN default, is fixed for the sweep.
        return ttnn.matmul(
            a,
            b,
            compute_kernel_config=compute_config,
            memory_config=OUTPUT_MEMORY_CONFIG,
            dtype=dtype,
            optional_output_tensor=output,
            **matmul_options,
        )

    def phase(name, batch=""):
        if telemetry is not None:
            telemetry.set_phase(name, batch)

    try:
        # Compile and check correctness before timing.
        phase("precheck")
        matmul()
        precheck_rmse = check_output(output, checks, max_relative_rmse)
        # Finish warmup before collecting any measured batches.
        phase("warmup")
        for _ in range(warmups):
            matmul()
        ttnn.synchronize_device(device)
        times = []
        for batch in range(NUM_MEASUREMENT_BATCHES):
            # Signposts identify each batch in Tracy and stay outside host timing.
            ttnn.synchronize_device(device)
            if profile_with_tracy:
                label = f"gemm-{m}x{k}x{n}-grid-{grid_x}x{grid_y}-batch-{batch + 1}"
                signpost(
                    f"{label}-start",
                    f"dtype={dtype} fidelity={math_fidelity} iterations={iterations} work_scale={work_scale}",
                )
            phase("batch", batch + 1)
            # Measure submission plus completion, divided by the number of GEMMs.
            start = perf_counter()
            for _ in range(iterations):
                matmul()
            ttnn.synchronize_device(device)
            end = perf_counter()
            seconds_per_matmul = (end - start) / iterations
            phase("between_batches")
            if profile_with_tracy:
                signpost(f"{label}-end")
            times.append(seconds_per_matmul)
            tflops = 2 * m * k * n / seconds_per_matmul / 1e12
            # Board telemetry sampled within this batch's host-timed window.
            if telemetry is None:
                power = dict.fromkeys(TELEMETRY_COLUMNS, "")
            else:
                telemetry.check()
                power = telemetry.summarize(start, end)
            # Flush each completed batch so interrupted runs retain partial results.
            writer.writerow(
                [m, k, n, grid_x, grid_y, dtype, math_fidelity, batch + 1, seconds_per_matmul * 1e6, tflops]
                + [metadata[column] for column in METADATA_COLUMNS]
                + layout
                + [max_relative_rmse, precheck_rmse]
                + [power[column] for column in TELEMETRY_COLUMNS]
            )
            csv_file.flush()
            telemetry_summary = (
                f", {power['aiclk_mhz_mean']:.0f} MHz, core {power['tdp_w_mean']:.0f} W / {power['tdc_a_mean']:.0f} A, "
                f"board input {power['input_w_mean']:.0f} W"
                if power["telemetry_samples"]
                else ""
            )
            print(
                f"Batch {batch + 1}: {seconds_per_matmul * 1e6:.2f} us/matmul, {tflops:.3f} TFLOPS "
                f"(host-observed, {iterations} matmuls){telemetry_summary}"
            )

        # Recheck results and drain device profiling after all timed work.
        phase("postcheck")
        check_output(output, checks, max_relative_rmse)
        if profile_with_tracy:
            # Use Tracy's supported mid-run dump outside timing so larger sweeps fit.
            ttnn.ReadDeviceProfiler(device)
        average_time = mean(times)
        print(
            f"Average host-observed time: {average_time * 1e6:.2f} us/matmul, "
            f"{2 * m * k * n / average_time / 1e12:.3f} TFLOPS "
            "(includes host dispatch and synchronization overhead)"
        )
    finally:
        # Also release allocations when execution or validation raises an error.
        for tensor in (output, b, a):
            ttnn.deallocate(tensor)


# --- Pytest entry point and sweep output ---


@pytest.fixture
def telemetry(request):
    """Sampler for the benchmarked card, opened before the device fixture takes it.

    Requested ahead of `device` in the test signature. GEMM_TELEMETRY=0 disables it.
    """
    if os.getenv("GEMM_TELEMETRY", "1") != "1":
        yield None
        return
    read, source = open_reader(request.config.getoption("device_id"))
    sampler = TelemetrySampler(read)
    sampler.source = source  # Keeps the UMD device alive alongside its reader.
    try:
        yield sampler
    finally:
        sampler.stop()


@pytest.mark.skipif(
    os.getenv("TTNN_RUN_GEMM_BENCHMARK") != "1",
    reason="Run research/gemm/run_bench.sh or set TTNN_RUN_GEMM_BENCHMARK=1",
)
def test_matmul_sweep(telemetry, device):
    """Run every selected shape/grid case into one uniquely named results directory."""
    run_id = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H-%M-%S-%f_%Z")
    run_dir = Path(os.getenv("GEMM_RUN_DIR") or RESULTS_DIR / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "samples.csv"
    if telemetry is not None:
        # Limits once per run; raw samples stream to telemetry.csv throughout.
        limits = telemetry.limits()
        print(
            f"Telemetry: PCI {telemetry.source['pci']}, board {telemetry.source['board']}, "
            + ", ".join(f"{name}={value}" for name, value in limits.items())
        )
        with (run_dir / "telemetry_limits.csv").open("x", newline="") as file:
            limits_writer = csv.DictWriter(file, fieldnames=["pci", "board", *limits])
            limits_writer.writeheader()
            limits_writer.writerow(dict(pci=telemetry.source["pci"], board=telemetry.source["board"], **limits))
        telemetry.start(run_dir / "telemetry.csv")
    # Save the complete shape inventory before dispatching the first case.
    # Each scale runs its fixed-FLOP cohort, then any grid-aligned twins.
    cases = [
        (scale, shape, source, dtype, fidelity)
        for scale in dict.fromkeys(WORK_SCALES)
        for _, shape, source in cohort_shapes(scale)
        for dtype, fidelity in dict.fromkeys(PRECISION_CONFIGS)
    ]
    write_manifest(
        run_dir / "shapes.csv",
        [
            dict(
                **shape_metadata(shape, scale, TILE_BYTES[dtype], source),
                dtype=str(dtype),
                math_fidelity=str(fidelity),
            )
            for scale, shape, source, dtype, fidelity in cases
        ],
        extra_columns=("dtype", "math_fidelity"),
    )
    print(f"Results: {results_path}")
    print(
        f"Sweep: {len(dict.fromkeys(WORK_SCALES))} scales, "
        f"{len(dict.fromkeys(PRECISION_CONFIGS))} precision pairs, {len(cases) * len(CORE_GRIDS)} cases"
    )

    # Exclusive creation protects earlier measurements; each case appends batch rows.
    with results_path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["m", "k", "n", "grid_x", "grid_y", "dtype", "math_fidelity", "batch", "host_time_us", "host_tflops"]
            + list(METADATA_COLUMNS)
            + list(LAYOUT_COLUMNS)
            + list(TELEMETRY_COLUMNS)
        )
        case_number = 0
        for scale, shape, source, dtype, fidelity in cases:
            for core_grid in CORE_GRIDS:
                case_number += 1
                print(
                    f"Case {case_number}/{len(cases) * len(CORE_GRIDS)}: "
                    f"S={scale}, M/K/N={shape}, {dtype}/{fidelity}"
                )
                if telemetry is not None:
                    telemetry.set_case(case_number)
                run_case(device, shape, core_grid, dtype, fidelity, file, scale, source, telemetry)
                if telemetry is not None:
                    telemetry.set_phase("idle")
