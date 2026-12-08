# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of sweep coverage, memory checks and bounded output validation."""

import csv
import io
from types import SimpleNamespace

import pytest
import torch

from research.gemm import gemm_bench as bench
from research.gemm.shapes import WORK_SCALES, cohort_shapes, fixed_flop_shapes


def test_one_invocation_visits_every_scale(monkeypatch, tmp_path):
    visited = []
    monkeypatch.setenv("GEMM_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(
        bench, "run_case", lambda *args: visited.append((args[6], args[1], args[2], args[3], args[4], args[7]))
    )
    bench.test_matmul_sweep(None, object())
    shapes_per_pair = sum(len(cohort_shapes(scale)) for scale in WORK_SCALES)
    assert {case[0] for case in visited} == set(WORK_SCALES)
    assert len(visited) == shapes_per_pair * len(bench.CORE_GRIDS) * len(bench.PRECISION_CONFIGS)
    assert {(case[3], case[4]) for case in visited} == set(bench.PRECISION_CONFIGS)
    fixed = [case for case in visited if case[1] == case[5]]
    assert len(fixed) == 13 * len(WORK_SCALES) * len(bench.CORE_GRIDS) * len(bench.PRECISION_CONFIGS)
    assert all(2 * m * k * n == 2 * scale**3 for scale, (m, k, n), *_ in fixed)
    with (tmp_path / "shapes.csv").open() as file:
        manifest = list(csv.DictReader(file))
    assert len(manifest) == shapes_per_pair * len(bench.PRECISION_CONFIGS) == 438
    assert {row["shape_family"] for row in manifest} == {"fixed_flops", "grid_aligned"}
    assert {int(row["work_scale"]) for row in manifest} == set(WORK_SCALES)
    assert {(row["dtype"], row["math_fidelity"]) for row in manifest} == {
        (str(dtype), str(fidelity)) for dtype, fidelity in bench.PRECISION_CONFIGS
    }


@pytest.mark.parametrize("dtype", bench.TILE_BYTES)
def test_dram_capacity_includes_headroom_and_fragmentation(monkeypatch, dtype):
    view = SimpleNamespace(
        num_banks=8, total_bytes_free_per_bank=2**30, largest_contiguous_bytes_free_per_bank=2**30
    )
    monkeypatch.setattr(bench.ttnn, "get_memory_view", lambda *args: view)
    allocation, free = bench.check_dram_capacity(object(), (2048, 512, 8192), dtype)
    assert allocation == 42 * 2**20 // 2048 * bench.TILE_BYTES[dtype]
    assert free == 8 * 2**30
    # Plenty of total free memory, but no sufficiently large contiguous block.
    view.largest_contiguous_bytes_free_per_bank = 2**20
    with pytest.raises(RuntimeError, match="contiguously available"):
        bench.check_dram_capacity(object(), (2048, 512, 8192), dtype)


def test_host_input_matches_seeded_float32_samples_rounded_to_bf16():
    shape = (64, 128)
    actual = bench.make_host_input(shape, torch.Generator().manual_seed(17))
    expected = torch.randn(shape, generator=torch.Generator().manual_seed(17), dtype=torch.float32).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


def test_host_input_bounds_fp32_scratch_and_fills_partial_final_chunk(monkeypatch):
    allocations = []
    original_empty = torch.empty

    def allocate(shape, **kwargs):
        tensor = original_empty(shape, **kwargs)
        allocations.append((tensor.numel(), tensor.dtype))
        return tensor

    monkeypatch.setattr(bench, "HOST_RANDOM_CHUNK_ELEMENTS", 4096)
    monkeypatch.setattr(bench.torch, "empty", allocate)
    shape = (33, 257)  # Two full chunks and a partial final chunk.
    actual = bench.make_host_input(shape, torch.Generator().manual_seed(17))
    repeated = bench.make_host_input(shape, torch.Generator().manual_seed(17))
    assert tuple(actual.shape) == shape
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[-1]).item() > 0
    assert torch.equal(actual, repeated)
    assert [size for size, dtype in allocations if dtype == torch.float32] == [4096, 4096]


@pytest.mark.parametrize("full_check", [True, False])
@pytest.mark.parametrize("dtype", bench.TILE_BYTES)
def test_references_match_quantized_inputs_and_reject_corruption(monkeypatch, full_check, dtype):
    deallocated = []

    def quantize(tensor):
        if dtype == bench.ttnn.bfloat16:
            return tensor.to(torch.bfloat16)
        # Coarsen stored values so a reference using the original host input fails.
        # This tests reference selection, not the BFP encoding implementation.
        scale = 128 if dtype == bench.ttnn.bfloat8_b else 4
        return torch.round(tensor.float() * scale) / scale

    monkeypatch.setattr(bench, "FULL_CHECK_MAX_FLOPS", 2**60 if full_check else 0)
    # Torch tensors stand in for quantized device storage; no device API is called.
    monkeypatch.setattr(bench.ttnn, "from_torch", lambda tensor, **kwargs: quantize(tensor))
    monkeypatch.setattr(bench.ttnn, "empty", lambda shape, **kwargs: torch.empty(shape, dtype=torch.bfloat16))
    monkeypatch.setattr(bench.ttnn, "to_torch", lambda tensor: tensor)
    monkeypatch.setattr(bench.ttnn, "deallocate", deallocated.append)
    monkeypatch.setattr(
        bench.ttnn,
        "slice",
        lambda tensor, start, end, step, **kwargs: tensor[start[0] : end[0], start[1] : end[1]].clone(),
    )
    a, b, output, checks, mode = bench.prepare_inputs(object(), (128, 256, 128), dtype)
    golden = a.float() @ b.float()
    output.copy_(quantize(golden))
    assert mode == ("full" if full_check else "sampled_tiles")
    assert len(checks) == (1 if full_check else 5)
    for row, col, reference in checks:
        assert torch.equal(reference, golden[row : row + reference.shape[0], col : col + reference.shape[1]])
    bench.check_output(output, checks, bench.MAX_RELATIVE_RMSE[dtype])
    assert len(deallocated) == (0 if full_check else (5 if dtype == bench.ttnn.bfloat16 else 11))
    output[-1, -1] = 10000
    with pytest.raises(AssertionError, match="Relative RMSE"):
        bench.check_output(output, checks, bench.MAX_RELATIVE_RMSE[dtype])


def test_failed_upload_releases_already_allocated_input(monkeypatch):
    allocations, released = [], []

    def upload(tensor, **kwargs):
        if allocations:
            raise RuntimeError("upload failed")
        allocations.append(tensor.clone())
        return allocations[0]

    monkeypatch.setattr(bench.ttnn, "from_torch", upload)
    monkeypatch.setattr(bench.ttnn, "deallocate", released.append)
    with pytest.raises(RuntimeError, match="upload failed"):
        bench.prepare_inputs(object(), (128, 128, 128), bench.ttnn.bfloat16)
    assert len(released) == 1 and released[0] is allocations[0]


@pytest.mark.parametrize("corruption", [None, "scale", "permutation", "sign", "nonfinite"])
def test_bfp4_rounding_budget_preserves_corruption_checks(monkeypatch, corruption):
    reference = torch.randn((32, 32), generator=torch.Generator().manual_seed(17)) * 16
    # Model BFP4 truncation: one exponent per 16 values, three magnitude bits.
    # This is an output-rounding fixture, not an emulation of the GEMM kernel.
    groups = reference.reshape(-1, 16)
    exponent = torch.floor(torch.log2(groups.abs().amax(dim=1, keepdim=True)))
    step = torch.pow(2.0, exponent - 2)
    output = (torch.trunc(groups / step).clamp(-7, 7) * step).reshape_as(reference)
    rounding_rmse = ((output - reference).square().mean() / reference.square().mean()).sqrt().item()
    assert 0.20 < rounding_rmse < bench.MAX_RELATIVE_RMSE[bench.ttnn.bfloat4_b]
    if corruption == "scale":
        output *= 0.5
    elif corruption == "permutation":
        output = output.flip(1)
    elif corruption == "sign":
        output = -output
    elif corruption == "nonfinite":
        output[0, 0] = float("nan")
    monkeypatch.setattr(bench.ttnn, "to_torch", lambda tensor: tensor)
    checks = [(0, 0, reference)]
    limit = bench.MAX_RELATIVE_RMSE[bench.ttnn.bfloat4_b]
    if corruption is None:
        assert bench.check_output(output, checks, limit) == pytest.approx(rounding_rmse)
    else:
        with pytest.raises(AssertionError, match="Relative RMSE"):
            bench.check_output(output, checks, limit)


@pytest.mark.parametrize("scale, expected_iterations", [(512, 20), (16384, 2), (32768, 1)])
@pytest.mark.parametrize("core_grid", [None, (4, 4)])
@pytest.mark.parametrize("dtype, fidelity", bench.PRECISION_CONFIGS)
@pytest.mark.parametrize("policy", ["oob", "manual"])
@pytest.mark.parametrize("with_telemetry", [False, True])
def test_matmul_preserves_grid_batch_counts_and_csv(
    monkeypatch, scale, expected_iterations, core_grid, dtype, fidelity, policy, with_telemetry
):
    monkeypatch.setattr(bench, "BLOCKING_POLICY", policy)
    windows, phases = [], []
    telemetry = (
        SimpleNamespace(
            check=lambda: None,
            set_phase=lambda name, batch="": phases.append((name, batch)),
            summarize=lambda start, end: windows.append((start, end))
            or dict.fromkeys(bench.TELEMETRY_COLUMNS, 7) | dict(telemetry_samples=3),
        )
        if with_telemetry
        else None
    )
    output = SimpleNamespace(shape=(scale, scale), padded_shape=(scale, scale))
    input_a = SimpleNamespace(padded_shape=(scale, scale))
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10), arch=lambda: None)
    calls, checks = [], []
    monkeypatch.setenv("GEMM_TRACY", "0")
    monkeypatch.setattr(bench, "check_dram_capacity", lambda *args: (6 * scale**2, 32 * 2**30))
    monkeypatch.setattr(
        bench,
        "prepare_inputs",
        lambda *args: (input_a, object(), output, [(0, 0, torch.ones(32, 32))], "sampled_tiles"),
    )
    monkeypatch.setattr(bench, "check_output", lambda *args: checks.append(True) or 0.001)
    monkeypatch.setattr(bench.ttnn, "init_device_compute_kernel_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench.ttnn, "synchronize_device", lambda *args: None)
    monkeypatch.setattr(bench.ttnn, "deallocate", lambda *args: None)
    monkeypatch.setattr(bench.ttnn, "matmul", lambda *args, **kwargs: calls.append(kwargs))
    timer = iter(range(2 * bench.NUM_MEASUREMENT_BATCHES))
    monkeypatch.setattr(bench, "perf_counter", lambda: next(timer))
    file = io.StringIO()
    bench.run_case(device, (scale, scale, scale), core_grid, dtype, fidelity, file, scale, None, telemetry)
    names = ["m", "k", "n", "grid_x", "grid_y", "dtype", "math_fidelity", "batch", "host_time_us", "host_tflops"]
    names += list(bench.METADATA_COLUMNS) + list(bench.LAYOUT_COLUMNS) + list(bench.TELEMETRY_COLUMNS)
    rows = list(csv.DictReader(io.StringIO(file.getvalue()), fieldnames=names))
    assert len(rows) == bench.NUM_MEASUREMENT_BATCHES
    assert all(None not in row for row in rows)
    if with_telemetry:
        # Each batch is summarized over exactly its host-timed window.
        assert windows == [(2 * batch, 2 * batch + 1) for batch in range(bench.NUM_MEASUREMENT_BATCHES)]
        assert [batch for name, batch in phases if name == "batch"] == list(range(1, 6))
        assert phases[0] == ("precheck", "") and phases[-1] == ("postcheck", "")
        assert {int(row["telemetry_samples"]) for row in rows} == {3}
        assert {float(row["aiclk_mhz_mean"]) for row in rows} == {7}
    else:
        assert all(row[column] == "" for row in rows for column in bench.TELEMETRY_COLUMNS)
    assert {int(row["measurement_iterations"]) for row in rows} == {expected_iterations}
    assert {float(row["host_time_us"]) for row in rows} == {1e6 / expected_iterations}
    assert {int(row["work_scale"]) for row in rows} == {scale}
    assert {(row["dtype"], row["math_fidelity"]) for row in rows} == {(str(dtype), str(fidelity))}
    assert {int(row["logical_bytes"]) for row in rows} == {3 * scale**2 // 1024 * bench.TILE_BYTES[dtype]}
    assert {float(row["max_relative_rmse"]) for row in rows} == {bench.MAX_RELATIVE_RMSE[dtype]}
    assert {float(row["precheck_relative_rmse"]) for row in rows} == {0.001}
    assert {row["input_generation"] for row in rows} == {bench.INPUT_GENERATION}
    assert {int(row["input_generation_chunk_elements"]) for row in rows} == {bench.HOST_RANDOM_CHUNK_ELEMENTS}
    expected_policy = policy if policy == "manual" or core_grid is None else "auto_grid"
    assert {row["blocking_policy"] for row in rows} == {expected_policy}
    assert {(int(row["grid_x"]), int(row["grid_y"])) for row in rows} == {core_grid or (11, 10)}
    assert len(calls) == 1 + min(bench.NUM_WARMUP_ITERATIONS, expected_iterations) + 5 * expected_iterations
    for kwargs in calls:
        assert kwargs["optional_output_tensor"] is output
        assert kwargs["dtype"] == dtype
        if policy == "oob":
            # TTNN chooses everything; only an explicit grid constrains it.
            assert "program_config" not in kwargs
            if core_grid is None:
                assert "core_grid" not in kwargs
            else:
                assert (kwargs["core_grid"].x, kwargs["core_grid"].y) == core_grid
            assert all(row[column] == "" for row in rows for column in bench.BLOCKING_COLUMNS)
            continue
        config = kwargs["program_config"]
        assert (config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y) == (
            core_grid or (11, 10)
        )
        assert {int(row["per_core_m_tiles"]) for row in rows} == {config.per_core_M}
        assert {int(row["out_block_w_tiles"]) for row in rows} == {config.out_block_w}
        assert {int(row["in0_block_w_tiles"]) for row in rows} == {config.in0_block_w}
        assert "core_grid" not in kwargs
    assert len(checks) == 2


def test_default_policy_is_out_of_box():
    assert bench.BLOCKING_POLICY == "oob"


@pytest.mark.parametrize("dtype", bench.TILE_BYTES)
def test_manual_blocks_cover_all_shapes_and_grids_with_bounded_l1(dtype):
    for scale in WORK_SCALES:
        for shape in fixed_flop_shapes(scale):
            mt, kt, nt = (dimension // 32 for dimension in shape)
            for gx, gy in ((1, 1), (2, 2), (4, 4), (8, 8), (11, 10)):
                config, metadata = bench.make_program_config(shape, (gx, gy), dtype)
                pm, pn = config.per_core_M, config.per_core_N
                bh, bw = config.out_block_h, config.out_block_w
                sh, sw = config.out_subblock_h, config.out_subblock_w
                assert pm % bh == pn % bw == bh % sh == bw % sw == kt % config.in0_block_w == 0
                assert 0 < sh * sw <= 4
                assert pm <= mt and pn <= nt
                rows, columns = (mt + pm - 1) // pm, (nt + pn - 1) // pn
                assert rows <= gy and columns <= gx
                assert metadata["grid_padding_tiles"] == rows * columns * pm * pn - mt * nt
                assert 0 < metadata["estimated_l1_buffer_bytes"] <= bench.L1_BUFFER_BUDGET_BYTES


def test_prime_partition_cliff_keeps_reusable_blocks():
    for scale, ownership in ((32768, (104, 96)), (55296, (176, 160))):
        config, metadata = bench.make_program_config((scale, scale, scale), (11, 10))
        assert (config.per_core_M, config.per_core_N) == ownership
        assert (config.out_block_h, config.out_block_w) == (8, 8)
        assert (config.out_subblock_h, config.out_subblock_w) == (2, 2)
        assert config.in0_block_w == 8
        assert metadata["estimated_l1_buffer_bytes"] == 917504
    # This shape exhausted L1 with the original full-per-core blocks.
    assert bench.make_program_config((2048, 512, 8192), (11, 10))[1]["estimated_l1_buffer_bytes"] < 2**20


def test_manual_blocks_reject_buffers_above_budget(monkeypatch):
    monkeypatch.setattr(bench, "L1_BUFFER_BUDGET_BYTES", 512 * 2**10)
    with pytest.raises(ValueError, match="above.*budget"):
        bench.make_program_config((32768, 32768, 32768), (11, 10))


def test_reference_read_failure_releases_temporary_strip(monkeypatch):
    tensor = SimpleNamespace(shape=(128, 256))
    strip, released = object(), []
    monkeypatch.setattr(bench.ttnn, "slice", lambda *args, **kwargs: strip)

    def fail_read(*args):
        raise RuntimeError("readback failed")

    monkeypatch.setattr(bench.ttnn, "to_torch", fail_read)
    monkeypatch.setattr(bench.ttnn, "deallocate", released.append)
    with pytest.raises(RuntimeError, match="readback failed"):
        bench.read_reference_region(tensor, (0, 0), (32, 256))
    assert released == [strip]


def test_tracy_join_keeps_identical_shapes_separate_by_precision(tmp_path):
    import pandas as pd
    from research.gemm import plot

    host, report_rows = [], []
    fields = [
        "OP TYPE",
        "OP CODE",
        "ATTRIBUTES",
        "DEVICE ID",
        "GLOBAL CALL COUNT",
        "METAL TRACE ID",
        "METAL TRACE REPLAY SESSION ID",
        "DEVICE KERNEL DURATION [ns]",
        "CORE COUNT",
    ]
    call_count = 0
    label = "gemm-512x512x512-grid-11x10-batch-1"
    for index, (dtype, fidelity) in enumerate(bench.PRECISION_CONFIGS, start=1):
        host.append(
            dict(
                m=512,
                k=512,
                n=512,
                grid_x=11,
                grid_y=10,
                batch=1,
                dtype=str(dtype),
                math_fidelity=str(fidelity),
                host_time_us=100,
            )
        )
        report_rows.append(
            {
                "OP TYPE": "signpost",
                "OP CODE": label + "-start",
                "ATTRIBUTES": f"dtype={dtype} fidelity={fidelity} iterations={index}",
            }
        )
        for _ in range(index):
            call_count += 1
            report_rows.append(
                {
                    "OP TYPE": "tt_dnn_device",
                    "OP CODE": "MatmulDeviceOperation",
                    "DEVICE ID": 0,
                    "GLOBAL CALL COUNT": call_count,
                    "DEVICE KERNEL DURATION [ns]": index * 10000,
                    "CORE COUNT": 16,
                }
            )
        report_rows.append({"OP TYPE": "signpost", "OP CODE": label + "-end"})
    path = tmp_path / "ops.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)
    combined = plot.add_device_results(pd.DataFrame(host), path)
    assert len(combined) == 3
    for index, (dtype, fidelity) in enumerate(bench.PRECISION_CONFIGS, start=1):
        row = combined.loc[(combined.dtype == str(dtype)) & (combined.math_fidelity == str(fidelity))].iloc[0]
        assert row.device_samples == index
        assert row.device_kernel_time_us == index * 10
        assert row.device_tflops == pytest.approx(2 * 512**3 / (index * 10) / 1e6)


def test_host_only_cli_preserves_host_metrics_without_plotting(monkeypatch, tmp_path):
    import pandas as pd
    from research.gemm import plot

    path = tmp_path / "samples.csv"
    pd.DataFrame(
        [
            dict(
                m=512,
                k=512,
                n=512,
                grid_x=11,
                grid_y=10,
                batch=1,
                dtype="DataType.BFLOAT16",
                math_fidelity="MathFidelity.HiFi4",
                host_time_us=100,
                host_tflops=2.68435456,
            )
        ]
    ).to_csv(path, index=False)
    plotted = []
    monkeypatch.setattr(plot, "plot_all_scales", lambda *args: plotted.append(args))
    monkeypatch.setattr("sys.argv", ["plot.py", str(path), "--update-csv"])
    plot.main()
    saved = pd.read_csv(path)
    assert not plotted
    assert saved.host_time_us.tolist() == [100]
    assert saved.host_tflops.tolist() == [2.68435456]
    assert not saved.profiling_enabled.any()


@pytest.mark.parametrize("comparison", ["shape", "grid"])
def test_plot_places_each_comparison_in_its_own_image(monkeypatch, tmp_path, comparison):
    import pandas as pd
    from research.gemm import plot

    rows = []
    for scale in WORK_SCALES:
        for m, k, n in fixed_flop_shapes(scale):
            for index, (dtype, fidelity) in enumerate(bench.PRECISION_CONFIGS):
                rows.append(
                    dict(
                        m=m,
                        k=k,
                        n=n,
                        grid_x=11,
                        grid_y=10,
                        dtype=str(dtype),
                        math_fidelity=str(fidelity),
                        shape_family="fixed_flops",
                        work_scale=scale,
                        shape=f"{m} × {k} × {n}",
                        grid="11 × 10",
                        host_tflops=9999,
                        device_tflops=100 * (index + 1),
                    )
                )
    seen = []

    def inspect(fig, path, **kwargs):
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == len(WORK_SCALES)
        for scale in WORK_SCALES:
            assert sum(f"S = {scale} ·" in ax.get_title() for ax in axes) == 1
        assert all(len(ax.lines) == 3 for ax in axes)
        assert all(len(ax.lines[0].get_xdata()) == (13 if comparison == "shape" else 1) for ax in axes)
        # Grid panels name the one shape they plot; shape panels plot all of them.
        assert all(("M × K × N =" in ax.get_title()) == (comparison == "grid") for ax in axes)
        assert len({ax.get_ylim() for ax in axes}) == 1
        assert axes[0].get_ylim()[1] == pytest.approx(330)
        for ax in axes:
            assert {line.get_label() for line in ax.lines} == {"BF16 / HiFi4", "BFP8 / HiFi2", "BFP4 / LoFi"}
            assert {float(line.get_ydata()[0]) for line in ax.lines} == {100, 200, 300}
        seen.append(path)

    monkeypatch.setattr(plot.plt.Figure, "savefig", inspect)
    path = tmp_path / f"by_{comparison}.png"
    plot.plot_all_scales(pd.DataFrame(rows), path, "BF16 / HiFi2", comparison)
    assert seen == [path]
