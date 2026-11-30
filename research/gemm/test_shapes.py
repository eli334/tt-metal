# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of the experiment design; no TTNN or device needed."""

import csv

import pytest

from research.gemm.shapes import (
    GRID_ALIGNED_MIN_SCALE,
    WORK_SCALES,
    cohort_shapes,
    fixed_flop_shapes,
    grid_aligned_shape,
    shape_metadata,
    write_manifest,
)


@pytest.mark.parametrize("scale", WORK_SCALES)
def test_fixed_work_and_axis_coverage(scale):
    shapes = fixed_flop_shapes(scale)
    assert len(shapes) == len(set(shapes)) == 13
    assert shapes[0] == (scale, scale, scale)
    assert {2 * m * k * n for m, k, n in shapes} == {2 * scale**3}
    assert all(d % 128 == 0 for shape in shapes for d in shape)
    assert {max(shape) // min(shape) for shape in shapes} == {1, 4, 16}
    for dimension in range(3):
        assert {shape[dimension] for shape in shapes} == {scale // 4, scale // 2, scale, 2 * scale, 4 * scale}


def test_near_capacity_footprints():
    rows = [shape_metadata(shape, 55296) for shape in fixed_flop_shapes(55296)]
    assert {row["logical_bytes"] for row in rows} == {18345885696, 21403533312, 32105299968}
    assert all(row["tensor_elements"] == row["input_elements"] + row["output_elements"] for row in rows)
    # Deliberately crosses 90% of nominal 32 GiB, but is not a runtime fit claim.
    assert 0.9 * 32 * 2**30 < max(row["logical_bytes"] for row in rows) < 32 * 2**30


@pytest.mark.parametrize("tile_bytes", [2048, 1088, 576])
def test_tiled_payload_includes_compressed_exponents(tile_bytes):
    row = shape_metadata((512, 512, 512), 512, tile_bytes)
    assert row["logical_bytes"] == 3 * (512 // 32) ** 2 * tile_bytes
    assert row["useful_flops"] == 2 * 512**3


def test_manifest_preserves_budget_and_large_integer_counts(tmp_path):
    rows = [shape_metadata(shape, 55296) for shape in fixed_flop_shapes(55296)]
    path = tmp_path / "shapes.csv"
    write_manifest(path, rows)
    with path.open() as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == 13
    assert {int(row["useful_flops"]) for row in saved} == {338151365148672}
    assert {int(row["work_scale"]) for row in saved} == {55296}
    assert {row["shape_family"] for row in saved} == {"fixed_flops"}
    assert {int(row["logical_bytes"]) for row in saved} == {row["logical_bytes"] for row in rows}
    with pytest.raises(FileExistsError):
        write_manifest(path, rows)


@pytest.mark.parametrize("scale", [0, -512, 128, 768])
def test_reject_unaligned_work_budget(scale):
    with pytest.raises(ValueError):
        fixed_flop_shapes(scale)


def test_reject_shape_outside_selected_work_budget():
    with pytest.raises(ValueError):
        shape_metadata((1024, 2048, 1024), 1024)


def three_smooth(value):
    for prime in (2, 3):
        while value % prime == 0:
            value //= prime
    return value == 1


@pytest.mark.parametrize("scale", [scale for scale in WORK_SCALES if scale >= GRID_ALIGNED_MIN_SCALE])
def test_grid_aligned_twins_are_2d_without_prime_partitions(scale):
    cohort = cohort_shapes(scale)
    twins = [(shape, source) for family, shape, source in cohort if family == "grid_aligned"]
    two_d = [(m, k, n) for m, k, n in fixed_flop_shapes(scale) if max(m, n) // min(m, n) <= 8]
    assert [source for _, source in twins] == two_d and len(two_d) == 11
    assert len({shape for shape, _ in twins}) == 11
    for (m, k, n), _ in twins:
        assert max(m, n) // min(m, n) <= 8
        assert abs(m * k * n / scale**3 - 1) < 0.05
        # TTNN's 2D default: M over 10 rows, N over 11 columns, K chunk Kt / 11.
        mt, kt, nt = m // 32, k // 32, n // 32
        assert m % 32 == k % 32 == n % 32 == 0
        assert mt % 10 == nt % 11 == kt % 11 == 0
        assert all(three_smooth(count) for count in (mt // 10, nt // 11, kt // 11))
    for (m, k, n), source in twins:
        row = shape_metadata((m, k, n), scale, source=source)
        assert row["shape_family"] == "grid_aligned"
        assert row["source_shape"] == "x".join(map(str, source))
        assert row["useful_flops"] == 2 * m * k * n


def test_1d_shapes_have_no_twin():
    with pytest.raises(ValueError, match="1D"):
        grid_aligned_shape((2048, 8192, 32768))


def test_grid_aligned_cube_is_close_to_its_source():
    assert grid_aligned_shape((32768, 32768, 32768)) == (30720, 33792, 33792)
    assert grid_aligned_shape((2048, 2048, 2048)) == (1920, 2112, 2112)


def test_small_scales_have_no_twins():
    for scale in WORK_SCALES:
        families = {family for family, _, _ in cohort_shapes(scale)}
        assert families == ({"fixed_flops", "grid_aligned"} if scale >= GRID_ALIGNED_MIN_SCALE else {"fixed_flops"})


def test_reject_mismatched_twin():
    with pytest.raises(ValueError):
        shape_metadata((1920, 2112, 2112), 4096, source=(4096, 4096, 4096))
