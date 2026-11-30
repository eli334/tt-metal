# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fixed-FLOP GEMM cohorts, their grid-aligned twins and logical footprints; no device imports."""

import argparse
import csv
from itertools import permutations, product
from math import log
from pathlib import Path

# --- Work scales and manifest fields ---
# Cubic-equivalent side lengths, from launch-bound to about a third of p150 DRAM.
# Large cohorts are candidates: DRAM allocation, L1 blocking and correctness
# validation must be checked before running them. These are not fit guarantees.
WORK_SCALES = (512, 1024, 2048, 4096, 8192, 16384, 32768)

# Grid-aligned twins target TTNN's default config on the p150's 11x10 compute grid.
# Below S=2048 per-core counts are 1-3 tiles, so twins collapse onto one another.
GRID_COLUMNS, GRID_ROWS = 11, 10
GRID_ALIGNED_MIN_SCALE = 2048
FIXED_FLOPS, GRID_ALIGNED = "fixed_flops", "grid_aligned"
TILE_SIZE = 32
NARROW_RATIO = 8  # TTNN uses a 1D config when max(M, N) // min(M, N) exceeds this.
MAX_ALIGNED_FLOP_ERROR = 0.05

METADATA_COLUMNS = (
    "shape_family",
    "source_shape",
    "work_scale",
    "input_elements",
    "output_elements",
    "tensor_elements",
    "useful_flops",
    "logical_bytes",
)


# --- Fixed-FLOP shape generation and storage estimates ---


def fixed_flop_shapes(scale):
    """Return 13 shapes with M*K*N == scale**3 and all dimensions 128-aligned."""
    if not isinstance(scale, int) or scale < 512 or scale % 512:
        raise ValueError("Work scale must be a positive multiple of 512")
    shapes = [(scale, scale, scale)]
    # Axis permutations change shape while preserving M*K*N and useful FLOPs.
    for short, long in ((scale // 2, 2 * scale), (scale // 4, 4 * scale)):
        shapes.extend(sorted(set(permutations((short, scale, long)))))
    return shapes


def _smooth_counts(low, high):
    """Integers in [low, high] with no prime factor above 3, so blocks always have divisors."""
    counts, power_of_two = [], 1
    while power_of_two <= high:
        value = power_of_two
        while value <= high:
            if value >= low:
                counts.append(value)
            value *= 3
        power_of_two *= 2
    return sorted(counts)


def _is_narrow(m, n):
    return max(m, n) // min(m, n) > NARROW_RATIO


def grid_aligned_shape(shape):
    """Nearest 2D shape whose default-config partition is whole and 3-smooth.

    TTNN's default 2D config splits M over the grid's 10 rows and N over its 11
    columns, and uses a K chunk of Kt/11 only when Kt divides by 11 (else 1).
    The twin puts K on that lattice (multiples of 352) and M and N on multiples
    of 320 and 352, with Mt/10, Nt/11 and Kt/11 all products of 2s and 3s, so
    blocks never meet a prime tile count. FLOPs stay within MAX_ALIGNED_FLOP_ERROR.
    """
    m, k, n = shape
    if _is_narrow(m, n):
        raise ValueError(f"{shape} takes TTNN's 1D path, whose K chunk does not depend on the grid")
    target = m * k * n
    units = (GRID_ROWS * TILE_SIZE, GRID_COLUMNS * TILE_SIZE, GRID_COLUMNS * TILE_SIZE)
    options = [
        [unit * count for count in _smooth_counts(int(0.6 * size / unit) + 1, int(1.6 * size / unit))]
        for size, unit in zip(shape, units)
    ]
    best_key, best = None, None
    for candidate in product(*options):
        cm, ck, cn = candidate
        if _is_narrow(cm, cn):  # Must stay on the 2D path.
            continue
        flop_error = abs(log(cm * ck * cn / target))
        shape_error = max(abs(log(c / d)) for c, d in zip(candidate, shape))
        # Stay within the FLOP budget first, then trade FLOP and shape distance.
        key = (flop_error > MAX_ALIGNED_FLOP_ERROR, flop_error + 0.5 * shape_error)
        if best_key is None or key < best_key:
            best_key, best = key, candidate
    if best is None or best_key[0]:
        raise ValueError(f"No grid-aligned shape within {MAX_ALIGNED_FLOP_ERROR:.0%} of the FLOPs of {shape}")
    return best


def cohort_shapes(scale):
    """(family, shape, source) for a scale: the fixed-FLOP cohort, then aligned twins.

    Only the 11 shapes on TTNN's 2D path get twins; the two M:N = 16 shapes use 1D.
    """
    cases = [(FIXED_FLOPS, shape, shape) for shape in fixed_flop_shapes(scale)]
    if scale >= GRID_ALIGNED_MIN_SCALE:
        cases += [
            (GRID_ALIGNED, grid_aligned_shape((m, k, n)), (m, k, n))
            for m, k, n in fixed_flop_shapes(scale)
            if not _is_narrow(m, n)
        ]
    return cases


def shape_metadata(shape, scale, tile_bytes=2048, source=None):
    """Unbanked tiled A+B+C payload; default BF16, including BFP exponents when requested.

    `source` is the fixed-FLOP shape a grid-aligned twin came from; omit it for
    a fixed-FLOP shape, which must then do exactly scale**3 multiply-adds.
    """
    m, k, n = shape
    if source is None or tuple(source) == tuple(shape):
        family, source = FIXED_FLOPS, shape
        if any(d <= 0 or d % 128 for d in shape) or m * k * n != scale**3:
            raise ValueError(f"Shape {shape} is not 128-aligned fixed-FLOP work at scale {scale}")
    else:
        family = GRID_ALIGNED
        if tuple(source) not in fixed_flop_shapes(scale) or tuple(shape) != grid_aligned_shape(tuple(source)):
            raise ValueError(f"Shape {shape} is not the grid-aligned twin of {source} at scale {scale}")
    input_elements = m * k + k * n
    output_elements = m * n
    return dict(
        m=m,
        k=k,
        n=n,
        shape_family=family,
        source_shape="x".join(map(str, source)),
        work_scale=scale,
        input_elements=input_elements,
        output_elements=output_elements,
        tensor_elements=input_elements + output_elements,
        useful_flops=2 * m * k * n,
        logical_bytes=(input_elements + output_elements) // 1024 * tile_bytes,
    )


# --- Offline inventory output ---


def write_manifest(path, rows, extra_columns=()):
    """Save the selected shapes before measurement, without replacing a file."""
    with Path(path).open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("m", "k", "n", *extra_columns, *METADATA_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, nargs="+", default=WORK_SCALES, help="One or more cubic-equivalent sides")
    parser.add_argument("--csv", type=Path, help="Also save this inventory to a new CSV")
    args = parser.parse_args()
    rows = []
    for scale in dict.fromkeys(args.scale):
        # Listing and manifest generation use only logical dimensions, without TTNN.
        try:
            cohort = [shape_metadata(shape, scale, source=source) for _, shape, source in cohort_shapes(scale)]
        except ValueError as error:
            parser.error(str(error))
        rows.extend(cohort)
        footprints = [row["logical_bytes"] / 2**30 for row in cohort]
        print(
            f"S={scale}: {len(cohort)} shapes, {2 * scale**3:,} nominal FLOPs each; "
            f"BF16 A+B+C {min(footprints):.6f}-{max(footprints):.6f} GiB"
        )
        for row in cohort:
            print(
                f"  {row['shape_family']:<12} M={row['m']:>6} K={row['k']:>6} N={row['n']:>6}  "
                f"FLOPs x{row['useful_flops'] / (2 * scale**3):.3f}  {row['logical_bytes'] / 2**30:.6f} GiB"
            )
    print("Footprints are logical A+B+C only; they do not certify device fit or execution readiness.")
    if args.csv:
        write_manifest(args.csv, rows)
        print(args.csv)


if __name__ == "__main__":
    main()
