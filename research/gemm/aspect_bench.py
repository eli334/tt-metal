# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Aspect-ratio sweep with everything else held fixed, run through gemm_bench's test.

Output aspect ratio M:N doubles from 1:1 to 1:64. K stays at 8448 (on the 352 lattice) and
Mt*Nt stays at 63,360 tiles, so every shape does exactly the same FLOPs (~1.1 TFLOP, the
S=8192 budget) and the same 20 matmuls per batch. Shapes sit on the 11x10 grid the way the
fixed_flops family does (M = 10 x base_m tiles, K and N = 11 x base_k, base_n), except 1:32:
that lattice has no 1:32 point at this tile count, so it uses 44 x 1440 tiles. 1:1, 1:4, 1:16
and 1:64 are exactly the report's M:K:N family 1:1:1, 1:2:4, 1:4:16 and 1:8:64 per core.
Up to 1:8 TTNN takes its 2D path, with 3-smooth per-core tiles; past 1:8 it takes its 1D path.

    GEMM_BENCH=research/gemm/aspect_bench.py research/gemm/run_bench.sh --device-id 1

Importing this module points gemm_bench's shape hooks at this sweep, so run it in its own
pytest session, never alongside gemm_bench.py's test.
"""

import research.gemm.gemm_bench as bench
from research.gemm.gemm_bench import telemetry  # noqa: F401  (fixture used by test_matmul_sweep)

FAMILY = "aspect_ratio"
NOMINAL_SCALE = 8192  # FLOP budget the shapes match; also sets matmuls per batch
K = 8448
SHAPES = {  # nominal M:N -> (M, K, N)
    "1:1": (7680, K, 8448),  # 24 x 24 tiles per core; M:K:N 1:1:1 per core
    "1:2": (5760, K, 11264),  # 18 x 32
    "1:4": (3840, K, 16896),  # 12 x 48; M:K:N 1:2:4 per core
    "1:8": (2880, K, 22528),  # 9 x 64
    "1:16": (1920, K, 33792),  # 1D; M:K:N 1:4:16 per core
    "1:32": (1408, K, 46080),  # 1D; 44 x 1440 tiles, off the 10 x 11 lattice
    "1:64": (960, K, 67584),  # 1D; M:K:N 1:8:64 per core
}
LABELS = {shape: label for label, shape in SHAPES.items()}
TILES = {mt * nt for mt, nt in ((m // 32, n // 32) for m, _, n in SHAPES.values())}
assert TILES == {63_360} and all(k % 352 == 0 for _, k, _ in SHAPES.values()), "FLOPs and K must be fixed"


def cohort_shapes(scale):
    return [(FAMILY, shape, shape) for shape in SHAPES.values()]


def shape_metadata(shape, scale, tile_bytes=2048, source=None):
    m, k, n = shape
    if tuple(shape) not in LABELS:
        raise ValueError(f"{shape} is not in the aspect-ratio sweep")
    input_elements, output_elements = m * k + k * n, m * n
    return dict(
        m=m,
        k=k,
        n=n,
        shape_family=FAMILY,
        source_shape=LABELS[tuple(shape)],
        work_scale=scale,
        input_elements=input_elements,
        output_elements=output_elements,
        tensor_elements=input_elements + output_elements,
        useful_flops=2 * m * k * n,
        logical_bytes=(input_elements + output_elements) // 1024 * tile_bytes,
    )


bench.cohort_shapes = cohort_shapes
bench.shape_metadata = shape_metadata
bench.WORK_SCALES = (NOMINAL_SCALE,)
test_matmul_sweep = bench.test_matmul_sweep
