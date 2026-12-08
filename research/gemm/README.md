# GEMM shape and grid experiments

Run the sweep from the repository root:

```bash
bash research/gemm/run_bench.sh --device-id 0
```

Profiling is enabled by default. The runner activates `python_env`, runs the full
shape/grid sweep through Tenstorrent's standard Tracy tools, combines the device
report with the benchmark's host measurements, and generates plots. Additional
pytest arguments are forwarded. Console output stays in the terminal.

To disable profiling and collect host timing only:

```bash
GEMM_TRACY=0 bash research/gemm/run_bench.sh --device-id 0
```

Every run uses ordinary GEMM execution. TTNN command trace capture/replay is
omitted. `GEMM_TRACY` controls profiling, not command replay.

Edit `WORK_SCALES` and `CORE_GRIDS` near the top of `gemm_bench.py` to change the
sweep, or set `GEMM_SCALES` to run only some scales without editing, e.g.
`GEMM_SCALES=32768 bash research/gemm/run_bench.sh --device-id 1`. One invocation runs every selected cohort from `shapes.py`, fixed-FLOP
shapes then their grid-aligned twins, for every pair in `PRECISION_CONFIGS`. Memory placement and iteration counts
are defined in the benchmark too. Shapes stay fixed when the grid changes. `None` allows the
available compute grid; small shapes may use fewer cores. Profiling does not
restrict the sweep to a single case. The default seven scales and
`CORE_GRIDS=[None]` select 146 shapes (91 fixed-FLOP, 55 grid-aligned) and three
precision pairs: 438 cases, 2,190 batch rows and 30,480 measured matmuls. The runner produces
images per shape family: `precision_by_shape.png` and `precision_by_grid.png` for
fixed-FLOP shapes, and `precision_grid_aligned_by_shape.png` and
`precision_grid_aligned_by_grid.png` for the twins. Each image gives every work
scale its own panel. All images share one device-TFLOPS axis,
overlaying the three precision pairs within each panel. Host timing remains in
the CSV and console summary.

The selected pairs match input and output dtype:

| Input/output dtype | Math fidelity | Relative RMSE limit |
|---|---|---:|
| BF16 (`ttnn.bfloat16`) | HiFi4 | 0.02 |
| BFP8 (`ttnn.bfloat8_b`) | HiFi2 | 0.03 |
| BFP4 (`ttnn.bfloat4_b`) | LoFi | 0.30 |

This sweeps the three corresponding pairs rather than a full cross-product.
The curves compare complete precision settings: dtype and math fidelity change
together. Earlier BF16 runs used HiFi2; add that pair to `PRECISION_CONFIGS` for
a direct comparison with those measurements.

Each case has five measured batches. Matmuls per batch are 20 for S=512 through
8192, two for S=16384, and one for S=32768. This is a deterministic
FLOP-based limit shared by all shapes within a cohort. Warmups are the smaller of
five and the matmuls per batch. Both counts are recorded in the CSV and the
actual measured count is included in each Tracy signpost. The default whole-test
timeout is eight hours; `GEMM_TIMEOUT_SECONDS` overrides it.

## Grid-aligned twins

The out-of-box run's cliffs track two choices in TTNN's default 2D config on the
11x10 grid: a K chunk of Kt/11 only when Kt divides by 11 (otherwise 1), and
blocks that must divide each core's ceil(Mt/10) x ceil(Nt/11) tiles, which are
often prime. For S >= 2048, each of the 11 fixed-FLOP shapes on the 2D path gets
a nearby twin (`shape_family=grid_aligned`, `source_shape` names the original):

- K is on mamf-finder's K lattice (multiples of 352), so TTNN asks for a K chunk
  of Kt/11.
- M is a multiple of 320 (32 x 10 rows) and N of 352 (32 x 11 columns), so every
  core owns the same whole number of tiles.
- Mt/10, Nt/11 and Kt/11 have only factors 2 and 3, so when L1 forces smaller
  blocks or K chunks, TTNN always has divisors to fall back to.

For power-of-two sources this is usually M x 15/16 and K, N x 33/32, e.g.
`(4096,4096,4096)` -> `(3840,4224,4224)`, at 0.997 of S^3 FLOPs; all twins are
within the 5% limit `grid_aligned_shape` enforces. Compare throughput, not time.
The two M:N = 16 shapes per scale take TTNN's 1D path, whose K chunk is 2
regardless of the grid, so they have no twin. Below S=2048 per-core counts are 1-3 tiles and twins collapse onto one
another, so small scales have none.

**Use ttnn device 1 or 2 for runs that include twins.** Every 2D twin has
Kt divisible by 11, the case where FP32 Dest accumulation with TTNN's default
half-sync Dest hung ttnn devices 0 and 3 in mamf-finder; devices 1 and 2 never hung.
This benchmark keeps the default sync mode so the config stays out-of-box.

## Power, current and clock telemetry

The benchmark samples the card's ARC firmware through `tt_umd` every 10 ms for the
whole run, as mamf-finder does. `research/gemm/telemetry.py` maps the ttnn device id
to its PCI device through the cluster descriptor and confirms the board id, since
ttnn ids are not PCI numbers. It opens the reader before the `device` fixture takes
the card. `GEMM_TELEMETRY=0` disables it; otherwise a telemetry failure stops the sweep.

| Column | Tag | Meaning |
|---|---|---|
| `tdp_w` | `TDP` | Power in whole watts; its limit is `TDP_LIMIT_MAX` (150 W here), separate from the 300 W `BOARD_POWER_LIMIT` |
| `tdc_a` | `TDC` | Current in whole amps; limit `TDC_LIMIT_MAX` (200 A) |
| `aiclk_mhz` | `AICLK` | Tensix clock |
| `vcore_mv` | `VCORE` | Core voltage |
| `asic_temp_c` | `ASIC_TEMPERATURE` | 16.16 fixed point |
| `arb_max_mhz`, `arb_max_index` | `AICLK_ARB_MAX` | The clock cap and the index of the firmware arbiter setting it (low and high 16 bits) |

Arbiter names are not defined in tt-metal or UMD, so the index is recorded raw. At
idle the p150 reports arbiter 8 at 1350 MHz; a different index under load identifies
a different limiter.

Outputs:

- `telemetry.csv`: every sample with its `perf_counter` time, case number, and
  phase (`prepare`, `precheck`, `warmup`, `batch`, `between_batches`, `postcheck`,
  `idle`) and batch.
- `telemetry_limits.csv`: limits read once per run, including `UPDATE_TELEM_SPEED`
  (100, apparently the firmware's update period in ms).
- `samples.csv`: each batch row summarizes the samples inside its host-timed
  window: count, mean and max power and current, mean and min clock, mean voltage,
  max temperature, and the lowest arbiter cap with its index.

The firmware updates about every 100 ms, so batches shorter than that (S <= 2048)
can hold no samples, or values from before the batch. Use the case-level samples in
`telemetry.csv` for those.

## Fixed-FLOP shapes (Family B)

For cubic-equivalent side S, the cohort contains `(S,S,S)` and all six
permutations of each of `(S/2,S,2S)` and `(S/4,S,4S)`. Every shape requires exactly
`2*S**3` useful FLOPs. The maximum-to-minimum dimension ratios are 1, 4, and 16.
All dimensions are multiples of 128, so 32x32 tensor tiling requires no logical
shape padding. TTNN's internal block padding and core distribution can still vary.

BF16 A+B+C footprints differ: the cube uses `6*S*S` bytes, moderate shapes
`7*S*S`, and extreme shapes `10.5*S*S`. Equal FLOPs therefore does not hold memory
traffic, arithmetic intensity, or participating core count fixed. Those effects
are part of the observed shape dependence of this implementation.

Inspect the complete scale catalog offline, without importing TTNN or opening a
card; `--scale` restricts the listing and `--csv` saves a new inventory:

```bash
python -m research.gemm.shapes
python -m research.gemm.shapes --scale 512 32768 --csv /tmp/gemm-shapes.csv
```

The catalog covers S = 512, 1024, 2048, 4096, 8192, 16384, 32768. S=49152 and
55296 were dropped after the 10-28 runs: they dominated run time and host
staging, and S=32768 already shows the clock-limited regime. Examples of logical BF16 A+B+C footprints are:

| S | FLOPs per GEMM | Footprint range (GiB) |
|---|---:|---:|
| 512 | 268,435,456 | 0.001465–0.002563 |
| 8192 | 1,099,511,627,776 | 0.375–0.65625 |
| 32768 | 70,368,744,177,664 | 6–10.92 |

The largest shape, the S=32768 aligned twin `(7680,135168,33792)`, uses
10.92 GiB, about a third of the p150's
[32 GB GDDR6](https://github.com/tenstorrent/tenstorrent.github.io/blob/main/core/aibs/blackhole/index.md).
These estimates exclude runtime reservations, allocation padding, temporary
buffers, and host reference storage. The four cards' memory is not pooled by
this single-device benchmark.

`BLOCKING_POLICY` in `gemm_bench.py` selects how blocks are chosen. The default,
`oob`, calls `ttnn.matmul` with no program config, matching what users get by
default; TTNN chooses the implementation, partition and blocks per shape. This
is the policy for studying shape effects. With `CORE_GRIDS=[None]`, no
`core_grid` is passed either and rows record `blocking_policy=oob`; explicit
grids use TTNN's constrained auto-selection and record `auto_grid`. The chosen
configuration is not known in Python, so the blocking columns stay empty; read
it from the operation attributes in the Tracy ops report.

`manual` instead applies **one fixed reuse policy** for every shape and allowed grid:
2D multicast, output blocks up to 8x8 tiles, K chunks up to eight tiles, and
compatible register subblocks up to four tiles with FP32 accumulation. Small
partitions clamp the target block dimensions. The policy is deterministic; it
does not search configurations using measured performance.

Per-core output ownership rounds up to block multiples. For the S=32768 cube,
the natural 103x94 partition becomes 104x96 tiles, allowing 8x8 output blocks and
2x2 register subblocks. The completed out-of-box run chose 103x1 and 1x1 blocks
instead and measured about 24.5 TFLOPS. Avoiding the prime-divisor restriction
should remove that particular configuration cliff; a speedup still needs hardware
validation. Shape-dependent traffic, padding, core utilization and other effects
can still produce performance differences.

Logical tensors and useful work stay fixed. CSV rows record effective blocking,
extra output tiles in partial edge blocks, and `blocking_policy=manual`.
Principal input/output/FP32-partial buffers are bounded to 1 MiB; an
8x8 block with K chunk eight uses 896 KiB for BF16, 596 KiB for BFP8 and 436 KiB
for BFP4. This estimate excludes runtime and profiler reservations. Actual L1
allocation remains authoritative.

The implementation is `MatmulMultiCoreReuseMultiCastProgramConfig`, also used by
GEMM_FLOPS's tuned DRAM mode. The earlier out-of-box benchmark is preserved in
commit `431fde920d8`. Keep its measurements separate from this manual policy's
results. Earlier local recipes, including 1x1 output blocks and `reuse`, also
remain identifiable in their original CSVs.

Each precision pair keeps FP32 destination accumulation enabled,
approximate math disabled, and packer L1 accumulation enabled. `GEMM_FLOPS` uses
FP32 destination accumulation disabled and approximate math enabled, including
in its `oob` mode. Matching the implementation family alone does not make the
settings identical or guarantee matching throughput. See [the reference benchmark](../../tests/ttnn/unit_tests/benchmarks/test_benchmark.py).

Before allocating a case, the benchmark checks currently free, contiguous DRAM
per bank. The estimate includes rounding each of the three allocations to
whole tile pages per bank and 64 MiB of additional total headroom. A 32x32 tile
uses 2,048 bytes for BF16, 1,088 for BFP8 or 576 for BFP4; compressed sizes include
64 shared-exponent bytes. Insufficient space fails clearly and preserves
completed rows; shapes are not silently reduced
or omitted. The allocator remains authoritative for actual allocations.

Inputs use normal FP32 random samples rounded into BF16, generated in chunks of
16,777,216 elements. A reusable FP32 scratch buffer is at most 64 MiB; there is no
full-size FP32 input allocation. This avoids the slower direct BF16 random
generation path. Inputs are uploaded one at a time, releasing each full host
input after retaining the reference data needed for validation. The fixed seed
and chunk size make runs reproducible, but values differ from earlier
`torch_bfloat16` runs. CSV rows record the generation method and chunk size.
All pairs start from the same seeded BF16 host values; BFP8/BFP4 are quantized
by TTNN during conversion/upload.

Preparation messages show the start and host elapsed time for generating A/B,
TTNN conversion/upload calls, CPU references and output allocation. These stages
precede the `Validation:` print and all timed GEMMs. The full default sweep
generates about 476 GiB of BF16 host input data per precision pair, so preparation
and transfer costs can remain substantial even when GEMMs are fast. The three
pairs are processed sequentially, retaining only one case's device tensors.

Cases through S=2048 use a full FP32 CPU reference and full output readback.
Larger cases validate five 32x32 output tiles: the four
corners and center. For BFP8/BFP4, read back the corresponding A rows and B
columns from the device after quantization, then calculate FP32 references over
the complete K dimension. BF16 can use its exact host values directly.
Tile slicing/readback and all validation remain outside the measured intervals,
before warmup and after measurement.
Sampled validation checks 5,120 output elements; it is not full-output verification.
The limits above allow for the selected output precision and math fidelity.
BFP4 output rounding alone can exceed 20% RMSE against an FP32 reference:
the first on-card BFP4 cases measured roughly 20–21%. Its 30% limit accommodates
that coarse output precision while still rejecting large errors. This is a
benchmark correctness budget, not a guarantee of application-level accuracy.
`max_relative_rmse` and `precheck_relative_rmse` record the limit and observed
error before warmup; output is checked again after timing. These checks compare
against the stored input values and do not measure input-quantization loss
relative to the original BF16 data. A failed check stops the sweep.

The nine-scale sweep completed with both earlier 1x1 and out-of-box policies.
CPU checks verify manual blocking for every selected dtype across all shapes and
five grid sizes, including prime-partition cases, and preserve batching and
validation. The three-pair manual sweep still needs on-card validation across
all scales and shapes. The largest BF16 tensor alone is 22.78 GiB, so host staging and transfer buffers
still require substantial RAM.

## Saved results

Each invocation creates one directory with a readable New York timestamp:

```text
results/<run-id>/
  shapes.csv                       # shapes, precision pairs, FLOP budgets, tiled payloads
  samples.csv
  telemetry.csv                    # 10 ms power/current/clock samples, labelled by case and phase
  telemetry_limits.csv             # firmware limits read once per run
  precision_by_shape.png           # fixed-FLOP scales, with a curve per precision pair
  precision_by_grid.png            # fixed-FLOP scales' core-grid scaling comparisons
  precision_grid_aligned_by_*.png  # the same two views for grid-aligned twins
  profiler/                         # when profiling is enabled
    .logs/
      tracy_profile_log_host.tracy
      profile_log_device.csv
      cpp_device_perf_report.csv
    reports/<timestamp>/
      ops_perf_results_<timestamp>.csv
```

`gemm_bench.py` writes and flushes the host measurement after every batch. After a
successful run, `plot.py` matches each host row to the measured operations between
its start/end signposts in Tracy's standard report. It verifies the operation and
sample counts, unique execution IDs, participating cores, and matching case/batch
metadata before adding device columns to `samples.csv`. The CSV update is atomic;
a failure preserves the host CSV and profiler diagnostics and stops before plots.
No custom device-profiler collector is used.

The final CSV records both metrics explicitly:

| Column | Meaning |
|---|---|
| `host_time_us` | Synchronized host batch duration divided by matmul count |
| `host_tflops` | Useful FLOPs divided by host time |
| `device_kernel_time_us` | Mean device kernel duration from Tracy for that batch |
| `device_tflops` | Useful FLOPs divided by device kernel time |
| `core_count`, `device_samples`, `device_id` | Validated profiler metadata |
| `profiling_enabled` | Whether device profiling was collected |
| `work_scale`, `useful_flops` | Cohort scale S and the shape's actual FLOPs |
| `input_elements`, `output_elements`, `tensor_elements`, `logical_bytes` | Logical element counts and unbanked tiled payload for the selected dtype, including BFP exponents |
| `padded_m`, `padded_k`, `padded_n` | Actual padded tensor dimensions |
| `measurement_iterations`, `warmup_iterations` | Effective repetition counts for that cohort |
| `validation_mode`, `validation_elements` | Full-output or sampled-tile checks and number of checked elements |
| `dram_tensor_allocation_bytes`, `dram_free_bytes_before` | Estimated tile-page allocation and available DRAM before the case |
| `input_generation`, `input_generation_chunk_elements` | `torch_float32_chunked_to_bfloat16` and the maximum FP32 scratch element count; older runs used `torch_bfloat16` |
| `shape_family` / `source_shape` | `fixed_flops`, or `grid_aligned` with the fixed-FLOP shape it was derived from (`MxKxN`) |
| `blocking_policy` | `oob` (TTNN default, full grid), `auto_grid` (TTNN default, explicit grid) or `manual` (fixed reuse policy); older runs include `reuse` |
| `per_core_m_tiles`, `per_core_n_tiles`, `grid_padding_tiles` | Rounded per-core ownership and extra output tiles in partial edge blocks |
| `out_block_h_tiles`, `out_block_w_tiles`, `out_subblock_h_tiles`, `out_subblock_w_tiles`, `in0_block_w_tiles` | Effective output/register blocks and K chunk |
| `estimated_l1_buffer_bytes` | Principal buffer estimate excluding runtime/profiler reservations |
| `fp32_dest_acc_en`, `math_approx_mode`, `packer_l1_acc` | Numerical/accumulation settings |
| `max_relative_rmse`, `precheck_relative_rmse` | Correctness limit and observed error before warmup |

Tracy's operation report also records the effective program configuration.
Earlier out-of-box CSVs omit the local block sizes and L1 estimate.

With profiling disabled, host metrics are still recorded on every batch, the
device columns are empty, and no device plots are generated. Profiling enabled
requires device results for every
host batch; missing device measurements never fall back to host timing.

The host timer includes Python/TTNN submission and the wait for device completion.
Compilation, warmup, allocation, transfers, correctness checks, signposts, profiler
readback, and CSV writes remain outside it. Output storage is reused. The profiler
is drained after each case, outside timing, to support sweeps beyond its buffer
capacity. Default Tracy capture uses `-p` to avoid tracing every Python function;
standard C++ host/device profiling and the saved GUI capture remain available.

Device timing uses `DEVICE KERNEL DURATION [ns]`, covering the earliest kernel
start to the latest finish across participating cores/RISCs. It includes kernel
data movement and compute but excludes gaps between operations. Microseconds are
`mean(duration_ns) / 1000`; both throughput metrics use `2*M*K*N` useful FLOPs.
Our `host_time_us` is a batch measurement, distinct from Tracy's per-operation
`HOST DURATION [ns]`. Profiling can affect host timing; the host/device difference
does not isolate Python overhead.

The analysis rejects gross contradictions between device and synchronized host
time, including when reloading an already enriched CSV. Invalid measurements stop
analysis while preserving the host CSV and raw profiler artifacts.

After the run, the console shows median host/device timings and TFLOPS per case.
Both combined images show only device-kernel throughput, with a separate curve
for each dtype/fidelity pair in every panel:

- Shape panels compare all 13 shapes at a fixed allowed grid.
- Grid panels compare the cohort's cube across recorded allowed grids.

`BASELINE_SHAPE` and `BASELINE_GRID` in `plot.py` select those baselines. By default
they use the cohort's cube and largest recorded grid. Legacy files or subsets
without the cube use a largest-workload shape (the first on ties).
Each family/work scale occupies separate panels with its budget in the title,
so different FLOP budgets are not averaged together. Two combined images are
saved for the entire sweep, separating shape and core-grid scaling comparisons.
Single-pair runs retain filenames such as `BFLOAT16_HiFi4_by_shape.png`.
Earlier per-scale and mixed-comparison image files are retained but
are no longer generated.

Regenerate plots from the newest run without a device, or choose an explicit CSV:

```bash
source python_env/bin/activate
python research/gemm/plot.py
python research/gemm/plot.py path/to/samples.csv --output-dir path/to/plots
```

Replotting leaves the CSV unchanged unless `--update-csv` is supplied; the runner
uses that option to save the combined results. Raw per-operation records remain
in Tracy's report and are not duplicated in another custom CSV. Legacy host-only
`time_us`/`tflops` columns are recognized as host metrics. Older CSVs containing
`use_trace` are filtered to ordinary execution. A legacy run with a matching Tracy
report can also be analyzed directly. Use CSVs from passing runs.

The `.tracy` capture can be opened later in Tenstorrent's GUI. To also launch its
web viewer after a run:

```bash
TRACY_NO_WEB_SERVER=0 bash research/gemm/run_bench.sh --device-id 0
```

Tracy prints the viewer URL; remote access uses SSH forwarding of ports 8080 and
8081. See the [Tracy guide](https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tools/tracy_profiler.html).
The earlier `GEMM_DEVICE_TIMING` environment variable remains a compatibility alias
when `GEMM_TRACY` is unset. Previous results under `results/tracy/` and
`results/device_timing/` are retained; pass their CSV paths explicitly to replot.

Ordinary pytest discovery skips this benchmark unless
`TTNN_RUN_GEMM_BENCHMARK=1`. Use the runner to configure default profiling correctly.
