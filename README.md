# CUDA Canny Edge Detection at Scale

A command line tool that runs Canny edge detection on a whole folder of
images, from 256x256 up to 8K (7680x4320), on the CPU or on an NVIDIA GPU,
and benchmarks every stage. Capstone project for *CUDA at Scale for the
Enterprise*.

![Peppers (SIPI 4.2.07) and its edge map computed on a Tesla T4](results/images/before_after_sipi_4.2.07.png)

**In one line:** on a Tesla T4, the GPU version is 6.5x to 23x faster per
image than one CPU thread and its edge maps match the CPU's exactly, but 95%
of its time at 8K goes into one stage: iterative hysteresis.
[Full results below](#results).

## Purpose

Canny is not a single filter. It is a pipeline of six stages with very
different behavior on a GPU: most are perfectly parallel, but hysteresis is
iterative and needs the host in the loop. The project answers four
questions:

1. How much faster is the GPU than a single-threaded CPU, from small images
   to 8K?
2. What do a separable filter and shared memory each gain for the blur?
3. Does processing several images on separate CUDA streams raise throughput?
4. How does thread block size affect run time?

## Pipeline

```mermaid
flowchart LR
    A[RGB image] --> B[1. Grayscale]
    B --> C[2. Gaussian blur<br/>naive / separable / shared]
    C --> D[3. Sobel<br/>magnitude + direction]
    D --> E[4. Non-maximum<br/>suppression]
    E --> F[5. Double<br/>threshold]
    F --> G[6. Hysteresis<br/>repeat until no change]
    G --> H[Edge map]
```

| Stage | What it does |
|---|---|
| Grayscale | `round(0.299 R + 0.587 G + 0.114 B)` |
| Gaussian blur | Radius `ceil(3 sigma)` (max 15), normalized weights, clamp-to-edge borders |
| Sobel | 3x3 gradients, L2 magnitude, direction quantized to 4 bins by comparing `|gy|` with `tan(22.5°)|gx|` and `tan(67.5°)|gx|` (no `atan2`) |
| Non-maximum suppression | Keeps a pixel if it is `>` the neighbor behind and `>=` the neighbor ahead along the gradient |
| Double threshold | Strong if `>= --high`, weak if `>= --low` |
| Hysteresis | A weak pixel with a strong 8-neighbor becomes strong, repeated until nothing changes; output 255 for strong pixels only |

The CPU and GPU produce the same edge maps: the per-pixel math lives in
[`src/canny.h`](src/canny.h) and is compiled for both, and fused
multiply-add is disabled on both sides (`-ffp-contract=off`,
`--fmad=false`) so they round identically. `--verify` measures the
difference.

## Requirements

| Tool | Version |
|---|---|
| NVIDIA GPU + driver | Any CUDA-capable GPU; developed for a Colab **T4** (compute 7.5) |
| CUDA Toolkit (`nvcc`) | 11.x or newer; tested with **CUDA 13.0** (nvcc V13.0.88, driver 580.82.07) |
| C++ compiler | GCC 9+ or Clang 10+, C++17; tested with g++ 13.3.0 (Colab) and Apple clang 21 (CPU build) |
| GNU make | any |
| Python 3.8+ | Pillow and NumPy (data), Matplotlib (charts); tested with Python 3.13.16 on Colab |
| Optional | `cpplint`, `clang-format` for `make lint` / `make format` |

The exact GPU and toolchain of the measured run are in
[`results/gpu_info.txt`](results/gpu_info.txt). The CPU-only build
(`make cpu`) needs no CUDA; it was developed and tested on macOS (Apple
clang 21, arm64). The GPU build needs an NVIDIA machine (see
[INSTALL](INSTALL)); Google Colab with a T4 works.

## Build

```bash
make            # GPU build -> bin/canny   (default ARCH=sm_75 for a T4)
make ARCH=sm_86 # another GPU architecture
make cpu        # CPU-only build, no CUDA -> bin/canny_cpu
make lint       # cpplint, Google C++ style
make format     # clang-format --style=Google
make clean
```

## Run

```bash
python3 scripts/fetch_data.py          # 103 PNGs into data/
./bin/canny --input data --output results/images
./bin/canny --input data --streams 4 --verify --no-save
./bin/canny --input data/sipi_4.2.07.png --save-stages
bash run.sh                            # every experiment, charts and the proof zip
```

On Google Colab, open [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb)
with a T4 runtime and run all cells. The notebook in this repository is saved
with the outputs of the measured run (the same run as `results/`), including
a run over all 103 images with `--streams 4 --verify`.

## Command line

| Flag | Default | Meaning |
|---|---|---|
| `--input PATH` | required | Image file or folder (png, jpg, pgm, ppm) |
| `--output DIR` | `results/images` | Where edge maps go (`<name>_edges.png`) |
| `--backend cpu\|gpu` | `gpu` | Implementation to use |
| `--blur naive\|separable\|shared` | `shared` | GPU blur: 2D, two 1D passes, two 1D passes with shared memory. The CPU runs the naive or the separable math. |
| `--sigma F` | `1.4` | Gaussian sigma, `0 < F <= 5` |
| `--low F` / `--high F` | `50` / `100` | Hysteresis thresholds (on the Sobel magnitude scale) |
| `--streams N` | `1` | GPU worker count, each with its own host thread, CUDA stream and buffers (1 to 64; the CPU backend needs 1) |
| `--block WxH` | `32x8` | Thread block size, `W*H <= 1024` |
| `--repeat N` | `5` | Timed repetitions per image; the median is reported |
| `--save-stages` | off | Also write every intermediate stage as PNG |
| `--no-save` | off | Do not write edge maps (for benchmarks) |
| `--verify` | off | Also run the CPU version and report the % of differing pixels |
| `--csv PATH` | none | Append one row per image to `PATH`, and one throughput row to `PATH` with `_throughput` before the extension |
| `--help` | | Usage |

Unknown flags and bad values print a message and exit with code 2.

Excerpt from the real run ([`results/logs/a_gpu.log`](results/logs/a_gpu.log)):

```
$ ./bin/canny --backend gpu --input data --output out/edges --verify --csv results/csv/a_gpu.csv
Device: Tesla T4 (compute 7.5, 14912 MiB)
Params: backend=gpu blur=shared sigma=1.40 radius=5 low=50.0 high=100.0 streams=1 block=32x8 repeat=5
Input: data (103 images, 341.61 megapixels)
[1/103] mosaic_1080p_00.png 1920x1080 total=6.877 ms iters=76 mismatch=0.0000%
...
[61/103] mosaic_8k_00.png 7680x4320 total=380.006 ms iters=559 mismatch=0.0000%
[62/103] mosaic_8k_01.png 7680x4320 total=118.593 ms iters=157 mismatch=0.0000%
...
[103/103] sipi_ruler.512.png 512x512 total=0.221 ms iters=3 mismatch=0.0000%
Summary: 103 images x 5 repeats = 1708.03 megapixels in 13766.7 ms wall (124.1 megapixels/s); sum of per-image medians 2472.7 ms
Verify: max mismatch vs CPU 0.0000% of pixels
```

Since that run, `--verify` also prints the exact number of differing pixels,
e.g. `mismatch=0.0000% (0 px)`, because a percentage with four decimals
cannot show a handful of pixels in a large image.

## How the GPU is used

Every stage is its own kernel with one thread per pixel, launched on the
worker's stream with a 2D grid of `--block` sized blocks
([`src/canny_gpu.cu`](src/canny_gpu.cu)).

| Kernel | Memory use | Notes |
|---|---|---|
| `GrayKernel` | global | RGB to gray |
| `BlurNaiveKernel` | global + `__constant__` weights | `(2r+1)^2` reads per pixel (121 for sigma 1.4) |
| `BlurRowsKernel`, `BlurColsKernel` | global + `__constant__` | Separable: `2(2r+1)` reads per pixel (22 for sigma 1.4); the horizontal pass writes floats |
| `BlurRowsSharedKernel`, `BlurColsSharedKernel` | `__shared__` tile + halo, `__constant__` | Each block loads its tile plus a `radius` wide halo once, `__syncthreads()`, then all taps read shared memory. Threads outside the image still help load so every thread reaches the barrier. |
| `SobelKernel` | global | Magnitude (float) and direction bin (byte) |
| `NmsKernel` | global | Compares with the two neighbors along the gradient |
| `ThresholdKernel` | global | none / weak / strong |
| `HysteresisKernel` | global, in place | Sets a device `changed` flag; the host relaunches until a pass changes nothing and records the pass count (`iters`) |
| `FinalizeKernel` | global | Strong to 255, else 0 |

Host side:

- The Gaussian weights are uploaded to `__constant__` memory once, before the
  workers start.
- Each `GpuWorker` owns a CUDA stream, its device buffers (allocated once for
  the largest image and reused) and pinned host buffers (`cudaMallocHost`)
  for `cudaMemcpyAsync`.
- `--streams N` starts N `std::thread` workers that pull images from a shared
  queue. One host thread per stream is needed because the hysteresis loop
  waits for its stream after every pass; a single host thread driving several
  streams would serialize them at that point.
- Every CUDA call goes through `CUDA_CHECK`, which prints file, line and the
  error string and exits.

## Timing method

- All images are decoded into memory before timing starts; PNG decoding and
  writing are never timed.
- One untimed warm-up per worker.
- Each image is processed `--repeat` times; the log and CSV report the median.
- With `--streams 1`, per-stage GPU times come from CUDA events on the
  worker's stream. `transfer_ms` is the host-to-device plus device-to-host
  copy time and `total_ms` covers copies and all kernels. With more streams,
  per-stage times are `NA` and `total_ms` is host wall clock per image.
- Throughput is wall clock around the whole processing phase:
  `megapixels processed (images x repeats) / wall time`.
- The CPU baseline is **single threaded**, compiled with `-O3`. Its
  hysteresis is a flood fill from strong pixels, which reaches the same
  result as repeated passes in one pass (so it reports `iters=0`); this keeps
  the baseline fair.

CSV columns:
`image,width,height,backend,blur,streams,block,gray_ms,blur_ms,sobel_ms,nms_ms,hysteresis_ms,transfer_ms,total_ms,hysteresis_iters,mismatch_pct`.
Throughput CSV: `streams,images,megapixels,wall_ms,mpix_per_s`.

## Results

One run of `run.sh` on Google Colab, **Tesla T4** (compute 7.5, 15 GB),
CUDA 13.0, g++ 13.3.0 with `-O3`. Input: all **103 images** in `data/`
(39 SIPI images of 256x256 to 1024x1024, 48 at 1920x1080, 12 at 3840x2160,
4 at 7680x4320; 341.6 megapixels), each processed 5 times. Times are the
median of the 5 repetitions; per-size values are the median over the images
of that size. Everything below comes from the files in
[`results/`](results/): logs in `results/logs/`, raw CSVs and summary tables
in `results/csv/`, charts in `results/charts/`, edge-map previews of all 103
images in `results/images/` and stage images in `results/stages/`.

**Run-to-run noise.** The default configuration (shared blur, 32x8 blocks,
1 stream) was measured four times, once in each experiment. The sum of
per-image times ranged from 2472.7 to 2574.2 ms, a 4.1% spread, so
differences smaller than about 4% below are not meaningful.

### Correctness

`--verify` ran the CPU version on all 103 images and compared edge maps
([`a_gpu.log`](results/logs/a_gpu.log)): every image reports
`mismatch=0.0000%`. For the 39 SIPI images (at most 1024x1024) that means
exactly zero differing pixels; for the larger mosaics the four-decimal
percentage could hide a few pixels. As an extra check, the CPU build on a
Mac (arm64) was run over the same inputs and its previews compared with the
T4 previews in `results/images/`: all 103 are byte-identical (the 39 SIPI
ones at full resolution, the mosaics after downscaling). `--verify` now also
prints the exact pixel count.

### 1. GPU vs single-threaded CPU

![CPU vs GPU time by image size](results/charts/time_vs_size.png)

| Size | Images | CPU (ms) | GPU (ms) | Speedup | Hysteresis passes (median) |
|---|---:|---:|---:|---:|---:|
| 256x256 | 14 | 4.15 | 0.62 | 6.7x | 34 |
| 512x512 | 22 | 25.75 | 1.44 | 17.9x | 56 |
| 1024x1024 | 3 | 74.95 | 3.22 | 23.3x | 84 |
| 1920x1080 | 48 | 135.07 | 7.37 | 18.3x | 121 |
| 3840x2160 | 12 | 555.59 | 68.91 | 8.1x | 364 |
| 7680x4320 | 4 | 2216.20 | 341.47 | 6.5x | 498 |

GPU times include the host-to-device and device-to-host copies. Over the
whole folder, the GPU took 2472.7 ms (sum of per-image medians) against
24037.7 ms on the CPU, **9.7x**; batch throughput was 124.1 against 13.1
megapixels/s.

The speedup rises to 23x at 1024x1024 and then *falls* for larger images.
The reason is hysteresis, not the parallel stages:

### 2. Where the time goes

![Share of GPU time per stage](results/charts/stage_breakdown.png)

Median per-stage times at 7680x4320:

| Stage | CPU (ms) | GPU (ms) | GPU speedup |
|---|---:|---:|---:|
| Grayscale | 97.97 | 0.68 | 145x |
| Gaussian blur (separable / shared) | 1235.48 | 2.95 | 419x |
| Sobel | 430.98 | 1.11 | 389x |
| Non-maximum suppression | 313.83 | 1.52 | 207x |
| Threshold + hysteresis | 129.03 | 324.57 | **0.4x** (GPU slower) |
| Transfers (H2D + D2H) | n/a | 10.63 | |

The four parallel stages together are about 330x faster on the GPU
(6.25 ms against 2078 ms). Hysteresis is the opposite: the GPU needs one
kernel launch and one host synchronization per pass, and an 8K image needed
a median of 498 passes at about 0.65 ms each, so hysteresis is **95% of GPU
time at 8K** (324.6 of 341.5 ms) and is 2.5x slower than the CPU's one-pass
flood fill. GPU time follows the pass count more than the image size: the
four 8K mosaics took 118.6, 302.9, 380.0 and 388.9 ms with 157, 440, 559 and
555 passes.

### 3. Blur variants

![Blur variants](results/charts/blur_variants.png)

| Size | Naive 2D (ms) | Separable (ms) | Shared memory (ms) |
|---|---:|---:|---:|
| 256x256 | 0.024 | 0.010 | 0.010 |
| 512x512 | 0.072 | 0.023 | 0.023 |
| 1024x1024 | 0.264 | 0.095 | 0.099 |
| 1920x1080 | 0.522 | 0.194 | 0.191 |
| 3840x2160 | 2.102 | 0.732 | 0.751 |
| 7680x4320 | 8.522 | 2.937 | 3.003 |

Making the filter separable (121 to 22 reads per pixel at sigma 1.4) made
the blur **2.9x faster** at 8K. Shared memory gave **no measurable gain** on
top of that (90.21, 31.46 and 31.65 ms summed over all images). The likely
reason is that the separable kernels' neighboring reads are already served
well by the T4's L1/L2 caches, so explicit tiling only adds the halo loads
and a `__syncthreads()`; this was not profiled. Either way the blur is only
about 1% of total GPU time over all images (31.65 of 2514.0 ms with shared
memory), so the choice barely changes end-to-end time.

### 4. Streams

![Throughput vs streams](results/charts/throughput_streams.png)

| Streams | Wall time (ms) | Throughput (megapixels/s) | vs 1 stream |
|---:|---:|---:|---:|
| 1 | 13928.1 | 122.6 | |
| 2 | 12294.0 | 138.9 | +13.3% |
| 4 | 12737.6 | 134.1 | +9.3% |
| 8 | 12656.0 | 135.0 | +10.1% |

Two streams raised throughput by 13%; more streams did not help further.
A plausible explanation is that a second stream fills the gaps while the
other worker's host thread waits on its hysteresis flag, and after that the
GPU is busy enough that extra streams only add contention; this was not
profiled. (With more than one stream, per-image times in the CSV are wall
clock and include waiting for the other workers, so only throughput is
comparable here.)

### 5. Thread block size

![Block size](results/charts/block_size.png)

| Block | Sum of per-image times (ms) | Hysteresis passes (all images) | 8K time per pass (ms) |
|---|---:|---:|---:|
| 8x8 | 2511.4 | 15285 | 0.680 |
| 16x16 | 2655.5 | 15321 | 0.711 |
| 32x8 (default) | 2574.2 | 14890 | 0.700 |
| 32x16 | 2955.5 | 15114 | 0.795 |
| 32x32 | 3309.3 | 15149 | 0.892 |

8x8, 32x8 and 16x16 are within run-to-run noise of each other. 32x16 and
32x32 are clearly slower (+15% and +29% against 32x8). The number of
hysteresis passes is about the same for every block size, and the other
stages together take 179 to 193 ms for every block, so the difference comes
from each hysteresis pass being slower with large blocks. Why was not
profiled.

### Stage images

Every stage for one image (512x512 and 4K versions in
[`results/stages/`](results/stages/)): gray, blur, gradient magnitude,
non-maximum suppression, double threshold (gray = weak, white = strong) and
final edges.

| | | |
|---|---|---|
| ![gray](results/stages/sipi_4.2.07_1_gray.png) | ![blur](results/stages/sipi_4.2.07_2_blur.png) | ![gradient](results/stages/sipi_4.2.07_3_gradient.png) |
| ![nms](results/stages/sipi_4.2.07_4_nms.png) | ![threshold](results/stages/sipi_4.2.07_5_threshold.png) | ![edges](results/stages/sipi_4.2.07_6_edges.png) |

A 4K mosaic and its edges:

![4K before/after](results/images/before_after_mosaic_4k_00.png)

## Lessons learned

- **The iterative stage decides the speedup.** Grayscale, blur, Sobel and
  non-maximum suppression are 145x to 419x faster on the GPU at 8K, but hysteresis needs hundreds of
  launch-and-synchronize passes on large images and ends up slower than a
  simple CPU flood fill. Propagating inside each tile in shared memory before
  returning to the host should cut the pass count.
- **Classic optimizations need measuring.** Separable filtering gave a clear
  2.9x; shared-memory tiling gave nothing measurable on this GPU.
- **Exact CPU/GPU agreement is achievable** when both sides share the
  per-pixel code and fused multiply-add is turned off on both
  (`-ffp-contract=off`, `--fmad=false`).
- **Developing CUDA without a GPU** worked by keeping the GPU code small,
  sharing the math with the tested CPU path and emulating the shared-memory
  indexing on the CPU; the first Colab build compiled and ran without
  changes.

The full log of problems and fixes is in [`docs/NOTES.md`](docs/NOTES.md),
and a short description is in [`docs/DESCRIPTION.md`](docs/DESCRIPTION.md).

## Repository layout

```
.
├── README.md, INSTALL, LICENSE, Makefile, run.sh
├── lib/stb/             stb_image.h, stb_image_write.h (vendored)
├── src/
│   ├── main.cc          batch driver, worker threads, timing, CSV
│   ├── cli.h  cli.cc    command line parsing
│   ├── image_io.h/.cc   loading, saving, stage images
│   ├── canny.h          shared types and per-pixel math (host + device)
│   ├── canny_cpu.h/.cc  single-threaded CPU pipeline
│   └── canny_gpu.h/.cu  CUDA kernels and GpuWorker
├── scripts/
│   ├── fetch_data.py    SIPI download, TIFF to PNG, 1080p/4K/8K mosaics
│   ├── plot_results.py  charts from the CSVs
│   └── make_previews.py downscaled previews and before/after pairs
├── notebooks/colab_run.ipynb
├── results/             proof of execution (logs, CSVs, charts, images)
└── docs/                NOTES.md, DESCRIPTION.md, VIDEO_SCRIPT.md
```

`bin/`, `build/` and `data/` are generated and not committed.

## Data and credits

- Input images: the *Miscellaneous* volume of the
  [USC-SIPI Image Database](https://sipi.usc.edu/database/database.php?volume=misc)
  (39 images, 256x256 to 1024x1024), downloaded by
  `scripts/fetch_data.py`. The 1080p, 4K and 8K inputs are mosaics of those
  images. The originals are not redistributed here because the copyright
  status of most of them is unclear. If the download fails, the script
  generates synthetic images instead and says so in its log.
- [stb_image and stb_image_write](https://github.com/nothings/stb) by Sean
  Barrett (public domain / MIT), vendored in `lib/stb/`.

## License

MIT, see [LICENSE](LICENSE).
