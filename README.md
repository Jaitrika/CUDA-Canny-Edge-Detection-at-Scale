# CUDA Canny Edge Detection at Scale

A command line tool that runs Canny edge detection on a whole folder of
images, from 256x256 up to 8K (7680x4320), on the CPU or on an NVIDIA GPU,
and benchmarks every stage. Capstone project for *CUDA at Scale for the
Enterprise*.

> Before/after example: **TBD** (added after the GPU run).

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
| CUDA Toolkit (`nvcc`) | 11.x or 12.x (exact Colab versions are recorded in `results/gpu_info.txt` after the run: TBD) |
| C++ compiler | GCC 9+ or Clang 10+, C++17 |
| GNU make | any |
| Python 3.8+ | Pillow and NumPy (data), Matplotlib (charts) |
| Optional | `cpplint`, `clang-format` for `make lint` / `make format` |

The CPU-only build (`make cpu`) needs no CUDA. It was developed and tested on
macOS (Apple clang 21, arm64). The GPU build was written there but can only
be compiled and run on an NVIDIA machine (see [INSTALL](INSTALL)).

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
with a T4 runtime and run all cells.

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

Example log (format only, not a measurement):

```
Device: <GPU name> (compute X.Y, N MiB)
Params: backend=gpu blur=shared sigma=1.40 radius=5 low=50.0 high=100.0 streams=4 block=32x8 repeat=5
Input: data (103 images, ... megapixels)
[1/103] mosaic_1080p_00.png 1920x1080 total=... ms iters=...
...
Summary: 103 images x 5 repeats = ... megapixels in ... ms wall (... megapixels/s); ...
```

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

**TBD.** This section is filled in from the CSVs in `results/` after the run
on Colab: GPU vs CPU time by image size, per-stage breakdown, blur variants,
throughput vs streams and block size, CPU/GPU mismatch, and charts from
`results/charts/`.

## Lessons learned

Real problems and fixes are logged in [`docs/NOTES.md`](docs/NOTES.md).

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
