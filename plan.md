# plan.md: CUDA Canny Edge Detection at Scale

Instructions for Claude Code. Read the whole file, then work through the phases in order.

## 0. Context and constraints

- Course capstone: "CUDA at Scale for the Enterprise". Peer graded.
- Dev machine: MacBook Air (arm64). **No NVIDIA GPU, so CUDA cannot compile or run here.**
- Run machine: Google Colab with a T4 GPU runtime.
- Language: C++17 and CUDA. Python only for data preparation and plots.
- Template layout to follow: https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate
- Code must follow the Google C++ Style Guide.

**Rules**
1. Never invent timings, outputs, logs or problems. Numbers come only from files in `results/`. Until a run exists, write `TBD`.
2. Keep `docs/NOTES.md` as you go: each real problem, its cause and its fix. It feeds the "lessons learned" text.
3. Commit after each phase with a clear message. Do not push until the user says so.
4. Keep the code small and readable. The user has to explain it on video.

## Rubric mapping

| Rubric item | Weight | Satisfied by |
|---|---|---|
| Repo, README, CLI arguments, Google style, build and run files | 40% | Phases 1 to 4 |
| Proof of execution on many or large inputs | 20% | Phase 5: one run over a whole folder, up to 8K |
| Description: purpose, kernels, lessons | 20% | Phase 6 |
| 5 to 10 minute video | 20% | `docs/VIDEO_SCRIPT.md` |

## 1. What we are building

A command line program that runs Canny edge detection on a folder of images, on CPU or GPU, and benchmarks it.

Pipeline:

1. RGB to grayscale
2. Gaussian blur
3. Sobel gradient (magnitude and direction)
4. Non-maximum suppression
5. Double threshold
6. Hysteresis (iterative, until nothing changes)

Questions the experiments answer:

1. How much faster is the GPU than a single-threaded CPU, from 512x512 to 8K?
2. What do a separable filter and shared memory each gain for the blur?
3. Does processing several images on separate CUDA streams raise throughput?
4. How does thread block size affect run time?

## 2. Layout

```
.
├── README.md
├── INSTALL
├── LICENSE
├── Makefile
├── run.sh
├── .gitignore
├── bin/                 # build output (ignored)
├── data/                # input images (ignored, fetched by script)
├── lib/stb/             # stb_image.h, stb_image_write.h (vendored)
├── src/
│   ├── main.cc          # batch driver, worker threads, timing, CSV
│   ├── cli.h  cli.cc
│   ├── image_io.h  image_io.cc
│   ├── canny.h          # shared Params, Timings, Image types
│   ├── canny_cpu.h  canny_cpu.cc
│   └── canny_gpu.h  canny_gpu.cu
├── scripts/
│   ├── fetch_data.py
│   └── plot_results.py
├── notebooks/colab_run.ipynb
├── results/             # committed proof of execution
└── docs/                # NOTES.md, DESCRIPTION.md, VIDEO_SCRIPT.md
```

## 3. Specification

### CLI

| Flag | Default | Meaning |
|---|---|---|
| `--input PATH` | required | Image file or folder (png, jpg, pgm, ppm) |
| `--output DIR` | `results/images` | Where edge maps go |
| `--backend cpu\|gpu` | `gpu` | |
| `--blur naive\|separable\|shared` | `shared` | GPU blur variant: 2D, two 1D passes, two 1D passes with shared memory |
| `--sigma F` | `1.4` | Gaussian sigma |
| `--low F` / `--high F` | `50` / `100` | Hysteresis thresholds |
| `--streams N` | `1` | Worker count, each with its own stream and buffers |
| `--block WxH` | `32x8` | Thread block size |
| `--repeat N` | `5` | Timed repetitions, report the median |
| `--save-stages` | off | Write every intermediate stage as PNG |
| `--no-save` | off | Skip image writing during benchmarks |
| `--verify` | off | Also run the CPU path and report % of differing pixels |
| `--csv PATH` | none | Append results |
| `--help` | | Usage |

Reject unknown flags and bad values with a clear message and non-zero exit.

### Algorithm details (CPU and GPU must match exactly)

- Gray = round(0.299 R + 0.587 G + 0.114 B).
- Gaussian radius = ceil(3 * sigma), maximum 15, weights normalized. Borders clamp to edge. Naive 2D uses the outer product of the same weights.
- Sobel 3x3, L2 magnitude. Quantize direction to 4 bins by comparing |gy| with tan(22.5°)|gx| and tan(67.5°)|gx|. No atan2.
- NMS keeps a pixel if magnitude >= one neighbor and > the other along the gradient.
- States: 0 none, 1 weak, 2 strong. A weak pixel with a strong 8-neighbor becomes strong. Repeat until no change, then output 255 for strong only.
- Compile host code with `-ffp-contract=off` and device code with `--fmad=false` to limit CPU/GPU rounding differences.

### GPU requirements

- One kernel per stage. Gaussian weights in `__constant__` memory, uploaded once before workers start.
- Shared memory blur: load tile plus halo, `__syncthreads()`, then convolve. Handle image edges where the image size is not a multiple of the block.
- Hysteresis: the kernel sets a device "changed" flag; the host loops until it stays 0. Record the iteration count.
- Allocate device buffers once per worker and reuse them. Reallocate only when an image is larger.
- Use pinned host memory (`cudaMallocHost`) and `cudaMemcpyAsync` on the worker's stream.
- `--streams N`: N `std::thread` workers pull images from a shared queue. Each owns a stream and buffers. This is needed because the hysteresis loop synchronizes with the host, which would serialize streams driven by one thread.
- Check every CUDA call with a macro that prints file, line and error string.

### Timing

- Load all images into memory before timing, so PNG decoding is not measured.
- Do one untimed warm-up.
- Per stage times use CUDA events, only when `--streams 1`.
- Throughput uses wall clock around the whole processing phase.
- The CPU baseline is single threaded with `-O3`. Say so in the README.

CSV columns: `image,width,height,backend,blur,streams,block,gray_ms,blur_ms,sobel_ms,nms_ms,hysteresis_ms,transfer_ms,total_ms,hysteresis_iters,mismatch_pct`

Throughput CSV: `streams,images,megapixels,wall_ms,mpix_per_s`

### Log format

Every run prints GPU name, parameters, then one line per image, for example `[3/24] name.png 3840x2160 total=… ms iters=…`, then a summary. This proves one execution handled many inputs.

## 4. Phases

### Phase 1: scaffold and CPU path (on the Mac)

- Create the layout, `.gitignore`, `LICENSE` (MIT), vendor stb from https://github.com/nothings/stb.
- Write `cli`, `image_io`, `canny_cpu`, `main`.
- `make cpu` builds without CUDA (`-DNO_CUDA`).
- Check: runs on a test image and the edge map looks right (open it and look).

### Phase 2: data

`scripts/fetch_data.py`:
- Gets the USC SIPI "misc" volume from https://sipi.usc.edu/database/database.php?volume=misc (find the zip link on the page). Also accept `--zip PATH` for a manual download.
- Converts TIFF to PNG with Pillow (stb cannot read TIFF).
- Makes large inputs at 1920x1080, 3840x2160 and 7680x4320 by tiling several images into a mosaic.
- If the download fails, generate synthetic shapes with noise and say so in the log.
- Do not commit the SIPI originals; their copyright status is mostly unclear.

### Phase 3: GPU path

- Write `canny_gpu.h` and `canny_gpu.cu` per the spec.
- You cannot compile this on the Mac, so review it carefully: index bounds, halo handling, `__syncthreads`, stream use, cleanup.
- `Makefile` targets: `all` (nvcc), `cpu`, `lint`, `format`, `run`, `clean`. The binary is `bin/canny`. `fetch_data.py` writes all PNGs directly into `data/`.

### Phase 4: style and docs

- `clang-format --style=Google` on all source.
- `pip install cpplint`, then `cpplint --recursive --extensions=cc,cu,h --headers=h src`. Fix until clean.
- Google style points: `PascalCase` functions, `snake_case` variables, `kConstant`, trailing underscore on members, header guards, 80 columns, no exceptions, comments on every public function and kernel.
- `README.md`: purpose, pipeline diagram (Mermaid), requirements and versions, build, run, full CLI table, how the GPU is used (per kernel), results (TBD until run), repo layout, data credit.
- `INSTALL`: Colab steps and Linux with CUDA Toolkit steps.

### Phase 5: run on the GPU

`run.sh` does everything and stops on the first error (`set -euo pipefail`):
1. Write `nvidia-smi` and `nvcc --version` to `results/gpu_info.txt`.
2. `make all`.
3. Fetch data.
4. Experiments, all logged with `tee` to `results/logs/`:
   - A: CPU and GPU over all images, with `--verify`
   - B: blur `naive`, `separable`, `shared`
   - C: `--streams 1 2 4 8` over a batch of at least 100 images
   - D: block `8x8 16x16 32x8 32x16 32x32`
5. `--save-stages` for one small and one 4K image.
6. `scripts/plot_results.py` writes charts to `results/charts/`: time vs image size (CPU vs GPU, log scale), per stage breakdown, blur variants, throughput vs streams.
7. Zip `results/` to `proof_of_execution.zip`. Keep it under 50 MB (downscale large previews).

`notebooks/colab_run.ipynb` cells:

```
!nvidia-smi
!git clone <REPO_URL> canny && cd canny && bash run.sh
from google.colab import files
files.download('canny/proof_of_execution.zip')
```

Then stop and tell the user to push and run the notebook. If the build or run fails, the user pastes the error back; fix, commit, and repeat.

### Phase 6: after the user brings back the results

1. Unzip into the repo so `results/` is committed.
2. Check: mismatch percentage is near zero (investigate if above 0.5%), timings are plausible, edge images look right.
3. Fill the README results section from the CSVs and embed the charts and one before/after pair.
4. Fill the bracketed numbers in `docs/VIDEO_SCRIPT.md`, and change any sentence the data does not support.
5. Write `docs/DESCRIPTION.md` from the template below.

If a result is disappointing (for example streams or shared memory give little gain), report it as measured and explain the likely reason. Do not tune the comparison to flatter it.

**DESCRIPTION.md template** (about 250 words, first person, plain):

> **CUDA Canny Edge Detection at Scale**
>
> I built a command line tool that runs Canny edge detection on folders of images from 512x512 to 8K. I wanted to take a multi-stage pipeline, not a single filter, and find out where GPU time actually goes.
>
> The pipeline has CUDA kernels for grayscale conversion, Gaussian blur (naive, separable and shared memory versions), Sobel gradients, non-maximum suppression, thresholding and iterative hysteresis. Batches run on multiple CUDA streams, one host thread per stream. A single threaded CPU version serves as baseline and correctness check.
>
> **Results** (on [GPU]): [speedup at 8K]. [blur comparison]. [streams result]. CPU and GPU outputs differ in [x]% of pixels.
>
> **Challenges and lessons:** [3 real items from NOTES.md]
>
> **Next steps:** video input, multi-GPU, comparison against NPP.

## 5. Done checklist

- [ ] `make lint` is clean
- [ ] `bash run.sh` works on a fresh Colab runtime
- [ ] README has no TBD left
- [ ] `results/` has GPU info, logs, CSVs, charts, before/after images
- [ ] `proof_of_execution.zip` created
- [ ] Repo is public
