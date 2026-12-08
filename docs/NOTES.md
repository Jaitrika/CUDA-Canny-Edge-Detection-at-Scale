# Development notes

Real problems hit while building this project: what happened, why, and the
fix. This feeds the "lessons learned" part of the README, DESCRIPTION.md and
the video. Entries are added as they happen; nothing here is hypothetical.

## Phase 1: CPU path (MacBook Air, no GPU)

### `--csv` failed when its folder did not exist
- **Problem:** the first test run printed
  `canny: error: cannot write .../test_out/cpu.csv` and exited with code 1.
- **Cause:** `std::ofstream` does not create missing parent folders, and the
  CSV is written before the edge maps (which already created their folder).
- **Fix:** `OpenCsv` in `src/main.cc` now creates the parent folder first.

### Design decision: CPU hysteresis uses a flood fill
- The spec says "repeat until no change". The GPU does exactly that, but on
  the CPU repeated full-image passes would make the baseline needlessly slow
  (an edge can need hundreds of passes). The CPU instead flood-fills from
  every strong pixel, which reaches the same fixed point in one pass. This
  keeps the CPU vs GPU comparison fair. The CPU reports `hysteresis_iters=0`.

## Phase 2: data

### The SIPI zip link is not a normal quoted link
- **Problem:** a first search of the page for `href="...zip"` found nothing.
- **Cause:** the page writes `<a href=misc.zip>` without quotes, as a
  relative URL.
- **Fix:** `fetch_data.py` matches quoted or unquoted `href` values and
  resolves them against the page URL (`https://sipi.usc.edu/database/misc.zip`).

### The "44 image" volume contains 39 images
- **Observation:** the page says 44 images, but the zip has 39 TIFFs
  (256x256, 512x512 and 1024x1024). SIPI withdrew five images (the page lists
  them). The smallest inputs are therefore 256x256, not 512x512.
- **Consequence:** to reach the 100+ images needed for the streams experiment,
  `fetch_data.py` adds 48 mosaics at 1920x1080, 12 at 3840x2160 and 4 at
  7680x4320, for 103 PNGs in `data/` (about 460 MB on disk).

## Phase 3: GPU path (written on the Mac, not yet compiled)

### CUDA code cannot be compiled or run on the development machine
- **Problem:** the MacBook Air has no NVIDIA GPU and no CUDA toolkit, so
  `canny_gpu.cu` is untested until the Colab run.
- **Mitigation:** the per-pixel math lives in `canny.h` and is shared with
  the CPU path, which is tested. The shared-memory blur's tile and halo
  indexing (the easiest part to get wrong) was checked by emulating both
  kernels block by block in plain C++ (load phase, then compute phase, as
  around `__syncthreads()`): 126 combinations of image size (1x1 up to
  257x129, including sizes that are not multiples of the block), block size
  (1x1 up to 1024x1) and sigma (0.5, 1.4, 5.0) all matched the CPU separable
  blur bit for bit.
- **Review fixes before the first compile:** the halo start
  `blockIdx.x * blockDim.x - radius` was computed in unsigned arithmetic
  (it only worked by wrap-around), so it is now cast to `int` first; the
  `extern __shared__` array moved from namespace scope into each kernel.

## Phase 4: style

### cpplint findings
- **Problem:** the first `make lint` (cpplint 2.0.2) reported 14 errors: 13
  `build/include_subdir` (project headers included as `"cli.h"` instead of
  with their folder) and one `build/include_what_you_use` for `min` in a
  kernel.
- **Fix:** project headers are now included as `"src/cli.h"` etc. and the
  Makefile uses `-I.` instead of `-Isrc`. The kernel uses the shared
  `ClampInt` helper instead of `min`, which also avoids calling a host-only
  `std::min` from device code. After `clang-format --style=Google` (23.1.5)
  and these fixes, `make lint` reports 0 errors, and the CPU edge maps are
  byte-identical to the ones from before the reformat.

## Phase 5: run script, charts, notebook (prepared on the Mac)

### Testing the chart and preview scripts without a GPU
- The plotting and preview scripts were exercised in a scratch folder with
  CSVs from the CPU binary standing in for the GPU files (those test numbers
  were thrown away; nothing in `results/` comes from them).
- **Found and fixed:** on the time-vs-size chart, labels at the line ends
  collided when the lines were close (the legend already names them, so they
  were removed) and the 1024x1024 / 1080p tick labels overlapped; the
  stage-breakdown legend listed stages in the reverse order of the stack.
- **Portability:** `run.sh` first used `stat -c` (GNU only) for the zip size
  and `ls | head` (can trip `pipefail`); replaced by `wc -c` and a bash glob.

## Phase 6: results from the Colab T4 run

### First GPU build and run
- The first `make all` on Colab (CUDA 13.0, g++ 13.3.0) compiled and the
  whole `run.sh` completed without code changes. The only output was a g++
  `-Wformat-truncation` warning for the `snprintf` into a 256-byte buffer in
  `GpuName`. It was harmless but noisy; `GpuName` now builds the string with
  `std::string` instead.

### Verification printed too few digits to prove zero
- **Problem:** `--verify` reported `mismatch=0.0000%` for all 103 images, but
  with four decimals one differing pixel in a 1080p image (0.000048%) would
  also print as 0.0000%. Only for images of at most 2 megapixels does the
  printout prove exactly zero.
- **Check:** the Mac CPU build was run over the same 103 inputs and its
  previews made with the same script; all 103 were byte-identical to the T4
  previews (the 39 SIPI ones at full resolution).
- **Fix:** `--verify` now also prints the exact count of differing pixels
  per image and in total. The committed logs predate this change.

### Hysteresis dominates GPU time
- At 8K, hysteresis needed a median of 498 passes (about 0.65 ms each,
  including the flag copy and stream synchronization) and was 95% of GPU
  time; it was 2.5x slower than the CPU flood fill. Images of the same size
  took very different times depending on their pass count (8K: 118.6 ms at
  157 passes, 388.9 ms at 555 passes). This is why the speedup falls from 23x
  at 1024x1024 to 6.5x at 8K.

### Shared memory gave no gain for the blur
- Separable vs naive: 2.9x faster at 8K. Shared vs separable: within noise
  (31.65 vs 31.46 ms summed over all images). Likely cause: the T4's caches
  already serve the separable kernels' neighbor reads; not profiled.

### Run-to-run noise is about 4%
- The default configuration ran once in each of the four experiments; the
  sum of per-image times varied from 2472.7 to 2574.2 ms (4.1%). Block sizes
  8x8, 16x16 and 32x8 are within that noise; 32x16 and 32x32 are clearly
  slower, with the same number of hysteresis passes but slower passes.
