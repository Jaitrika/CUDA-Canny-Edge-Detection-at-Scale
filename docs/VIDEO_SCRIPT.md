# Video script (about 7 to 8 minutes)

Every number below comes from the Colab T4 run in `results/` (see the README
Results section). The only placeholder left is your name in section 1.
Explain the code in your own words; the "Say" text is a guide, not a script
to read word for word.

## Before recording

- **Colab, set up the demo first (not on camera).** Open
  `notebooks/colab_run.ipynb`, choose a T4 runtime and run only the cells
  under "Live demo": the setup cell clones the repository, builds with
  `make all`, fetches the data and copies six images into `demo_in/`. Then
  run the demo cell once to check it works and to warm up the session. You do
  **not** need to rerun `run.sh`.
- Open tabs: GitHub README, `src/canny_gpu.cu`, `src/main.cc`,
  `docs/NOTES.md`, the Colab notebook, and the GitHub folders
  `results/stages`, `results/images` and `results/charts`.
- Zoom the browser to about 125%.
- Mac: press Cmd+Shift+5, choose Record Entire Screen, set your microphone
  under Options.
- Read the code sections once so you can explain them in your own words.

## 1. Intro (0:00 to 0:40)

**Show:** README top: the title and the peppers before/after image.

**Say:** "Hi, I'm [your name]. My capstone is Canny edge detection at scale in
CUDA. It takes a folder of images, from 256 pixels up to 8K, and finds their
edges on the GPU. In this video I'll cover my goals, the kernels, a demo, the
results, the problems I hit, and what I'd do next."

## 2. Goals (0:40 to 1:20)

**Show:** README "Purpose" section.

**Say:** "I chose Canny because it is more than one filter. It has six stages
with very different behavior. Some are perfectly parallel, and one is
iterative, which is awkward on a GPU. I wanted to answer four questions. How
much faster is the GPU than one CPU thread? What do separable filters and
shared memory gain? Do multiple streams improve throughput? And does thread
block size matter?"

## 3. Pipeline (1:20 to 2:15)

**Show:** The Mermaid pipeline diagram in the README, then the stage images
grid further down (or `results/stages/sipi_4.2.07_1_gray.png` to
`..._6_edges.png` in order).

**Say:** "First the image becomes grayscale. Then a Gaussian blur removes
noise, because noise looks like edges. A Sobel filter measures how fast
brightness changes and in which direction. Non-maximum suppression thins
thick edges to one pixel by keeping only the local peak. A double threshold
marks pixels as strong, shown white here, or weak, shown gray. Finally,
hysteresis keeps a weak pixel only if it connects to a strong one. Each stage
is its own CUDA kernel, and the per-pixel math is shared with the CPU version
in `canny.h`, so both give the same answer."

## 4. Code: blur (2:15 to 3:20)

**Show:** `src/canny_gpu.cu`: first `c_weights` (the `__constant__` array)
near the top, then `BlurNaiveKernel`, then `BlurRowsSharedKernel`. Point at
`extern __shared__ unsigned char shared_mem[]`, the `for` loop that loads the
tile plus halo, and `__syncthreads()`.

**Say:** "The naive blur reads a full square of neighbors for every pixel.
With sigma 1.4 the radius is 5, so that is 121 reads. A Gaussian is
separable, so I can do a horizontal pass and then a vertical pass, which is
22 reads. In the shared memory version, each thread block first copies its
row of pixels, plus a border called the halo, into shared memory. Threads
that fall outside the image still help with the copy so that every thread
reaches __syncthreads. After that, threads read their neighbors from shared
memory instead of global memory. The weights are in constant memory because
every thread reads them and they never change."

## 5. Code: hysteresis and streams (3:20 to 4:40)

**Show:** `HysteresisKernel` in `src/canny_gpu.cu`, then the `do ... while`
loop in `GpuWorker::Process` that launches it. Then `src/main.cc`, function
`Run`: the `worker_loop` lambda with `next_job`, and the line that starts one
`std::thread` per worker.

**Say:** "Hysteresis was the interesting part. One kernel pass only spreads
an edge by about one pixel, a bit more depending on thread order. So the host
launches the kernel again and again. Each launch sets a changed flag if any
pixel changed, the host copies the flag back, and the loop stops when a pass
changes nothing. On a large image that took hundreds of passes. For batches,
each worker owns a CUDA stream, its own device buffers and pinned host
buffers, and runs on its own host thread, pulling the next image from a
shared atomic counter. I did that because waiting for the flag blocks the
host thread, and with one thread for all streams that wait would stall every
stream. Copies use pinned memory and cudaMemcpyAsync, so one worker's copies
can overlap another worker's kernels."

## 6. Live demo (4:40 to 5:50)

**Show:** Colab. Run these two cells live (the setup cell already ran before
recording):

```
!nvidia-smi
!cd canny && ./bin/canny --input demo_in --output demo_out --streams 4 --verify
```

`demo_in/` holds six images: three SIPI images (512x512, 512x512,
1024x1024) and one mosaic each at 1080p, 4K and 8K.

**Say:** "I'm on a Colab Tesla T4. I pass a whole folder of six images, from
512 pixels up to 8K, ask for four streams, and turn on verification. You can
see one run processing every image, with its size, its time and the number of
hysteresis passes. Verification runs the CPU version too and counts the
pixels that differ, here [read the number off the screen]. In my full
benchmark over 103 images, every image matched the CPU at 0.0000%."

**Show:** Run the last notebook cell to display the peppers input next to its
edge map.

## 7. Results (5:50 to 6:50)

**Show:** The README Results section, one chart at a time.

**Say:**
- "At 512 by 512 the GPU took 1.4 milliseconds against 25.8 on the CPU, about
  18 times faster. At 8K it took 341 milliseconds against 2,216, only 6.5
  times faster. The speedup peaks at 23 times for one-megapixel images and
  then falls, and the next chart shows why."
- "The slowest stage by far is hysteresis. At 8K it is 95 percent of GPU
  time: a median of about 500 passes at roughly 0.65 milliseconds each. The
  other four stages together are about 330 times faster than the CPU, but
  hysteresis on the GPU is actually 2.5 times slower than my CPU flood fill."
- "For the blur at 8K, naive took 8.5 milliseconds, separable 2.9, and shared
  memory 3.0. The biggest gain came from making the filter separable, almost
  3 times. Shared memory gave no measurable gain on top of that, probably
  because the T4's caches already serve those neighbor reads well."
- "With 1, 2, 4 and 8 streams, throughput was 123, 139, 134 and 135
  megapixels per second. Two streams gave 13 percent more, and after that it
  flattened."
- "For block size, 8 by 8, 16 by 16 and my default 32 by 8 were within
  measurement noise of each other, about 4 percent. 32 by 32 was 29 percent
  slower, because each hysteresis pass got slower with large blocks."

## 8. Challenges and lessons (6:50 to 7:30)

**Show:** `docs/NOTES.md`.

**Say:** "Three things I learned. First, I developed on a Mac with no NVIDIA
GPU, so I couldn't compile my CUDA code. I shared the per-pixel math with the
tested CPU version and emulated the shared-memory indexing on the CPU, and
the first build on Colab compiled and ran with identical output to the CPU.
Second, the iterative stage decides the speedup: hysteresis took 95 percent
of the time at 8K. Third, what surprised me: shared memory, the classic
optimization, gave nothing measurable for the blur on this GPU, while simply
making the filter separable gave almost 3 times."

## 9. Next steps (7:30 to 8:00)

**Show:** README.

**Say:** "Next I would cut the hysteresis passes by propagating edges inside
each tile in shared memory before going back to the host, since that is where
the time goes. I would also run this on video frames, split batches across
multiple GPUs, and compare my kernels with NVIDIA's NPP library. The code is
on GitHub. Thanks for watching."

## After recording

- Check the length is between 5 and 10 minutes.
- Upload to YouTube as **Unlisted**.
- Open the link in a private window to confirm it plays.
