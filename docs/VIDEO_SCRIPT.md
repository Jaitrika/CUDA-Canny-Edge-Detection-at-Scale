# Video script (about 7 to 8 minutes)

Put this file in `docs/`. Record **after** the Colab run. Replace every [bracket] with your measured numbers, and change any sentence your results do not support.

## Before recording

- Open tabs: GitHub README, `src/canny_gpu.cu`, `src/main.cc`, Colab notebook (already run once), `results/images`, `results/charts`.
- Zoom the browser to about 125%.
- Mac: press Cmd+Shift+5, choose Record Entire Screen, set your microphone under Options.
- Read the code sections once so you can explain them in your own words.

## 1. Intro (0:00 to 0:40)

**Show:** README top, title and before/after image.

**Say:** "Hi, I'm [name]. My capstone is Canny edge detection at scale in CUDA. It takes a folder of images, from 512 pixels up to 8K, and finds their edges on the GPU. In this video I'll cover my goals, the kernels, a demo, the results, the problems I hit, and what I'd do next."

## 2. Goals (0:40 to 1:20)

**Show:** README purpose section.

**Say:** "I chose Canny because it is more than one filter. It has six stages with very different behavior. Some are perfectly parallel, and one is iterative, which is awkward on a GPU. I wanted to answer four questions. How much faster is the GPU than one CPU thread? What do separable filters and shared memory gain? Do multiple streams improve throughput? And does thread block size matter?"

## 3. Pipeline (1:20 to 2:15)

**Show:** Pipeline diagram, then the stage images in order (gray, blur, gradient, suppression, edges).

**Say:** "First the image becomes grayscale. Then a Gaussian blur removes noise, because noise looks like edges. A Sobel filter measures how fast brightness changes and in which direction. Non-maximum suppression thins thick edges to one pixel by keeping only the local peak. Two thresholds then mark pixels as strong or weak. Finally, hysteresis keeps a weak pixel only if it connects to a strong one. Each stage is its own CUDA kernel."

## 4. Code: blur (2:15 to 3:20)

**Show:** `canny_gpu.cu`, the naive blur, then the shared memory blur. Point at the shared array, the halo load, and `__syncthreads`.

**Say:** "The simple blur reads a full square of neighbors for every pixel. With sigma 1.4 the radius is 5, so that is 121 reads. A Gaussian is separable, so I can do a horizontal pass and then a vertical pass, which is 22 reads. In the shared memory version, each thread block first copies its tile, plus a border called the halo, into shared memory. After __syncthreads, threads reuse those values instead of going back to global memory. The weights are in constant memory because every thread reads them and they never change."

## 5. Code: hysteresis and streams (3:20 to 4:40)

**Show:** Hysteresis kernel and its host loop, then the worker function in `main.cc`.

**Say:** "Hysteresis was the interesting part. An edge can be thousands of pixels long, and one kernel pass only spreads it one step from neighbor to neighbor, or a little more depending on thread order. So the host launches the kernel repeatedly. Each launch sets a flag if anything changed, and the loop stops when nothing does. For batches, I use one host thread per CUDA stream, each with its own buffers. I did that because checking the flag makes the host wait, and with a single thread that wait would stall every stream. Copies use pinned memory and are asynchronous, so transfers can overlap with compute."

## 6. Live demo (4:40 to 5:50)

**Show:** Colab. Run these two cells live.

```
!nvidia-smi
!cd canny && ./bin/canny --input data --output demo_out --streams 4 --verify
```

(If you add `--blur`, `--sigma` or thresholds, mention them. Confirm the binary name matches your Makefile.)

**Say:** "I'm on a Colab [T4]. I pass a whole folder, ask for four streams, and turn on verification. You can see one run processing every image, with its size, time and hysteresis iterations. Verification runs the CPU version too and reports how many pixels differ, here [x]%."

**Show:** Display one input and its edge output side by side.

## 7. Results (5:50 to 6:50)

**Show:** The four charts, one at a time.

**Say:**
- "At 512 pixels the GPU took [x] ms against [y] on the CPU. At 8K it took [x] against [y], a [N] times speedup. [The gap grows with image size / describe what you see]."
- "For the blur, naive took [x] ms, separable [y], and shared memory [z]. [The biggest gain came from ...]."
- "The slowest stage was [stage]."
- "With 1, 2, 4 and 8 streams, throughput was [a, b, c, d] megapixels per second. [It improved / it flattened because the GPU was already busy]."
- "Best block size was [WxH], [how much it mattered]."

## 8. Challenges and lessons (6:50 to 7:30)

**Show:** `docs/NOTES.md`.

**Say:** "Three things I learned. First, [real problem from NOTES.md and how it was fixed]. Second, [real problem]. Third, [what surprised you in the results]."

## 9. Next steps (7:30 to 8:00)

**Show:** README.

**Say:** "Next I would run this on video frames, split batches across multiple GPUs, compare my kernels with NVIDIA's NPP library, and reduce hysteresis iterations by propagating inside each tile before returning to the host. The code is on GitHub. Thanks for watching."

## After recording

- Check the length is between 5 and 10 minutes.
- Upload to YouTube as **Unlisted**.
- Open the link in a private window to confirm it plays.
