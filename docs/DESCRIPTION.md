**CUDA Canny Edge Detection at Scale**

I built a command line tool that runs Canny edge detection on folders of images from 256x256 to 8K. I wanted to take a multi-stage pipeline, not a single filter, and find out where GPU time actually goes.

The pipeline has CUDA kernels for grayscale conversion, Gaussian blur (naive, separable and shared memory versions), Sobel gradients, non-maximum suppression, thresholding and iterative hysteresis. Batches run on multiple CUDA streams, one host thread per stream. A single threaded CPU version serves as baseline and correctness check.

**Results** (on a Tesla T4, 103 images): the GPU was 6.5x faster than one CPU thread at 8K (341 vs 2216 ms) and up to 23x faster at 1024x1024; over the whole folder it was 9.7x faster. Making the blur separable made it 2.9x faster, but shared memory gave no measurable gain on top. Two streams raised throughput by 13% (123 to 139 megapixels/s); four and eight did not help further. CPU and GPU outputs differ in 0% of pixels.

**Challenges and lessons:** First, I developed on a Mac without an NVIDIA GPU, so I shared the per-pixel math with the tested CPU code and emulated the shared-memory indexing on the CPU; the first Colab build ran and matched the CPU exactly. Second, hysteresis needs hundreds of passes on large images and took 95% of GPU time at 8K, while the other stages were 145x to 419x faster than the CPU. Third, block size mattered mainly through hysteresis: 32x32 blocks were 29% slower than 32x8.

**Next steps:** tile-local hysteresis to cut passes, video input, multi-GPU, comparison against NPP.
