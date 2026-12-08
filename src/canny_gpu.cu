// Copyright 2026 Jaitrika
//
// CUDA kernels for the Canny pipeline and the GpuWorker that drives them.
// Every stage is one kernel with one thread per pixel. The per-pixel math
// comes from canny.h, so it is identical to the CPU version.

#include "canny_gpu.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Checks the result of a CUDA call and exits with file, line and message.
#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    const cudaError_t cuda_check_error = (call);                           \
    if (cuda_check_error != cudaSuccess) {                                 \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(cuda_check_error));                  \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

namespace canny {
namespace {

// Gaussian weights. Every thread reads them and they never change during a
// run, so constant memory (cached, broadcast to a warp) is the right place.
__constant__ float c_weights[2 * kMaxRadius + 1];

// Default limit of dynamic shared memory per block.
constexpr size_t kMaxSharedBytes = 48 * 1024;

// Stage 1: RGB to gray, one thread per pixel.
__global__ void GrayKernel(const uint8_t* rgb, uint8_t* gray, int width,
                           int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const size_t i = static_cast<size_t>(y) * width + x;
  gray[i] = GrayFromRgb(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
}

// Stage 2, naive: full 2D convolution, (2r+1)^2 global reads per pixel.
__global__ void BlurNaiveKernel(const uint8_t* in, uint8_t* out, int width,
                                int height, int radius) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int dy = -radius; dy <= radius; ++dy) {
    const int sy = ClampInt(y + dy, 0, height - 1);
    for (int dx = -radius; dx <= radius; ++dx) {
      const int sx = ClampInt(x + dx, 0, width - 1);
      const float weight = c_weights[dy + radius] * c_weights[dx + radius];
      sum = sum + weight * static_cast<float>(in[sy * width + sx]);
    }
  }
  out[y * width + x] = RoundToByte(sum);
}

// Stage 2, separable, horizontal pass: 2r+1 global reads per pixel.
__global__ void BlurRowsKernel(const uint8_t* in, float* out, int width,
                               int height, int radius) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const int sx = ClampInt(x + k, 0, width - 1);
    sum = sum + c_weights[k + radius] * static_cast<float>(in[y * width + sx]);
  }
  out[y * width + x] = sum;
}

// Stage 2, separable, vertical pass: 2r+1 global reads per pixel.
__global__ void BlurColsKernel(const float* in, uint8_t* out, int width,
                               int height, int radius) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const int sy = ClampInt(y + k, 0, height - 1);
    sum = sum + c_weights[k + radius] * in[sy * width + x];
  }
  out[y * width + x] = RoundToByte(sum);
}

// Stage 2, shared memory, horizontal pass. Each block row first copies its
// blockDim.x pixels plus `radius` halo pixels on each side into shared
// memory, then every thread convolves from shared memory.
__global__ void BlurRowsSharedKernel(const uint8_t* in, float* out, int width,
                                     int height, int radius) {
  extern __shared__ unsigned char shared_mem[];  // Sized at launch.
  const int tile_w = blockDim.x + 2 * radius;
  uint8_t* row = shared_mem + threadIdx.y * tile_w;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  // Threads below the image still load a (clamped) row so that every thread
  // reaches __syncthreads(); they just do not write a result.
  const int sy = min(y, height - 1);
  // Image x of row[0]; negative for the first block (clamped below).
  const int x0 = static_cast<int>(blockIdx.x * blockDim.x) - radius;
  for (int i = threadIdx.x; i < tile_w; i += blockDim.x) {
    row[i] = in[sy * width + ClampInt(x0 + i, 0, width - 1)];
  }
  __syncthreads();
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    // row[threadIdx.x + radius] is pixel x, so this reads pixel x + k.
    const int tx = static_cast<int>(threadIdx.x) + radius + k;
    sum = sum + c_weights[k + radius] * static_cast<float>(row[tx]);
  }
  out[y * width + x] = sum;
}

// Stage 2, shared memory, vertical pass: a (blockDim.y + 2 radius) x
// blockDim.x tile of the horizontal result, then convolve down the columns.
__global__ void BlurColsSharedKernel(const float* in, uint8_t* out, int width,
                                     int height, int radius) {
  extern __shared__ unsigned char shared_mem[];  // Sized at launch.
  float* tile = reinterpret_cast<float*>(shared_mem);
  const int tile_h = blockDim.y + 2 * radius;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int sx = min(x, width - 1);  // Clamped, see BlurRowsSharedKernel.
  // Image y of tile row 0; negative for the first block (clamped below).
  const int y0 = static_cast<int>(blockIdx.y * blockDim.y) - radius;
  for (int j = threadIdx.y; j < tile_h; j += blockDim.y) {
    tile[j * blockDim.x + threadIdx.x] =
        in[ClampInt(y0 + j, 0, height - 1) * width + sx];
  }
  __syncthreads();
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    const int ty = static_cast<int>(threadIdx.y) + radius + k;
    sum = sum + c_weights[k + radius] * tile[ty * blockDim.x + threadIdx.x];
  }
  out[y * width + x] = RoundToByte(sum);
}

// Stage 3: Sobel gradient magnitude and quantized direction.
__global__ void SobelKernel(const uint8_t* in, float* magnitude,
                            uint8_t* direction, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  SobelAt(in, width, height, x, y, &magnitude[i], &direction[i]);
}

// Stage 4: non-maximum suppression, thins edges to one pixel.
__global__ void NmsKernel(const float* magnitude, const uint8_t* direction,
                          float* out, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  out[y * width + x] = NmsAt(magnitude, direction, width, height, x, y);
}

// Stage 5: double threshold into none / weak / strong.
__global__ void ThresholdKernel(const float* suppressed, uint8_t* states,
                                int width, int height, float low, float high) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  states[i] = ThresholdState(suppressed[i], low, high);
}

// Stage 6: one hysteresis pass. A weak pixel with a strong 8-neighbor becomes
// strong, and *changed is set so the host runs another pass. Pixels are
// updated in place: the only possible write is weak -> strong, so a thread
// that sees a neighbor's new value early only speeds up convergence.
__global__ void HysteresisKernel(uint8_t* states, int width, int height,
                                 int* changed) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  if (states[i] != kStateWeak) return;
  if (HasStrongNeighbor(states, width, height, x, y)) {
    states[i] = kStateStrong;
    *changed = 1;
  }
}

// Stage 6, last step: strong pixels become 255, everything else 0.
__global__ void FinalizeKernel(const uint8_t* states, uint8_t* edges,
                               int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  edges[i] = states[i] == kStateStrong ? 255 : 0;
}

// Milliseconds between two recorded events.
float EventMs(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

}  // namespace

std::string GpuName() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count == 0) {
    std::fprintf(stderr, "canny: error: no CUDA device found\n");
    std::exit(EXIT_FAILURE);
  }
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  char buffer[256];
  std::snprintf(buffer, sizeof(buffer), "%s (compute %d.%d, %zu MiB)",
                prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / (1024 * 1024));
  return buffer;
}

void UploadGaussianWeights(const std::vector<float>& weights) {
  if (weights.size() > 2 * kMaxRadius + 1) {
    std::fprintf(stderr, "canny: error: Gaussian kernel too large\n");
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaMemcpyToSymbol(c_weights, weights.data(),
                                weights.size() * sizeof(float)));
}

GpuWorker::GpuWorker() {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  for (cudaEvent_t& event : events_) CUDA_CHECK(cudaEventCreate(&event));
  CUDA_CHECK(cudaMalloc(&changed_, sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&host_changed_, sizeof(int)));
}

GpuWorker::~GpuWorker() {
  // Make sure no work is still using the buffers before freeing them.
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  FreeBuffers();
  CUDA_CHECK(cudaFree(changed_));
  CUDA_CHECK(cudaFreeHost(host_changed_));
  for (cudaEvent_t event : events_) CUDA_CHECK(cudaEventDestroy(event));
  CUDA_CHECK(cudaStreamDestroy(stream_));
}

void GpuWorker::FreeBuffers() {
  // cudaFree(nullptr) and cudaFreeHost(nullptr) are no-ops.
  CUDA_CHECK(cudaFree(rgb_));
  CUDA_CHECK(cudaFree(gray_));
  CUDA_CHECK(cudaFree(row_blur_));
  CUDA_CHECK(cudaFree(blurred_));
  CUDA_CHECK(cudaFree(magnitude_));
  CUDA_CHECK(cudaFree(direction_));
  CUDA_CHECK(cudaFree(suppressed_));
  CUDA_CHECK(cudaFree(states_));
  CUDA_CHECK(cudaFree(edges_));
  CUDA_CHECK(cudaFreeHost(host_rgb_));
  CUDA_CHECK(cudaFreeHost(host_edges_));
  rgb_ = gray_ = blurred_ = direction_ = states_ = edges_ = nullptr;
  row_blur_ = magnitude_ = suppressed_ = nullptr;
  host_rgb_ = host_edges_ = nullptr;
  capacity_ = 0;
}

void GpuWorker::Reserve(size_t pixels) {
  if (pixels <= capacity_) return;
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  FreeBuffers();
  CUDA_CHECK(cudaMalloc(&rgb_, 3 * pixels));
  CUDA_CHECK(cudaMalloc(&gray_, pixels));
  CUDA_CHECK(cudaMalloc(&row_blur_, pixels * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&blurred_, pixels));
  CUDA_CHECK(cudaMalloc(&magnitude_, pixels * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&direction_, pixels));
  CUDA_CHECK(cudaMalloc(&suppressed_, pixels * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&states_, pixels));
  CUDA_CHECK(cudaMalloc(&edges_, pixels));
  CUDA_CHECK(cudaMallocHost(&host_rgb_, 3 * pixels));
  CUDA_CHECK(cudaMallocHost(&host_edges_, pixels));
  capacity_ = pixels;
}

void GpuWorker::LaunchBlur(const Params& params, int width, int height,
                           dim3 grid, dim3 block, int radius) {
  switch (params.blur) {
    case BlurMode::kNaive:
      BlurNaiveKernel<<<grid, block, 0, stream_>>>(gray_, blurred_, width,
                                                   height, radius);
      break;
    case BlurMode::kSeparable:
      BlurRowsKernel<<<grid, block, 0, stream_>>>(gray_, row_blur_, width,
                                                  height, radius);
      CUDA_CHECK(cudaGetLastError());
      BlurColsKernel<<<grid, block, 0, stream_>>>(row_blur_, blurred_, width,
                                                  height, radius);
      break;
    case BlurMode::kShared: {
      const size_t rows_bytes = (block.x + 2 * radius) * block.y;
      const size_t cols_bytes =
          (block.y + 2 * radius) * block.x * sizeof(float);
      if (rows_bytes > kMaxSharedBytes || cols_bytes > kMaxSharedBytes) {
        std::fprintf(stderr,
                     "canny: error: block %ux%u with radius %d needs more "
                     "than 48 KiB of shared memory; use a smaller block\n",
                     block.x, block.y, radius);
        std::exit(EXIT_FAILURE);
      }
      BlurRowsSharedKernel<<<grid, block, rows_bytes, stream_>>>(
          gray_, row_blur_, width, height, radius);
      CUDA_CHECK(cudaGetLastError());
      BlurColsSharedKernel<<<grid, block, cols_bytes, stream_>>>(
          row_blur_, blurred_, width, height, radius);
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void GpuWorker::Process(const Image& image, const Params& params,
                        bool stage_timing, std::vector<uint8_t>* edges,
                        Timings* timings, Stages* stages) {
  const auto wall_start = std::chrono::steady_clock::now();
  const int width = image.width;
  const int height = image.height;
  const size_t pixels = static_cast<size_t>(width) * height;
  const int radius = GaussianRadius(params.sigma);
  Reserve(pixels);

  const dim3 block(params.block_x, params.block_y);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  // Records event `i` only when per-stage timing is on.
  auto mark = [&](int i) {
    if (stage_timing) CUDA_CHECK(cudaEventRecord(events_[i], stream_));
  };

  // Stage the input in pinned memory so the copy can be asynchronous.
  std::memcpy(host_rgb_, image.pixels.data(), 3 * pixels);
  mark(0);
  CUDA_CHECK(cudaMemcpyAsync(rgb_, host_rgb_, 3 * pixels,
                             cudaMemcpyHostToDevice, stream_));
  mark(1);
  GrayKernel<<<grid, block, 0, stream_>>>(rgb_, gray_, width, height);
  CUDA_CHECK(cudaGetLastError());
  mark(2);
  LaunchBlur(params, width, height, grid, block, radius);
  mark(3);
  SobelKernel<<<grid, block, 0, stream_>>>(blurred_, magnitude_, direction_,
                                           width, height);
  CUDA_CHECK(cudaGetLastError());
  mark(4);
  NmsKernel<<<grid, block, 0, stream_>>>(magnitude_, direction_, suppressed_,
                                         width, height);
  CUDA_CHECK(cudaGetLastError());
  mark(5);
  ThresholdKernel<<<grid, block, 0, stream_>>>(suppressed_, states_, width,
                                               height, params.low,
                                               params.high);
  CUDA_CHECK(cudaGetLastError());
  if (stages != nullptr) {
    stages->states.resize(pixels);
    CUDA_CHECK(cudaMemcpyAsync(stages->states.data(), states_, pixels,
                               cudaMemcpyDeviceToHost, stream_));
  }

  // Hysteresis: run passes until one pass changes nothing. Reading the flag
  // makes this host thread wait for the stream, which is why every stream
  // gets its own host thread.
  int iterations = 0;
  do {
    CUDA_CHECK(cudaMemsetAsync(changed_, 0, sizeof(int), stream_));
    HysteresisKernel<<<grid, block, 0, stream_>>>(states_, width, height,
                                                  changed_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_changed_, changed_, sizeof(int),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ++iterations;
  } while (*host_changed_ != 0);
  FinalizeKernel<<<grid, block, 0, stream_>>>(states_, edges_, width, height);
  CUDA_CHECK(cudaGetLastError());
  mark(6);
  CUDA_CHECK(cudaMemcpyAsync(host_edges_, edges_, pixels,
                             cudaMemcpyDeviceToHost, stream_));
  mark(7);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  edges->assign(host_edges_, host_edges_ + pixels);

  *timings = Timings();
  timings->hysteresis_iters = iterations;
  if (stage_timing) {
    timings->gray_ms = EventMs(events_[1], events_[2]);
    timings->blur_ms = EventMs(events_[2], events_[3]);
    timings->sobel_ms = EventMs(events_[3], events_[4]);
    timings->nms_ms = EventMs(events_[4], events_[5]);
    timings->hysteresis_ms = EventMs(events_[5], events_[6]);
    timings->transfer_ms =
        EventMs(events_[0], events_[1]) + EventMs(events_[6], events_[7]);
    timings->total_ms = EventMs(events_[0], events_[7]);
  } else {
    timings->total_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - wall_start)
                            .count();
  }

  if (stages != nullptr) {
    stages->gray.resize(pixels);
    stages->blurred.resize(pixels);
    stages->magnitude.resize(pixels);
    stages->suppressed.resize(pixels);
    CUDA_CHECK(cudaMemcpy(stages->gray.data(), gray_, pixels,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(stages->blurred.data(), blurred_, pixels,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(stages->magnitude.data(), magnitude_,
                          pixels * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(stages->suppressed.data(), suppressed_,
                          pixels * sizeof(float), cudaMemcpyDeviceToHost));
    stages->edges = *edges;
  }
}

}  // namespace canny
