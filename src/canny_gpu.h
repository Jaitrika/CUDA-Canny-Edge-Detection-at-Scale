// Copyright 2026 Jaitrika
//
// CUDA implementation of the Canny pipeline. One GpuWorker owns one CUDA
// stream plus its device and pinned host buffers; the batch driver runs one
// worker per host thread.

#ifndef SRC_CANNY_GPU_H_
#define SRC_CANNY_GPU_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/canny.h"

namespace canny {

// Returns "<device name> (compute X.Y, N MiB)" for device 0. Exits with a
// message if no CUDA device is available.
std::string GpuName();

// Copies the Gaussian weights to constant memory. Call once, before any
// worker runs. weights.size() must be at most 2 * kMaxRadius + 1.
void UploadGaussianWeights(const std::vector<float>& weights);

// Runs the pipeline on its own CUDA stream with reusable buffers.
class GpuWorker {
 public:
  GpuWorker();
  ~GpuWorker();
  GpuWorker(const GpuWorker&) = delete;
  GpuWorker& operator=(const GpuWorker&) = delete;

  // Makes sure the buffers can hold `pixels` pixels. Reallocates only when
  // the request is larger than what is already allocated.
  void Reserve(size_t pixels);

  // Processes one image and writes the 0/255 edge map to `edges`.
  // With `stage_timing`, per-stage times come from CUDA events on this
  // worker's stream; otherwise only timings->total_ms (host wall clock) is
  // set. If `stages` is not null, intermediate results are downloaded too.
  void Process(const Image& image, const Params& params, bool stage_timing,
               std::vector<uint8_t>* edges, Timings* timings, Stages* stages);

 private:
  // Launches the blur variant selected in `params` (gray_ -> blurred_).
  void LaunchBlur(const Params& params, int width, int height, dim3 grid,
                  dim3 block, int radius);

  // Frees every device and pinned host buffer.
  void FreeBuffers();

  static constexpr int kNumEvents = 8;

  cudaStream_t stream_ = nullptr;
  cudaEvent_t events_[kNumEvents] = {};
  size_t capacity_ = 0;  // Pixels the buffers can hold.

  // Device buffers, one per pipeline stage.
  uint8_t* rgb_ = nullptr;
  uint8_t* gray_ = nullptr;
  float* row_blur_ = nullptr;  // Horizontal pass result (separable/shared).
  uint8_t* blurred_ = nullptr;
  float* magnitude_ = nullptr;
  uint8_t* direction_ = nullptr;
  float* suppressed_ = nullptr;
  uint8_t* states_ = nullptr;
  uint8_t* edges_ = nullptr;
  int* changed_ = nullptr;

  // Pinned host buffers for asynchronous copies.
  uint8_t* host_rgb_ = nullptr;
  uint8_t* host_edges_ = nullptr;
  int* host_changed_ = nullptr;
};

}  // namespace canny

#endif  // SRC_CANNY_GPU_H_
