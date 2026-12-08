// Copyright 2026 Jaitrika

#include "src/canny_cpu.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <vector>

namespace canny {
namespace {

using Clock = std::chrono::steady_clock;

// Milliseconds elapsed since `start`.
double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// Stage 1: RGB to gray.
void Grayscale(const Image& image, std::vector<uint8_t>* gray) {
  const size_t n = static_cast<size_t>(image.width) * image.height;
  const uint8_t* rgb = image.pixels.data();
  for (size_t i = 0; i < n; ++i) {
    (*gray)[i] = GrayFromRgb(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
  }
}

// Stage 2a: naive 2D Gaussian blur using the outer product of the weights.
void BlurNaive(const std::vector<uint8_t>& in, int width, int height,
               const std::vector<float>& w, std::vector<uint8_t>* out) {
  const int r = static_cast<int>(w.size()) / 2;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int dy = -r; dy <= r; ++dy) {
        const int sy = ClampInt(y + dy, 0, height - 1);
        for (int dx = -r; dx <= r; ++dx) {
          const int sx = ClampInt(x + dx, 0, width - 1);
          const float weight = w[dy + r] * w[dx + r];
          sum = sum + weight * static_cast<float>(in[sy * width + sx]);
        }
      }
      (*out)[y * width + x] = RoundToByte(sum);
    }
  }
}

// Stage 2b: separable Gaussian blur, a horizontal then a vertical pass.
void BlurSeparable(const std::vector<uint8_t>& in, int width, int height,
                   const std::vector<float>& w, std::vector<float>* tmp,
                   std::vector<uint8_t>* out) {
  const int r = static_cast<int>(w.size()) / 2;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int k = -r; k <= r; ++k) {
        const int sx = ClampInt(x + k, 0, width - 1);
        sum = sum + w[k + r] * static_cast<float>(in[y * width + sx]);
      }
      (*tmp)[y * width + x] = sum;
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int k = -r; k <= r; ++k) {
        const int sy = ClampInt(y + k, 0, height - 1);
        sum = sum + w[k + r] * (*tmp)[sy * width + x];
      }
      (*out)[y * width + x] = RoundToByte(sum);
    }
  }
}

// Stage 6: hysteresis. A flood fill from every strong pixel through weak
// 8-neighbors. It reaches the same fixed point as the GPU's repeated passes
// ("weak with a strong neighbor becomes strong, until nothing changes") but
// needs a single pass, which keeps the CPU baseline fair.
void Hysteresis(int width, int height, std::vector<uint8_t>* states) {
  std::vector<int> stack;
  const int n = width * height;
  for (int i = 0; i < n; ++i) {
    if ((*states)[i] == kStateStrong) stack.push_back(i);
  }
  while (!stack.empty()) {
    const int i = stack.back();
    stack.pop_back();
    const int x = i % width;
    const int y = i / width;
    for (int dy = -1; dy <= 1; ++dy) {
      const int ny = y + dy;
      if (ny < 0 || ny >= height) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        const int j = ny * width + nx;
        if ((*states)[j] == kStateWeak) {
          (*states)[j] = kStateStrong;
          stack.push_back(j);
        }
      }
    }
  }
}

}  // namespace

void RunCannyCpu(const Image& image, const Params& params,
                 std::vector<uint8_t>* edges, Timings* timings,
                 Stages* stages) {
  const int width = image.width;
  const int height = image.height;
  const size_t n = static_cast<size_t>(width) * height;
  const std::vector<float> weights = GaussianWeights(params.sigma);

  std::vector<uint8_t> gray(n), blurred(n), direction(n), states(n);
  std::vector<float> tmp, magnitude(n), suppressed(n);
  const Clock::time_point total_start = Clock::now();

  Clock::time_point t = Clock::now();
  Grayscale(image, &gray);
  timings->gray_ms = MsSince(t);

  t = Clock::now();
  if (params.blur == BlurMode::kNaive) {
    BlurNaive(gray, width, height, weights, &blurred);
  } else {
    tmp.resize(n);
    BlurSeparable(gray, width, height, weights, &tmp, &blurred);
  }
  timings->blur_ms = MsSince(t);

  t = Clock::now();
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int i = y * width + x;
      SobelAt(blurred.data(), width, height, x, y, &magnitude[i],
              &direction[i]);
    }
  }
  timings->sobel_ms = MsSince(t);

  t = Clock::now();
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      suppressed[y * width + x] =
          NmsAt(magnitude.data(), direction.data(), width, height, x, y);
    }
  }
  timings->nms_ms = MsSince(t);

  // Double threshold and hysteresis are timed together, as on the GPU.
  t = Clock::now();
  for (size_t i = 0; i < n; ++i) {
    states[i] = ThresholdState(suppressed[i], params.low, params.high);
  }
  std::vector<uint8_t> threshold_states;
  if (stages != nullptr) threshold_states = states;
  Hysteresis(width, height, &states);
  edges->resize(n);
  for (size_t i = 0; i < n; ++i) {
    (*edges)[i] = states[i] == kStateStrong ? 255 : 0;
  }
  timings->hysteresis_ms = MsSince(t);
  timings->hysteresis_iters = 0;  // Flood fill: no iterations to count.
  timings->transfer_ms = 0.0;
  timings->total_ms = MsSince(total_start);

  if (stages != nullptr) {
    stages->gray = gray;
    stages->blurred = blurred;
    stages->magnitude = magnitude;
    stages->suppressed = suppressed;
    stages->states = threshold_states;
    stages->edges = *edges;
  }
}

}  // namespace canny
