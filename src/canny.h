// Copyright 2026 Jaitrika
//
// Types and per-pixel helpers shared by the CPU and GPU Canny pipelines.
//
// The per-pixel helpers are marked CANNY_HD so that the exact same code is
// compiled for the host (canny_cpu.cc) and for the device (canny_gpu.cu).
// This is what lets the two backends produce identical edge maps.

#ifndef SRC_CANNY_H_
#define SRC_CANNY_H_

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define CANNY_HD __host__ __device__ __forceinline__
#else
#define CANNY_HD inline
#endif

namespace canny {

// Largest Gaussian radius supported (constant memory holds 2 * 15 + 1 taps).
constexpr int kMaxRadius = 15;

// Hysteresis pixel states.
constexpr uint8_t kStateNone = 0;
constexpr uint8_t kStateWeak = 1;
constexpr uint8_t kStateStrong = 2;

// Quantized gradient directions used by non-maximum suppression.
constexpr uint8_t kDirHorizontal = 0;  // Gradient along x: compare left/right.
constexpr uint8_t kDirDiagDown = 1;    // Gradient along +x+y (image y is down).
constexpr uint8_t kDirVertical = 2;    // Gradient along y: compare up/down.
constexpr uint8_t kDirDiagUp = 3;      // Gradient along +x-y.

// tan(22.5 degrees) and tan(67.5 degrees), used instead of atan2.
constexpr float kTan22 = 0.41421356f;
constexpr float kTan67 = 2.41421356f;

// Gaussian blur variant used by the GPU backend.
enum class BlurMode { kNaive, kSeparable, kShared };

// An 8-bit RGB image held in host memory.
struct Image {
  std::string name;              // File name without the folder.
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;   // width * height * 3 bytes, row major.
};

// Algorithm and launch parameters for one run.
struct Params {
  float sigma = 1.4f;
  float low = 50.0f;
  float high = 100.0f;
  BlurMode blur = BlurMode::kShared;
  int block_x = 32;
  int block_y = 8;
};

// Times for one image, in milliseconds. A negative value means "not measured".
struct Timings {
  double gray_ms = -1.0;
  double blur_ms = -1.0;
  double sobel_ms = -1.0;
  double nms_ms = -1.0;
  double hysteresis_ms = -1.0;
  double transfer_ms = -1.0;
  double total_ms = -1.0;
  int hysteresis_iters = 0;
};

// Intermediate results, filled only when --save-stages is set.
struct Stages {
  std::vector<uint8_t> gray;
  std::vector<uint8_t> blurred;
  std::vector<float> magnitude;
  std::vector<float> suppressed;
  std::vector<uint8_t> states;
  std::vector<uint8_t> edges;
};

// Returns the radius of the Gaussian kernel for `sigma`: ceil(3 sigma),
// capped at kMaxRadius.
inline int GaussianRadius(float sigma) {
  int radius = static_cast<int>(std::ceil(3.0 * sigma));
  return radius > kMaxRadius ? kMaxRadius : radius;
}

// Returns the 2 * radius + 1 normalized 1D Gaussian weights for `sigma`.
// Both backends use these exact float values.
inline std::vector<float> GaussianWeights(float sigma) {
  const int radius = GaussianRadius(sigma);
  std::vector<double> raw(2 * radius + 1);
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    raw[i + radius] = std::exp(-(i * i) / (2.0 * sigma * sigma));
    sum += raw[i + radius];
  }
  std::vector<float> weights(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    weights[i] = static_cast<float>(raw[i] / sum);
  }
  return weights;
}

// Clamps `v` to [lo, hi]. Used for clamp-to-edge borders.
CANNY_HD int ClampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Rounds a value in [0, 255] to the nearest byte.
CANNY_HD uint8_t RoundToByte(float v) {
  float r = v + 0.5f;
  if (r < 0.0f) r = 0.0f;
  if (r > 255.0f) r = 255.0f;
  return static_cast<uint8_t>(r);
}

// Converts one RGB pixel to gray: round(0.299 R + 0.587 G + 0.114 B).
CANNY_HD uint8_t GrayFromRgb(uint8_t r, uint8_t g, uint8_t b) {
  float sum = 0.299f * r;
  sum = sum + 0.587f * g;
  sum = sum + 0.114f * b;
  return RoundToByte(sum);
}

// Computes the 3x3 Sobel gradient at (x, y) of an 8-bit image with
// clamp-to-edge borders. Writes the L2 magnitude and the quantized direction.
CANNY_HD void SobelAt(const uint8_t* img, int width, int height, int x, int y,
                      float* magnitude, uint8_t* direction) {
  const int xm = ClampInt(x - 1, 0, width - 1);
  const int xp = ClampInt(x + 1, 0, width - 1);
  const int ym = ClampInt(y - 1, 0, height - 1);
  const int yp = ClampInt(y + 1, 0, height - 1);
  const int tl = img[ym * width + xm], tc = img[ym * width + x];
  const int tr = img[ym * width + xp], ml = img[y * width + xm];
  const int mr = img[y * width + xp], bl = img[yp * width + xm];
  const int bc = img[yp * width + x], br = img[yp * width + xp];
  const int gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
  const int gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
  // gx and gy are small integers, so gx*gx + gy*gy is exact; sqrtf is
  // correctly rounded on both host and device.
  *magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  const float ax = static_cast<float>(gx < 0 ? -gx : gx);
  const float ay = static_cast<float>(gy < 0 ? -gy : gy);
  if (ay <= kTan22 * ax) {
    *direction = kDirHorizontal;
  } else if (ay > kTan67 * ax) {
    *direction = kDirVertical;
  } else {
    *direction = (gx > 0) == (gy > 0) ? kDirDiagDown : kDirDiagUp;
  }
}

// Non-maximum suppression at (x, y). Keeps the magnitude if it is > the
// neighbor behind it and >= the neighbor ahead of it along the gradient,
// otherwise returns 0. The one-pixel image border is always suppressed.
CANNY_HD float NmsAt(const float* mag, const uint8_t* dir, int width,
                     int height, int x, int y) {
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) return 0.0f;
  const int i = y * width + x;
  int step;  // Offset from the pixel to the neighbor "ahead".
  switch (dir[i]) {
    case kDirHorizontal:
      step = 1;
      break;
    case kDirDiagDown:
      step = width + 1;
      break;
    case kDirVertical:
      step = width;
      break;
    default:
      step = -width + 1;
      break;
  }
  const float m = mag[i];
  return (m > mag[i - step] && m >= mag[i + step]) ? m : 0.0f;
}

// Classifies a suppressed magnitude as none, weak or strong.
CANNY_HD uint8_t ThresholdState(float value, float low, float high) {
  if (value >= high) return kStateStrong;
  if (value >= low) return kStateWeak;
  return kStateNone;
}

// Returns true if any of the 8 neighbors of (x, y) is strong.
CANNY_HD bool HasStrongNeighbor(const uint8_t* states, int width, int height,
                                int x, int y) {
  for (int dy = -1; dy <= 1; ++dy) {
    const int ny = y + dy;
    if (ny < 0 || ny >= height) continue;
    for (int dx = -1; dx <= 1; ++dx) {
      const int nx = x + dx;
      if (nx < 0 || nx >= width || (dx == 0 && dy == 0)) continue;
      if (states[ny * width + nx] == kStateStrong) return true;
    }
  }
  return false;
}

// Returns the human-readable name of a blur mode ("naive", ...).
inline const char* BlurModeName(BlurMode mode) {
  switch (mode) {
    case BlurMode::kNaive:
      return "naive";
    case BlurMode::kSeparable:
      return "separable";
    default:
      return "shared";
  }
}

}  // namespace canny

#endif  // SRC_CANNY_H_
