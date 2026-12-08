// Copyright 2026 Jaitrika

#include "cli.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>

namespace canny {
namespace {

// Parses a whole string as an int. Returns false on junk or overflow.
bool ParseInt(const std::string& text, int* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (errno != 0 || *end != '\0' || parsed < -1000000 || parsed > 1000000) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

// Parses a whole string as a finite float. Returns false on junk.
bool ParseFloat(const std::string& text, float* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const float parsed = std::strtof(text.c_str(), &end);
  if (errno != 0 || *end != '\0' || !std::isfinite(parsed)) return false;
  *value = parsed;
  return true;
}

// Parses "WxH" into two ints.
bool ParseBlock(const std::string& text, int* x, int* y) {
  const size_t pos = text.find('x');
  if (pos == std::string::npos) return false;
  return ParseInt(text.substr(0, pos), x) && ParseInt(text.substr(pos + 1), y);
}

}  // namespace

std::string Usage() {
  return "Usage: canny --input PATH [options]\n"
         "\n"
         "Runs Canny edge detection on an image or a folder of images.\n"
         "\n"
         "  --input PATH          Image file or folder (png, jpg, pgm, ppm)\n"
         "  --output DIR          Where edge maps go (default results/images)\n"
         "  --backend cpu|gpu     Implementation to use (default gpu)\n"
         "  --blur naive|separable|shared\n"
         "                        GPU blur variant (default shared)\n"
         "  --sigma F             Gaussian sigma, 0 < F <= 5 (default 1.4)\n"
         "  --low F               Low hysteresis threshold (default 50)\n"
         "  --high F              High hysteresis threshold (default 100)\n"
         "  --streams N           GPU workers, one CUDA stream each "
         "(default 1)\n"
         "  --block WxH           Thread block size (default 32x8)\n"
         "  --repeat N            Timed repetitions, median reported "
         "(default 5)\n"
         "  --save-stages         Also write every intermediate stage\n"
         "  --no-save             Do not write edge maps\n"
         "  --verify              Compare GPU output with the CPU version\n"
         "  --csv PATH            Append per-image results to PATH\n"
         "  --help                Show this text\n";
}

bool ParseOptions(int argc, char** argv, Options* options,
                  std::string* error) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    // Flags without a value.
    if (flag == "--help" || flag == "-h") {
      options->help = true;
      return true;
    }
    if (flag == "--save-stages") {
      options->save_stages = true;
      continue;
    }
    if (flag == "--no-save") {
      options->no_save = true;
      continue;
    }
    if (flag == "--verify") {
      options->verify = true;
      continue;
    }
    // Every remaining flag takes one value.
    const bool known =
        flag == "--input" || flag == "--output" || flag == "--backend" ||
        flag == "--blur" || flag == "--sigma" || flag == "--low" ||
        flag == "--high" || flag == "--streams" || flag == "--block" ||
        flag == "--repeat" || flag == "--csv";
    if (!known) {
      *error = "unknown flag '" + flag + "'";
      return false;
    }
    if (i + 1 >= argc) {
      *error = "flag " + flag + " needs a value";
      return false;
    }
    const std::string value = argv[++i];
    const std::string bad = "bad value '" + value + "' for " + flag;
    Params& p = options->params;
    if (flag == "--input") {
      options->input = value;
    } else if (flag == "--output") {
      options->output = value;
    } else if (flag == "--csv") {
      options->csv = value;
    } else if (flag == "--backend") {
      if (value == "cpu") {
        options->backend = Backend::kCpu;
      } else if (value == "gpu") {
        options->backend = Backend::kGpu;
      } else {
        *error = bad + " (expected cpu or gpu)";
        return false;
      }
    } else if (flag == "--blur") {
      if (value == "naive") {
        p.blur = BlurMode::kNaive;
      } else if (value == "separable") {
        p.blur = BlurMode::kSeparable;
      } else if (value == "shared") {
        p.blur = BlurMode::kShared;
      } else {
        *error = bad + " (expected naive, separable or shared)";
        return false;
      }
    } else if (flag == "--sigma") {
      if (!ParseFloat(value, &p.sigma) || p.sigma <= 0.0f || p.sigma > 5.0f) {
        *error = bad + " (expected 0 < sigma <= 5)";
        return false;
      }
    } else if (flag == "--low") {
      if (!ParseFloat(value, &p.low) || p.low < 0.0f) {
        *error = bad + " (expected a number >= 0)";
        return false;
      }
    } else if (flag == "--high") {
      if (!ParseFloat(value, &p.high) || p.high < 0.0f) {
        *error = bad + " (expected a number >= 0)";
        return false;
      }
    } else if (flag == "--streams") {
      if (!ParseInt(value, &options->streams) || options->streams < 1 ||
          options->streams > 64) {
        *error = bad + " (expected 1 to 64)";
        return false;
      }
    } else if (flag == "--repeat") {
      if (!ParseInt(value, &options->repeat) || options->repeat < 1 ||
          options->repeat > 1000) {
        *error = bad + " (expected 1 to 1000)";
        return false;
      }
    } else if (flag == "--block") {
      if (!ParseBlock(value, &p.block_x, &p.block_y) || p.block_x < 1 ||
          p.block_y < 1 || p.block_x > 1024 || p.block_y > 1024 ||
          p.block_x * p.block_y > 1024) {
        *error = bad + " (expected WxH with W*H <= 1024)";
        return false;
      }
    }
  }
  if (options->input.empty()) {
    *error = "--input is required";
    return false;
  }
  if (options->params.low > options->params.high) {
    *error = "--low must not be greater than --high";
    return false;
  }
  if (options->backend == Backend::kCpu && options->streams != 1) {
    *error = "the CPU backend is single threaded; use --streams 1";
    return false;
  }
  return true;
}

}  // namespace canny
