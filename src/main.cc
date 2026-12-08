// Copyright 2026 Jaitrika
//
// Batch driver: loads every image, runs the CPU or GPU pipeline on it with
// one or more workers, prints a log line per image and writes CSV results.

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdio>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "src/canny.h"
#include "src/canny_cpu.h"
#include "src/cli.h"
#include "src/image_io.h"
#ifndef NO_CUDA
#include "src/canny_gpu.h"
#endif

namespace canny {
namespace {

using Clock = std::chrono::steady_clock;

// Results gathered for one input image.
struct ImageResult {
  std::vector<Timings> runs;   // One entry per timed repetition.
  std::vector<uint8_t> edges;  // Edge map from the last repetition.
  double mismatch_pct = -1.0;  // Set only with --verify.
  size_t mismatch_pixels = 0;  // Exact count behind mismatch_pct.
};

// Median of the values >= 0, or -1 if there are none.
double Median(std::vector<double> values) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](double v) { return v < 0.0; }),
               values.end());
  if (values.empty()) return -1.0;
  std::sort(values.begin(), values.end());
  const size_t mid = values.size() / 2;
  return values.size() % 2 == 1 ? values[mid]
                                : 0.5 * (values[mid - 1] + values[mid]);
}

// Per-field median over all repetitions of one image.
Timings MedianTimings(const std::vector<Timings>& runs) {
  auto field = [&runs](double Timings::* member) {
    std::vector<double> values;
    for (const Timings& t : runs) values.push_back(t.*member);
    return Median(values);
  };
  Timings m;
  m.gray_ms = field(&Timings::gray_ms);
  m.blur_ms = field(&Timings::blur_ms);
  m.sobel_ms = field(&Timings::sobel_ms);
  m.nms_ms = field(&Timings::nms_ms);
  m.hysteresis_ms = field(&Timings::hysteresis_ms);
  m.transfer_ms = field(&Timings::transfer_ms);
  m.total_ms = field(&Timings::total_ms);
  std::vector<double> iters;
  for (const Timings& t : runs) iters.push_back(t.hysteresis_iters);
  m.hysteresis_iters = static_cast<int>(Median(iters));
  return m;
}

// Formats a time for the CSV, "NA" if it was not measured.
std::string CsvValue(double value) {
  if (value < 0.0) return "NA";
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.4f", value);
  return buffer;
}

// Opens `path` for appending and writes `header` first if the file is new.
bool OpenCsv(const std::string& path, const std::string& header,
             std::ofstream* out) {
  std::error_code ec;
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);
  bool is_new;
  {
    std::ifstream probe(path);
    is_new = !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
  }
  out->open(path, std::ios::app);
  if (!out->good()) return false;
  if (is_new) *out << header << "\n";
  return true;
}

// Returns "results.csv" -> "results_throughput.csv".
std::string ThroughputCsvPath(const std::string& csv) {
  const size_t dot = csv.rfind('.');
  const size_t slash = csv.rfind('/');
  if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
    return csv + "_throughput";
  }
  return csv.substr(0, dot) + "_throughput" + csv.substr(dot);
}

// Name of the blur actually computed by `backend` (the CPU has no shared
// memory, so it runs the separable math for both "separable" and "shared").
std::string BlurLabel(Backend backend, BlurMode mode) {
  if (backend == Backend::kCpu && mode == BlurMode::kShared) {
    return "separable";
  }
  return BlurModeName(mode);
}

// Number of pixels that differ between two edge maps. Maps of different
// sizes count as entirely different.
size_t CountMismatches(const std::vector<uint8_t>& a,
                       const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
  return diff;
}

// Runs the program. Returns the process exit code.
int Run(int argc, char** argv) {
  Options opt;
  std::string error;
  if (!ParseOptions(argc, argv, &opt, &error)) {
    std::fprintf(stderr, "canny: error: %s\nRun 'canny --help' for usage.\n",
                 error.c_str());
    return 2;
  }
  if (opt.help) {
    std::printf("%s", Usage().c_str());
    return 0;
  }
#ifdef NO_CUDA
  if (opt.backend == Backend::kGpu) {
    std::fprintf(stderr,
                 "canny: error: this binary was built without CUDA "
                 "(make cpu); use --backend cpu\n");
    return 2;
  }
#endif
  const bool gpu = opt.backend == Backend::kGpu;
  const Params& params = opt.params;

  // Load every image before timing, so decoding is never measured.
  const std::vector<std::string> files = ListImages(opt.input, &error);
  if (files.empty()) {
    std::fprintf(stderr, "canny: error: %s\n", error.c_str());
    return 1;
  }
  std::vector<Image> images(files.size());
  size_t max_pixels = 0;
  double total_mpix = 0.0;
  for (size_t i = 0; i < files.size(); ++i) {
    if (!LoadImage(files[i], &images[i], &error)) {
      std::fprintf(stderr, "canny: error: %s\n", error.c_str());
      return 1;
    }
    const size_t pixels =
        static_cast<size_t>(images[i].width) * images[i].height;
    max_pixels = std::max(max_pixels, pixels);
    total_mpix += pixels / 1.0e6;
  }

  // Header: device and parameters.
  std::string device = "CPU, single thread";
#ifndef NO_CUDA
  if (gpu) device = GpuName();
#endif
  const std::string block =
      std::to_string(params.block_x) + "x" + std::to_string(params.block_y);
  const std::string blur = BlurLabel(opt.backend, params.blur);
  std::printf("Device: %s\n", device.c_str());
  std::printf(
      "Params: backend=%s blur=%s sigma=%.2f radius=%d low=%.1f high=%.1f "
      "streams=%d block=%s repeat=%d\n",
      gpu ? "gpu" : "cpu", blur.c_str(), params.sigma,
      GaussianRadius(params.sigma), params.low, params.high, opt.streams,
      block.c_str(), opt.repeat);
  std::printf("Input: %s (%zu images, %.2f megapixels)\n", opt.input.c_str(),
              images.size(), total_mpix);

  const int num_workers = gpu ? opt.streams : 1;
  [[maybe_unused]] const bool stage_timing = num_workers == 1;
  const bool keep_edges = opt.verify || !opt.no_save;

#ifndef NO_CUDA
  std::vector<std::unique_ptr<GpuWorker>> workers;
  if (gpu) {
    UploadGaussianWeights(GaussianWeights(params.sigma));
    for (int w = 0; w < num_workers; ++w) {
      workers.push_back(std::make_unique<GpuWorker>());
      workers.back()->Reserve(max_pixels);
    }
  }
#endif

  // Runs one image on worker `w`.
  auto process = [&]([[maybe_unused]] int w, const Image& image,
                     std::vector<uint8_t>* edges, Timings* timings,
                     Stages* stages) {
#ifndef NO_CUDA
    if (gpu) {
      workers[w]->Process(image, params, stage_timing, edges, timings, stages);
      return;
    }
#endif
    RunCannyCpu(image, params, edges, timings, stages);
  };

  // One untimed warm-up per worker (CUDA context, module load, caches).
  for (int w = 0; w < num_workers; ++w) {
    std::vector<uint8_t> edges;
    Timings timings;
    process(w, images[0], &edges, &timings, nullptr);
  }

  // Timed phase: workers pull (image, repetition) jobs from a shared counter.
  std::vector<ImageResult> results(images.size());
  for (ImageResult& r : results) r.runs.resize(opt.repeat);
  const size_t num_jobs = images.size() * opt.repeat;
  std::atomic<size_t> next_job(0);
  auto worker_loop = [&](int w) {
    std::vector<uint8_t> edges;
    for (size_t job = next_job++; job < num_jobs; job = next_job++) {
      const size_t img = job / opt.repeat;
      const int rep = static_cast<int>(job % opt.repeat);
      process(w, images[img], &edges, &results[img].runs[rep], nullptr);
      if (keep_edges && rep == opt.repeat - 1) results[img].edges = edges;
    }
  };
  const Clock::time_point wall_start = Clock::now();
  std::vector<std::thread> threads;
  for (int w = 0; w < num_workers; ++w) threads.emplace_back(worker_loop, w);
  for (std::thread& t : threads) t.join();
  const double wall_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - wall_start)
          .count();

  // Correctness check against the CPU reference (not timed).
  if (opt.verify && gpu) {
    for (size_t i = 0; i < images.size(); ++i) {
      std::vector<uint8_t> reference;
      Timings unused;
      RunCannyCpu(images[i], params, &reference, &unused, nullptr);
      const size_t diff = CountMismatches(results[i].edges, reference);
      results[i].mismatch_pixels = diff;
      results[i].mismatch_pct = 100.0 * static_cast<double>(diff) /
                                static_cast<double>(reference.size());
    }
  } else if (opt.verify) {
    std::printf("Note: --verify compares GPU with CPU; skipped for cpu.\n");
  }

  // Per-image log lines and CSV rows.
  std::ofstream csv;
  if (!opt.csv.empty() &&
      !OpenCsv(opt.csv,
               "image,width,height,backend,blur,streams,block,gray_ms,"
               "blur_ms,sobel_ms,nms_ms,hysteresis_ms,transfer_ms,total_ms,"
               "hysteresis_iters,mismatch_pct",
               &csv)) {
    std::fprintf(stderr, "canny: error: cannot write %s\n", opt.csv.c_str());
    return 1;
  }
  double max_mismatch = 0.0;
  size_t total_mismatch_pixels = 0;
  double sum_median_ms = 0.0;
  for (size_t i = 0; i < images.size(); ++i) {
    const Image& image = images[i];
    const Timings m = MedianTimings(results[i].runs);
    sum_median_ms += m.total_ms;
    max_mismatch = std::max(max_mismatch, results[i].mismatch_pct);
    total_mismatch_pixels += results[i].mismatch_pixels;
    std::printf("[%zu/%zu] %s %dx%d total=%.3f ms iters=%d", i + 1,
                images.size(), image.name.c_str(), image.width, image.height,
                m.total_ms, m.hysteresis_iters);
    if (results[i].mismatch_pct >= 0.0) {
      std::printf(" mismatch=%.4f%% (%zu px)", results[i].mismatch_pct,
                  results[i].mismatch_pixels);
    }
    std::printf("\n");
    if (csv.is_open()) {
      csv << image.name << "," << image.width << "," << image.height << ","
          << (gpu ? "gpu" : "cpu") << "," << blur << "," << num_workers << ","
          << block << "," << CsvValue(m.gray_ms) << "," << CsvValue(m.blur_ms)
          << "," << CsvValue(m.sobel_ms) << "," << CsvValue(m.nms_ms) << ","
          << CsvValue(m.hysteresis_ms) << "," << CsvValue(m.transfer_ms) << ","
          << CsvValue(m.total_ms) << "," << m.hysteresis_iters << ","
          << CsvValue(results[i].mismatch_pct) << "\n";
    }
  }

  // Summary and throughput.
  const double processed_mpix = total_mpix * opt.repeat;
  const double mpix_per_s = processed_mpix / (wall_ms / 1000.0);
  std::printf(
      "Summary: %zu images x %d repeats = %.2f megapixels in %.1f ms wall "
      "(%.1f megapixels/s); sum of per-image medians %.1f ms\n",
      images.size(), opt.repeat, processed_mpix, wall_ms, mpix_per_s,
      sum_median_ms);
  if (opt.verify && gpu) {
    std::printf(
        "Verify: max mismatch vs CPU %.4f%% of pixels; %zu differing pixels "
        "over all images\n",
        max_mismatch, total_mismatch_pixels);
  }
  if (!opt.csv.empty()) {
    std::ofstream tcsv;
    const std::string path = ThroughputCsvPath(opt.csv);
    if (!OpenCsv(path, "streams,images,megapixels,wall_ms,mpix_per_s", &tcsv)) {
      std::fprintf(stderr, "canny: error: cannot write %s\n", path.c_str());
      return 1;
    }
    tcsv << num_workers << "," << num_jobs << "," << CsvValue(processed_mpix)
         << "," << CsvValue(wall_ms) << "," << CsvValue(mpix_per_s) << "\n";
  }

  // Outputs (not timed).
  if (!opt.no_save) {
    for (size_t i = 0; i < images.size(); ++i) {
      const std::string path =
          opt.output + "/" + FileStem(images[i].name) + "_edges.png";
      if (!SaveGrayPng(path, images[i].width, images[i].height,
                       results[i].edges.data())) {
        std::fprintf(stderr, "canny: error: cannot write %s\n", path.c_str());
        return 1;
      }
    }
    std::printf("Wrote %zu edge maps to %s\n", images.size(),
                opt.output.c_str());
  }
  if (opt.save_stages) {
    for (const Image& image : images) {
      std::vector<uint8_t> edges;
      Timings unused;
      Stages stages;
      process(0, image, &edges, &unused, &stages);
      if (!SaveStages(opt.output, FileStem(image.name), image.width,
                      image.height, stages)) {
        std::fprintf(stderr, "canny: error: cannot write stages to %s\n",
                     opt.output.c_str());
        return 1;
      }
    }
    std::printf("Wrote stage images for %zu images to %s\n", images.size(),
                opt.output.c_str());
  }
  return 0;
}

}  // namespace
}  // namespace canny

int main(int argc, char** argv) { return canny::Run(argc, argv); }
