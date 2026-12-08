// Copyright 2026 Jaitrika

#include "image_io.h"

#include <algorithm>
#include <cctype>
#include <filesystem>  // NOLINT(build/c++17)
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image.h"
#include "stb/stb_image_write.h"

namespace canny {
namespace {

namespace fs = std::filesystem;

// Returns true if the extension of `path` is one we can read.
bool HasImageExtension(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".pgm" ||
         ext == ".ppm";
}

}  // namespace

std::vector<std::string> ListImages(const std::string& path,
                                    std::string* error) {
  std::vector<std::string> files;
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    if (HasImageExtension(path)) {
      files.push_back(path);
    } else {
      *error = "unsupported file type: " + path;
    }
    return files;
  }
  if (!fs::is_directory(path, ec)) {
    *error = "no such file or folder: " + path;
    return files;
  }
  for (const auto& entry : fs::directory_iterator(path, ec)) {
    if (entry.is_regular_file() && HasImageExtension(entry.path())) {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) *error = "no png/jpg/pgm/ppm images in " + path;
  return files;
}

bool LoadImage(const std::string& path, Image* image, std::string* error) {
  int width = 0;
  int height = 0;
  int channels = 0;
  uint8_t* data = stbi_load(path.c_str(), &width, &height, &channels, 3);
  if (data == nullptr) {
    *error = "cannot read " + path + ": " + stbi_failure_reason();
    return false;
  }
  image->name = fs::path(path).filename().string();
  image->width = width;
  image->height = height;
  image->pixels.assign(data, data + static_cast<size_t>(width) * height * 3);
  stbi_image_free(data);
  return true;
}

bool SaveGrayPng(const std::string& path, int width, int height,
                 const uint8_t* data) {
  std::error_code ec;
  const fs::path parent = fs::path(path).parent_path();
  if (!parent.empty()) fs::create_directories(parent, ec);
  return stbi_write_png(path.c_str(), width, height, 1, data, width) != 0;
}

std::vector<uint8_t> ToViewable(const std::vector<float>& values) {
  float max_value = 0.0f;
  for (float v : values) max_value = std::max(max_value, v);
  std::vector<uint8_t> out(values.size(), 0);
  if (max_value <= 0.0f) return out;
  const float scale = 255.0f / max_value;
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = static_cast<uint8_t>(std::min(255.0f, values[i] * scale + 0.5f));
  }
  return out;
}

std::vector<uint8_t> StatesToViewable(const std::vector<uint8_t>& states) {
  std::vector<uint8_t> out(states.size());
  for (size_t i = 0; i < states.size(); ++i) {
    out[i] = states[i] == kStateStrong ? 255 : (states[i] == kStateWeak ? 128
                                                                       : 0);
  }
  return out;
}

bool SaveStages(const std::string& dir, const std::string& stem, int width,
                int height, const Stages& stages) {
  const std::string base = dir + "/" + stem;
  bool ok = SaveGrayPng(base + "_1_gray.png", width, height,
                        stages.gray.data());
  ok = ok && SaveGrayPng(base + "_2_blur.png", width, height,
                         stages.blurred.data());
  ok = ok && SaveGrayPng(base + "_3_gradient.png", width, height,
                         ToViewable(stages.magnitude).data());
  ok = ok && SaveGrayPng(base + "_4_nms.png", width, height,
                         ToViewable(stages.suppressed).data());
  ok = ok && SaveGrayPng(base + "_5_threshold.png", width, height,
                         StatesToViewable(stages.states).data());
  ok = ok && SaveGrayPng(base + "_6_edges.png", width, height,
                         stages.edges.data());
  return ok;
}

std::string FileStem(const std::string& path) {
  return fs::path(path).stem().string();
}

}  // namespace canny
