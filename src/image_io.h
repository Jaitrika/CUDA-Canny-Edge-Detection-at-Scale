// Copyright 2026 Jaitrika
//
// Image loading and saving, built on the vendored stb headers.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "src/canny.h"

namespace canny {

// Returns the sorted list of image files (png, jpg, jpeg, pgm, ppm) at `path`.
// `path` may be a single file or a folder (not searched recursively).
// Returns an empty list and sets `error` if nothing usable is found.
std::vector<std::string> ListImages(const std::string& path,
                                    std::string* error);

// Loads `path` as 8-bit RGB into `image`. Gray images are expanded to RGB.
bool LoadImage(const std::string& path, Image* image, std::string* error);

// Writes a one-channel 8-bit image as PNG. Creates the folder if needed.
bool SaveGrayPng(const std::string& path, int width, int height,
                 const uint8_t* data);

// Scales float values to 0..255 (by the maximum value) for viewing.
std::vector<uint8_t> ToViewable(const std::vector<float>& values);

// Maps hysteresis states 0/1/2 to 0/128/255 for viewing.
std::vector<uint8_t> StatesToViewable(const std::vector<uint8_t>& states);

// Writes every stage in `stages` as `<dir>/<stem>_<n>_<stage>.png`.
bool SaveStages(const std::string& dir, const std::string& stem, int width,
                int height, const Stages& stages);

// Returns the file name without its extension ("a/b/c.png" -> "c").
std::string FileStem(const std::string& path);

}  // namespace canny

#endif  // SRC_IMAGE_IO_H_
