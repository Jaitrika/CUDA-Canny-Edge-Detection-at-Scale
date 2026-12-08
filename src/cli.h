// Copyright 2026 Jaitrika
//
// Command line parsing for the canny tool.

#ifndef SRC_CLI_H_
#define SRC_CLI_H_

#include <string>

#include "src/canny.h"

namespace canny {

// Which implementation processes the images.
enum class Backend { kCpu, kGpu };

// Everything the user can set on the command line.
struct Options {
  std::string input;
  std::string output = "results/images";
  Backend backend = Backend::kGpu;
  Params params;
  int streams = 1;
  int repeat = 5;
  bool save_stages = false;
  bool no_save = false;
  bool verify = false;
  std::string csv;
  bool help = false;
};

// Parses argv into `options`. On a bad flag or value, writes a message to
// `error` and returns false. `--help` sets options->help and returns true.
bool ParseOptions(int argc, char** argv, Options* options, std::string* error);

// Returns the usage text printed by --help.
std::string Usage();

}  // namespace canny

#endif  // SRC_CLI_H_
