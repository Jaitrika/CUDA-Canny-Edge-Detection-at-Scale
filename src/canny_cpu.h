// Copyright 2026 Jaitrika
//
// Single-threaded CPU implementation of the Canny pipeline. It is the
// performance baseline and the reference for --verify.

#ifndef SRC_CANNY_CPU_H_
#define SRC_CANNY_CPU_H_

#include <cstdint>
#include <vector>

#include "canny.h"

namespace canny {

// Runs the full pipeline on `image`. Writes the 0/255 edge map to `edges`
// and per-stage wall-clock times to `timings`. If `stages` is not null, also
// keeps every intermediate result. The blur is the naive 2D filter when
// params.blur is kNaive and two 1D passes otherwise, which matches the
// arithmetic of the GPU variants exactly.
void RunCannyCpu(const Image& image, const Params& params,
                 std::vector<uint8_t>* edges, Timings* timings,
                 Stages* stages);

}  // namespace canny

#endif  // SRC_CANNY_CPU_H_
