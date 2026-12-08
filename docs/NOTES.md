# Development notes

Real problems hit while building this project: what happened, why, and the
fix. This feeds the "lessons learned" part of the README, DESCRIPTION.md and
the video. Entries are added as they happen; nothing here is hypothetical.

## Phase 1: CPU path (MacBook Air, no GPU)

### `--csv` failed when its folder did not exist
- **Problem:** the first test run printed
  `canny: error: cannot write .../test_out/cpu.csv` and exited with code 1.
- **Cause:** `std::ofstream` does not create missing parent folders, and the
  CSV is written before the edge maps (which already created their folder).
- **Fix:** `OpenCsv` in `src/main.cc` now creates the parent folder first.

### Design decision: CPU hysteresis uses a flood fill
- The spec says "repeat until no change". The GPU does exactly that, but on
  the CPU repeated full-image passes would make the baseline needlessly slow
  (an edge can need hundreds of passes). The CPU instead flood-fills from
  every strong pixel, which reaches the same fixed point in one pass. This
  keeps the CPU vs GPU comparison fair. The CPU reports `hysteresis_iters=0`.
