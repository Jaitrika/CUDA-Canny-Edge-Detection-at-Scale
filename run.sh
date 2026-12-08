#!/usr/bin/env bash
# Runs everything on a machine with an NVIDIA GPU (e.g. a Colab T4):
# build, data, the four experiments, stage images, charts and the proof zip.
# Stops on the first error. Every command's output is logged to
# results/logs/. results/ is rebuilt from scratch on each run.
set -euo pipefail
cd "$(dirname "$0")"

LOGS=results/logs
CSV=results/csv
BIN=./bin/canny

# Prints a command, runs it, and appends its output to results/logs/$1.
run() {
  local log="$LOGS/$1"
  shift
  echo "\$ $*" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

echo "== Fresh results folder"
rm -rf results out proof_of_execution.zip
mkdir -p "$LOGS" "$CSV" results/charts out

echo "== 1. GPU and toolchain info"
{
  echo "# Recorded by run.sh on $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo
  nvidia-smi
  echo
  nvcc --version
  echo
  g++ --version | head -n 1
  python3 --version
} > results/gpu_info.txt
cat results/gpu_info.txt

echo "== 2. Build"
run build.log make all

echo "== 3. Data"
run fetch_data.log python3 scripts/fetch_data.py

echo "== 4A. CPU vs GPU over all images"
run a_cpu.log "$BIN" --backend cpu --input data --no-save \
  --csv "$CSV/a_cpu.csv"
run a_gpu.log "$BIN" --backend gpu --input data --output out/edges --verify \
  --csv "$CSV/a_gpu.csv"

echo "== 4B. Blur variants"
for blur in naive separable shared; do
  run "b_blur_${blur}.log" "$BIN" --input data --blur "$blur" --no-save \
    --csv "$CSV/b_blur.csv"
done

echo "== 4C. Streams"
for streams in 1 2 4 8; do
  run "c_streams_${streams}.log" "$BIN" --input data --streams "$streams" \
    --no-save --csv "$CSV/c_streams.csv"
done

echo "== 4D. Block sizes"
for block in 8x8 16x16 32x8 32x16 32x32; do
  run "d_block_${block}.log" "$BIN" --input data --block "$block" \
    --no-save --csv "$CSV/d_block.csv"
done

echo "== 5. Stage images for one small and one 4K image"
small=data/sipi_4.2.07.png
if [[ ! -f "$small" ]]; then  # Synthetic fallback data: use the first PNG.
  pngs=(data/*.png)
  small=${pngs[0]}
fi
for image in "$small" data/mosaic_4k_00.png; do
  run stages.log "$BIN" --input "$image" --output out/stages --save-stages \
    --repeat 1
done

echo "== 6. Charts"
run plots.log python3 scripts/plot_results.py --csv-dir "$CSV" \
  --out results/charts

echo "== 7. Previews and proof zip"
run previews.log python3 scripts/make_previews.py --edges out/edges \
  --inputs data --stages out/stages --dst results
python3 -m zipfile -c proof_of_execution.zip results
size_mb=$(( $(wc -c < proof_of_execution.zip) / 1024 / 1024 ))
echo "proof_of_execution.zip: ${size_mb} MB"
if (( size_mb >= 50 )); then
  echo "WARNING: proof_of_execution.zip is over 50 MB" >&2
fi
echo "== Done"
