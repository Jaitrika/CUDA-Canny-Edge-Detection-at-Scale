# Build file for the CUDA Canny edge detector.
#
#   make           GPU build with nvcc        -> bin/canny
#   make cpu       CPU-only build, no CUDA    -> bin/canny_cpu
#   make run       GPU build, then run on data/
#   make lint      cpplint (Google style)
#   make format    clang-format --style=Google, in place
#   make clean     remove build output
#
# Override the GPU architecture with e.g. `make ARCH=sm_86`.

NVCC     ?= nvcc
CXX      ?= g++
ARCH     ?= sm_75

# -ffp-contract=off and --fmad=false stop the compilers from fusing a*b+c
# into one FMA instruction, so CPU and GPU round the same way.
CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -Isrc -Ilib
NVCCFLAGS := -std=c++17 -O3 -arch=$(ARCH) --fmad=false -Isrc -Ilib \
             -Xcompiler -Wall,-ffp-contract=off
LDLIBS    := -lpthread

SRC_CC  := src/main.cc src/cli.cc src/image_io.cc src/canny_cpu.cc
SRC_CU  := src/canny_gpu.cu
HEADERS := $(wildcard src/*.h)

GPU_OBJ := $(SRC_CC:src/%.cc=build/gpu/%.o) $(SRC_CU:src/%.cu=build/gpu/%.o)
CPU_OBJ := $(SRC_CC:src/%.cc=build/cpu/%.o)

.PHONY: all cpu run lint format clean

all: bin/canny

cpu: bin/canny_cpu

bin/canny: $(GPU_OBJ)
	@mkdir -p bin
	$(NVCC) -arch=$(ARCH) -o $@ $^ $(LDLIBS)

bin/canny_cpu: $(CPU_OBJ)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

# In the GPU build nvcc also compiles the .cc files, so they see the CUDA
# headers that canny_gpu.h includes.
build/gpu/%.o: src/%.cc $(HEADERS)
	@mkdir -p build/gpu
	$(NVCC) $(NVCCFLAGS) -x c++ -c $< -o $@

build/gpu/%.o: src/%.cu $(HEADERS)
	@mkdir -p build/gpu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/cpu/%.o: src/%.cc $(HEADERS)
	@mkdir -p build/cpu
	$(CXX) $(CXXFLAGS) -DNO_CUDA -c $< -o $@

run: all
	./bin/canny --input data --output results/images

lint:
	cpplint --recursive --extensions=cc,cu,h --headers=h src

format:
	clang-format -i --style=Google src/*.cc src/*.h src/*.cu

clean:
	rm -rf bin build
