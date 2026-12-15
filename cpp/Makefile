# Quick builds without CMake.
#   make gpu   -> needs nvcc (e.g. Colab, Jetson, any NVIDIA box)
#   make cpu   -> plain g++ with OpenMP
ARCH ?= sm_75
gpu:
	nvcc -O3 -arch=$(ARCH) --use_fast_math -Xcompiler -fopenmp nuruloc_bench.cu -o nuruloc_bench
cpu:
	g++ -O3 -march=native -fopenmp -x c++ nuruloc_bench.cu -o nuruloc_bench_cpu
clean:
	rm -f nuruloc_bench nuruloc_bench_cpu
.PHONY: gpu cpu clean
