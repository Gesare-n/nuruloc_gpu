// NuruLoc: standalone CUDA C++ benchmark of the particle-filter sensor update.
//
// One source file, two builds:
//   * nvcc  -> CPU (OpenMP) reference + CUDA kernel, results cross-checked
//   * g++ -x c++ -> CPU-only build (no GPU needed), same numerics
//
// The ray marching and beam model live in __host__ __device__ functions, so
// the CPU reference and the GPU kernel execute literally the same code.
//
// Build:  see CMakeLists.txt / Makefile, or
//   nvcc -O3 -arch=sm_75 -Xcompiler -fopenmp nuruloc_bench.cu -o nuruloc_bench
//   g++ -O3 -fopenmp -x c++ nuruloc_bench.cu -o nuruloc_bench_cpu
// Run:    ./nuruloc_bench [particles=65536] [beams=90]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#define CUDA_CHECK(x)                                                              \
  do {                                                                             \
    cudaError_t e_ = (x);                                                          \
    if (e_ != cudaSuccess) {                                                       \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),     \
                   __FILE__, __LINE__);                                            \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)
#else
#define HD inline
#endif

struct Map {
  int w, h;
  float res, ox, oy;
  const float* dist;  // metres to nearest obstacle, row-major [h][w]
};

struct BeamModel {
  float z_hit = 0.80f, z_short = 0.05f, z_max = 0.05f, z_rand = 0.10f;
  float sigma_hit = 0.10f, lambda_short = 0.10f;
};

// ---- shared core (mirror of nuruloc/core.py) -------------------------------
HD float march_ray(const Map& m, float x, float y, float ang, float max_range, int max_iters) {
  float c = cosf(ang), s = sinf(ang);
  float inv_res = 1.0f / m.res, half = 0.5f * m.res, t = 0.0f;
  for (int i = 0; i < max_iters; ++i) {
    int ix = (int)floorf((x + t * c - m.ox) * inv_res);
    int iy = (int)floorf((y + t * s - m.oy) * inv_res);
    if (ix < 0 || iy < 0 || ix >= m.w || iy >= m.h) return max_range;
    float d = m.dist[iy * m.w + ix];
    if (d <= 0.0f) return t;
    float step = d - m.res;
    t += step < half ? half : step;
    if (t >= max_range) return max_range;
  }
  return max_range;
}

HD float beam_logp(float z, float zexp, float max_range, const BeamModel& b) {
  float dz = z - zexp;
  float p = b.z_hit * expf(-0.5f * dz * dz / (b.sigma_hit * b.sigma_hit)) /
            (b.sigma_hit * 2.5066282746f);
  if (z < zexp) p += b.z_short * b.lambda_short * expf(-b.lambda_short * z);
  p += (z >= max_range) ? b.z_max : b.z_rand / max_range;
  return logf(p + 1e-30f);
}

// ---- map + exact Euclidean distance transform (Felzenszwalb & Huttenlocher) -
static void edt_1d(const std::vector<double>& f, int n, std::vector<double>& d) {
  std::vector<int> v(n);
  std::vector<double> z(n + 1);
  int k = 0;
  v[0] = 0; z[0] = -1e20; z[1] = 1e20;
  for (int q = 1; q < n; ++q) {
    auto inter = [&](int a) {
      return ((f[q] + double(q) * q) - (f[a] + double(a) * a)) / (2.0 * q - 2.0 * a);
    };
    double s = inter(v[k]);
    while (s <= z[k]) { --k; s = inter(v[k]); }  // z[0] = -inf stops the loop
    ++k; v[k] = q; z[k] = s; z[k + 1] = 1e20;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) ++k;
    d[q] = double(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

static std::vector<float> distance_field(const std::vector<unsigned char>& occ, int w, int h,
                                         float res) {
  std::vector<double> g(size_t(w) * h), f(std::max(w, h)), d(std::max(w, h));
  for (int x = 0; x < w; ++x) {
    for (int y = 0; y < h; ++y) f[y] = occ[size_t(y) * w + x] ? 0.0 : 1e20;
    edt_1d(f, h, d);
    for (int y = 0; y < h; ++y) g[size_t(y) * w + x] = d[y];
  }
  std::vector<float> out(size_t(w) * h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) f[x] = g[size_t(y) * w + x];
    edt_1d(f, w, d);
    for (int x = 0; x < w; ++x) out[size_t(y) * w + x] = float(std::sqrt(d[x]) * res);
  }
  return out;
}

// A 24 m x 16 m room set similar to nuruloc.make_warehouse_map()
static std::vector<unsigned char> make_map(int& w, int& h, float res) {
  w = int(24.0f / res); h = int(16.0f / res);
  std::vector<unsigned char> g(size_t(w) * h, 0);
  auto box = [&](float x0, float y0, float x1, float y1, unsigned char v) {
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float cx = (x + 0.5f) * res, cy = (y + 0.5f) * res;
        if (cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1) g[size_t(y) * w + x] = v;
      }
  };
  box(0, 0, 24, 0.15f, 1); box(0, 15.85f, 24, 16, 1); box(0, 0, 0.15f, 16, 1); box(23.85f, 0, 24, 16, 1);
  box(9, 0, 9.15f, 16, 1); box(8.9f, 3, 9.25f, 4.2f, 0); box(8.9f, 11, 9.25f, 12.4f, 0);
  box(9, 10, 24, 10.15f, 1); box(15, 9.9f, 16.4f, 10.25f, 0);
  box(1.5f, 1.5f, 4.5f, 2.3f, 1); box(2, 6, 2.8f, 9.5f, 1); box(5.5f, 12.5f, 8.2f, 13.3f, 1);
  box(11, 2, 20, 2.6f, 1); box(11, 4.6f, 22, 5.2f, 1); box(12.5f, 7.2f, 19, 7.8f, 1);
  box(18, 10, 18.15f, 13.6f, 1); box(10.5f, 13.5f, 13, 14.3f, 1); box(19.5f, 11, 20.5f, 12.8f, 1);
  return g;
}

// ---- CPU reference ----------------------------------------------------------
static void loglik_cpu(const Map& m, const float* P, int n, const float* ang, const float* obs,
                       int nb, float max_range, BeamModel bm, float* out) {
#pragma omp parallel for schedule(dynamic, 64)
  for (int p = 0; p < n; ++p) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      float r = march_ray(m, P[3 * p], P[3 * p + 1], P[3 * p + 2] + ang[b], max_range, 256);
      acc += beam_logp(obs[b], r, max_range, bm);
    }
    out[p] = acc;
  }
}

#ifdef __CUDACC__
// One block per particle; threads stride over beams; shared-memory tree sum.
template <int TPB>
__global__ void loglik_kernel(Map m, const float* __restrict__ P, int n,
                              const float* __restrict__ ang, const float* __restrict__ obs,
                              int nb, float max_range, BeamModel bm, float* __restrict__ out) {
  __shared__ float sm[TPB];
  int p = blockIdx.x, tid = threadIdx.x;
  float x = P[3 * p], y = P[3 * p + 1], th = P[3 * p + 2];
  float acc = 0.0f;
  for (int b = tid; b < nb; b += TPB)
    acc += beam_logp(obs[b], march_ray(m, x, y, th + ang[b], max_range, 256), max_range, bm);
  sm[tid] = acc;
  __syncthreads();
  for (int s = TPB / 2; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  if (tid == 0) out[p] = sm[0];
}
#endif

int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : 65536;
  int nb = argc > 2 ? std::atoi(argv[2]) : 90;
  const float res = 0.05f, max_range = 12.0f;
  int w, h;
  auto occ = make_map(w, h, res);
  auto dist = distance_field(occ, w, h, res);
  Map m{w, h, res, 0.0f, 0.0f, dist.data()};
  BeamModel bm;

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> ux(0.2f, 23.8f), uy(0.2f, 15.8f), ut(-3.14159f, 3.14159f);
  std::vector<float> P(3 * size_t(n)), ang(nb), obs(nb), ref(n), gpu(n);
  for (int i = 0; i < n; ++i) { P[3 * i] = ux(gen); P[3 * i + 1] = uy(gen); P[3 * i + 2] = ut(gen); }
  P[0] = 4.0f; P[1] = 4.0f; P[2] = 0.3f;  // particle 0 sits at the true pose
  for (int b = 0; b < nb; ++b) ang[b] = -3.14159265f + b * (6.28318531f / nb);
  for (int b = 0; b < nb; ++b) obs[b] = march_ray(m, 4.0f, 4.0f, 0.3f + ang[b], max_range, 256);

  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  std::printf("NuruLoc C++ benchmark: map %dx%d, %d particles x %d beams = %.2f M rays\n", w, h,
              n, nb, double(n) * nb / 1e6);
  loglik_cpu(m, P.data(), std::min(n, 256), ang.data(), obs.data(), nb, max_range, bm, ref.data());
  auto t0 = std::chrono::high_resolution_clock::now();
  loglik_cpu(m, P.data(), n, ang.data(), obs.data(), nb, max_range, bm, ref.data());
  auto t1 = std::chrono::high_resolution_clock::now();
  double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("  CPU (%d OpenMP threads): %9.3f ms  (%.1f M rays/s)\n", threads, cpu_ms,
              double(n) * nb / cpu_ms / 1e3);
  int best = int(std::max_element(ref.begin(), ref.end()) - ref.begin());
  std::printf("  sanity: most likely particle is #%d (expected #0, the true pose): %s\n", best,
              best == 0 ? "OK" : "FAIL");
  if (best != 0) return 2;

#ifdef __CUDACC__
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  float *dP, *dAng, *dObs, *dOut, *dDist;
  CUDA_CHECK(cudaMalloc(&dP, P.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dAng, nb * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dObs, nb * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dOut, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dDist, dist.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dP, P.data(), P.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dAng, ang.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dObs, obs.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dDist, dist.data(), dist.size() * sizeof(float), cudaMemcpyHostToDevice));
  Map dm = m;
  dm.dist = dDist;
  constexpr int TPB = 64;
  loglik_kernel<TPB><<<n, TPB>>>(dm, dP, n, dAng, dObs, nb, max_range, bm, dOut);  // warm-up
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  const int reps = 20;
  cudaEventRecord(e0);
  for (int r = 0; r < reps; ++r)
    loglik_kernel<TPB><<<n, TPB>>>(dm, dP, n, dAng, dObs, nb, max_range, bm, dOut);
  cudaEventRecord(e1);
  CUDA_CHECK(cudaEventSynchronize(e1));
  float gpu_ms = 0;
  cudaEventElapsedTime(&gpu_ms, e0, e1);
  gpu_ms /= reps;
  CUDA_CHECK(cudaMemcpy(gpu.data(), dOut, n * sizeof(float), cudaMemcpyDeviceToHost));
  double max_rel = 0;
  int mismatches = 0;
  for (int i = 0; i < n; ++i) {
    double rel = std::fabs(gpu[i] - ref[i]) / std::max(1.0, double(std::fabs(ref[i])));
    max_rel = std::max(max_rel, rel);
    mismatches += rel > 1e-2;  // fast-math transcendentals can flip a rare ray
  }
  std::printf("  GPU (%s): %9.3f ms  (%.1f M rays/s)  speed-up x%.1f\n", prop.name, gpu_ms,
              double(n) * nb / gpu_ms / 1e3, cpu_ms / gpu_ms);
  std::printf("  check: max relative difference %.2e, particles off by >1%%: %d of %d\n", max_rel,
              mismatches, n);
  cudaFree(dP); cudaFree(dAng); cudaFree(dObs); cudaFree(dOut); cudaFree(dDist);
  return mismatches > n / 1000 ? 1 : 0;
#else
  double sum = 0;
  for (int i = 0; i < n; ++i) sum += ref[i];
  std::printf("  (CPU-only build: compile with nvcc for the GPU path) checksum %.4f\n", sum);
  return 0;
#endif
}
