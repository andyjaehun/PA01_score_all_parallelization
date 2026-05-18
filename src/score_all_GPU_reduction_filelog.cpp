#include "cartographer_parallel/assignment.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace cartographer_parallel {
namespace {

const char* kGpuRuntimeLogPath = "/tmp/score_all_gpu_reduction_runtime.csv";

void WriteGpuRuntimeLog(const int call_count, const int n, const int p,
                        const double total_ms, const float h2d_ms,
                        const float kernel_ms, const float d2h_ms,
                        const bool used_cuda) {
  static bool wrote_header = false;
  std::ofstream log(kGpuRuntimeLogPath, std::ios::app);
  if (!log) return;

  if (!wrote_header) {
    log << "call,total_ms,h2d_ms,kernel_ms,d2h_ms,candidates,scan_points,"
           "work_items,used_cuda\n";
    wrote_header = true;
  }

  log << call_count << "," << total_ms << "," << h2d_ms << "," << kernel_ms
      << "," << d2h_ms << "," << n << "," << p << ","
      << static_cast<long long>(n) * p << "," << (used_cuda ? 1 : 0)
      << "\n";
}

void score_all_cpu_fallback(const std::vector<unsigned char>& grid, const int w,
                            const int h, const std::vector<int>& px,
                            const std::vector<int>& py,
                            const std::vector<int>& cx,
                            const std::vector<int>& cy,
                            std::vector<float>* const score) {
  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  score->assign(n, 0.0f);
  if (w <= 0 || h <= 0 || p == 0 ||
      grid.size() < static_cast<size_t>(w * h)) {
    return;
  }

  for (int i = 0; i < n; ++i) {
    int sum = 0;
    for (int j = 0; j < p; ++j) {
      const int x = px[j] + cx[i];
      const int y = py[j] + cy[i];
      if (x >= 0 && x < w && y >= 0 && y < h) {
        sum += grid[y * w + x];
      }
    }
    (*score)[i] = static_cast<float>(sum) / (255.0f * static_cast<float>(p));
  }
}

#ifdef __CUDACC__
__global__ void score_all_reduction_kernel(const unsigned char* const grid,
                                           const int w, const int h,
                                           const int* const px,
                                           const int* const py, const int p,
                                           const int* const cx,
                                           const int* const cy, const int n,
                                           float* const score) {
  extern __shared__ int partial_sum[];

  const int cand = blockIdx.x;
  const int tid = threadIdx.x;
  if (cand >= n) return;

  int local_sum = 0;
  const int cand_x = cx[cand];
  const int cand_y = cy[cand];

  for (int j = tid; j < p; j += blockDim.x) {
    const int x = px[j] + cand_x;
    const int y = py[j] + cand_y;
    if (x >= 0 && x < w && y >= 0 && y < h) {
      local_sum += grid[y * w + x];
    }
  }

  partial_sum[tid] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial_sum[tid] += partial_sum[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    score[cand] =
        static_cast<float>(partial_sum[0]) / (255.0f * static_cast<float>(p));
  }
}

bool score_all_cuda(const std::vector<unsigned char>& grid, const int w,
                    const int h, const std::vector<int>& px,
                    const std::vector<int>& py, const std::vector<int>& cx,
                    const std::vector<int>& cy,
                    std::vector<float>* const score, double* const total_ms,
                    float* const h2d_ms, float* const kernel_ms,
                    float* const d2h_ms) {
  const auto total_t0 = std::chrono::high_resolution_clock::now();

  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  score->assign(n, 0.0f);
  if (w <= 0 || h <= 0 || p == 0 ||
      grid.size() < static_cast<size_t>(w * h)) {
    if (total_ms) *total_ms = 0.0;
    return true;
  }
  if (n == 0) {
    if (total_ms) *total_ms = 0.0;
    return true;
  }

  unsigned char* d_grid = nullptr;
  int* d_px = nullptr;
  int* d_py = nullptr;
  int* d_cx = nullptr;
  int* d_cy = nullptr;
  float* d_score = nullptr;

  cudaEvent_t h2d_start;
  cudaEvent_t h2d_stop;
  cudaEvent_t kernel_start;
  cudaEvent_t kernel_stop;
  cudaEvent_t d2h_start;
  cudaEvent_t d2h_stop;
  cudaEventCreate(&h2d_start);
  cudaEventCreate(&h2d_stop);
  cudaEventCreate(&kernel_start);
  cudaEventCreate(&kernel_stop);
  cudaEventCreate(&d2h_start);
  cudaEventCreate(&d2h_stop);

  const size_t grid_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) *
                            sizeof(unsigned char);
  const size_t point_bytes = static_cast<size_t>(p) * sizeof(int);
  const size_t cand_bytes = static_cast<size_t>(n) * sizeof(int);
  const size_t score_bytes = static_cast<size_t>(n) * sizeof(float);

  bool ok = true;
  ok = ok && cudaMalloc(&d_grid, grid_bytes) == cudaSuccess;
  ok = ok && cudaMalloc(&d_px, point_bytes) == cudaSuccess;
  ok = ok && cudaMalloc(&d_py, point_bytes) == cudaSuccess;
  ok = ok && cudaMalloc(&d_cx, cand_bytes) == cudaSuccess;
  ok = ok && cudaMalloc(&d_cy, cand_bytes) == cudaSuccess;
  ok = ok && cudaMalloc(&d_score, score_bytes) == cudaSuccess;

  cudaEventRecord(h2d_start);
  ok = ok && cudaMemcpy(d_grid, grid.data(), grid_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(d_px, px.data(), point_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(d_py, py.data(), point_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(d_cx, cx.data(), cand_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(d_cy, cy.data(), cand_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  cudaEventRecord(h2d_stop);
  cudaEventSynchronize(h2d_stop);

  if (ok) {
    const int threads_per_block = 256;
    const size_t shared_bytes = threads_per_block * sizeof(int);
    cudaEventRecord(kernel_start);
    score_all_reduction_kernel<<<n, threads_per_block, shared_bytes>>>(
        d_grid, w, h, d_px, d_py, p, d_cx, d_cy, n, d_score);
    cudaEventRecord(kernel_stop);
    cudaEventSynchronize(kernel_stop);
    ok = cudaGetLastError() == cudaSuccess;
  }

  cudaEventRecord(d2h_start);
  ok = ok && cudaMemcpy(score->data(), d_score, score_bytes,
                        cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaEventRecord(d2h_stop);
  cudaEventSynchronize(d2h_stop);

  if (h2d_ms) cudaEventElapsedTime(h2d_ms, h2d_start, h2d_stop);
  if (kernel_ms) cudaEventElapsedTime(kernel_ms, kernel_start, kernel_stop);
  if (d2h_ms) cudaEventElapsedTime(d2h_ms, d2h_start, d2h_stop);

  cudaFree(d_grid);
  cudaFree(d_px);
  cudaFree(d_py);
  cudaFree(d_cx);
  cudaFree(d_cy);
  cudaFree(d_score);

  cudaEventDestroy(h2d_start);
  cudaEventDestroy(h2d_stop);
  cudaEventDestroy(kernel_start);
  cudaEventDestroy(kernel_stop);
  cudaEventDestroy(d2h_start);
  cudaEventDestroy(d2h_stop);

  const auto total_t1 = std::chrono::high_resolution_clock::now();
  if (total_ms) {
    *total_ms =
        std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();
  }
  return ok;
}
#endif

}  // namespace

void make_cand(const int min_x, const int max_x, const int min_y,
               const int max_y, const int step, std::vector<int>* const cx,
               std::vector<int>* const cy) {
  if (cx == nullptr || cy == nullptr || step <= 0) return;
  for (int x = min_x; x <= max_x; x += step) {
    for (int y = min_y; y <= max_y; y += step) {
      cx->push_back(x);
      cy->push_back(y);
    }
  }
}

void score_all(const std::vector<unsigned char>& grid, const int w,
               const int h, const std::vector<int>& px,
               const std::vector<int>& py, const std::vector<int>& cx,
               const std::vector<int>& cy, std::vector<float>* const score) {
  if (score == nullptr) return;

  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  double total_ms = 0.0;
  float h2d_ms = 0.0f;
  float kernel_ms = 0.0f;
  float d2h_ms = 0.0f;
  bool used_cuda = false;

#ifdef __CUDACC__
  used_cuda = score_all_cuda(grid, w, h, px, py, cx, cy, score, &total_ms,
                             &h2d_ms, &kernel_ms, &d2h_ms);
  if (!used_cuda) {
    const auto fallback_t0 = std::chrono::high_resolution_clock::now();
    score_all_cpu_fallback(grid, w, h, px, py, cx, cy, score);
    const auto fallback_t1 = std::chrono::high_resolution_clock::now();
    total_ms = std::chrono::duration<double, std::milli>(fallback_t1 -
                                                         fallback_t0)
                   .count();
  }
#else
  const auto fallback_t0 = std::chrono::high_resolution_clock::now();
  score_all_cpu_fallback(grid, w, h, px, py, cx, cy, score);
  const auto fallback_t1 = std::chrono::high_resolution_clock::now();
  total_ms =
      std::chrono::duration<double, std::milli>(fallback_t1 - fallback_t0)
          .count();
#endif

  static int call_count = 0;
  ++call_count;

  if (call_count <= 5 || call_count % 10 == 0) {
    WriteGpuRuntimeLog(call_count, n, p, total_ms, h2d_ms, kernel_ms, d2h_ms,
                       used_cuda);
    std::fprintf(stderr,
                 "[GPU reduction score_all] wrote runtime to %s "
                 "(call=%d total=%.6f ms h2d=%.6f ms kernel=%.6f ms "
                 "d2h=%.6f ms used_cuda=%d)\n",
                 kGpuRuntimeLogPath, call_count, total_ms, h2d_ms, kernel_ms,
                 d2h_ms, used_cuda ? 1 : 0);
    std::fflush(stderr);
  }
}

}  // namespace cartographer_parallel
