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

const char* kGpuRuntimeLogPath =
    "/tmp/score_all_gpu_reduction_reuse_runtime.csv";

void WriteGpuRuntimeLog(const int call_count, const int n, const int p,
                        const double total_ms, const double alloc_ms,
                        const float h2d_ms, const float kernel_ms,
                        const float d2h_ms, const bool used_cuda) {
  static bool wrote_header = false;
  std::ofstream log(kGpuRuntimeLogPath, std::ios::app);
  if (!log) return;

  if (!wrote_header) {
    log << "call,total_ms,alloc_ms,h2d_ms,kernel_ms,d2h_ms,candidates,"
           "scan_points,work_items,used_cuda\n";
    wrote_header = true;
  }

  log << call_count << "," << total_ms << "," << alloc_ms << "," << h2d_ms
      << "," << kernel_ms << "," << d2h_ms << "," << n << "," << p << ","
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
struct GpuWorkspace {
  unsigned char* grid = nullptr;
  int* px = nullptr;
  int* py = nullptr;
  int* cx = nullptr;
  int* cy = nullptr;
  float* score = nullptr;

  size_t grid_bytes = 0;
  size_t px_bytes = 0;
  size_t py_bytes = 0;
  size_t cx_bytes = 0;
  size_t cy_bytes = 0;
  size_t score_bytes = 0;

  cudaEvent_t h2d_start = nullptr;
  cudaEvent_t h2d_stop = nullptr;
  cudaEvent_t kernel_start = nullptr;
  cudaEvent_t kernel_stop = nullptr;
  cudaEvent_t d2h_start = nullptr;
  cudaEvent_t d2h_stop = nullptr;
  bool events_ready = false;
};

GpuWorkspace& workspace() {
  static GpuWorkspace ws;
  return ws;
}

bool EnsureEvents(GpuWorkspace* const ws) {
  if (ws == nullptr) return false;
  if (ws->events_ready) return true;
  bool ok = true;
  ok = ok && cudaEventCreate(&ws->h2d_start) == cudaSuccess;
  ok = ok && cudaEventCreate(&ws->h2d_stop) == cudaSuccess;
  ok = ok && cudaEventCreate(&ws->kernel_start) == cudaSuccess;
  ok = ok && cudaEventCreate(&ws->kernel_stop) == cudaSuccess;
  ok = ok && cudaEventCreate(&ws->d2h_start) == cudaSuccess;
  ok = ok && cudaEventCreate(&ws->d2h_stop) == cudaSuccess;
  ws->events_ready = ok;
  return ok;
}

bool ReallocIfNeeded(void** const ptr, size_t* const capacity,
                     const size_t required) {
  if (ptr == nullptr || capacity == nullptr) return false;
  if (*capacity >= required) return true;
  if (*ptr != nullptr) {
    cudaFree(*ptr);
    *ptr = nullptr;
  }
  if (cudaMalloc(ptr, required) != cudaSuccess) return false;
  *capacity = required;
  return true;
}

bool EnsureCapacity(GpuWorkspace* const ws, const size_t grid_bytes,
                    const size_t point_bytes, const size_t cand_bytes,
                    const size_t score_bytes) {
  if (ws == nullptr) return false;
  bool ok = true;
  ok = ok && EnsureEvents(ws);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->grid),
                             &ws->grid_bytes, grid_bytes);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->px),
                             &ws->px_bytes, point_bytes);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->py),
                             &ws->py_bytes, point_bytes);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->cx),
                             &ws->cx_bytes, cand_bytes);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->cy),
                             &ws->cy_bytes, cand_bytes);
  ok = ok && ReallocIfNeeded(reinterpret_cast<void**>(&ws->score),
                             &ws->score_bytes, score_bytes);
  return ok;
}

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
                    double* const alloc_ms, float* const h2d_ms,
                    float* const kernel_ms, float* const d2h_ms) {
  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  score->assign(n, 0.0f);
  if (w <= 0 || h <= 0 || p == 0 ||
      grid.size() < static_cast<size_t>(w * h)) {
    if (total_ms) *total_ms = 0.0;
    if (alloc_ms) *alloc_ms = 0.0;
    return true;
  }
  if (n == 0) {
    if (total_ms) *total_ms = 0.0;
    if (alloc_ms) *alloc_ms = 0.0;
    return true;
  }

  const size_t grid_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) *
                            sizeof(unsigned char);
  const size_t point_bytes = static_cast<size_t>(p) * sizeof(int);
  const size_t cand_bytes = static_cast<size_t>(n) * sizeof(int);
  const size_t score_bytes = static_cast<size_t>(n) * sizeof(float);

  GpuWorkspace& ws = workspace();
  const auto alloc_t0 = std::chrono::high_resolution_clock::now();
  const bool capacity_ok =
      EnsureCapacity(&ws, grid_bytes, point_bytes, cand_bytes, score_bytes);
  const auto alloc_t1 = std::chrono::high_resolution_clock::now();
  if (alloc_ms) {
    *alloc_ms =
        std::chrono::duration<double, std::milli>(alloc_t1 - alloc_t0).count();
  }
  if (!capacity_ok) return false;

  const auto total_t0 = std::chrono::high_resolution_clock::now();

  bool ok = true;
  cudaEventRecord(ws.h2d_start);
  ok = ok && cudaMemcpy(ws.grid, grid.data(), grid_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(ws.px, px.data(), point_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(ws.py, py.data(), point_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(ws.cx, cx.data(), cand_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  ok = ok && cudaMemcpy(ws.cy, cy.data(), cand_bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess;
  cudaEventRecord(ws.h2d_stop);
  cudaEventSynchronize(ws.h2d_stop);

  if (ok) {
    const int threads_per_block = 256;
    const size_t shared_bytes = threads_per_block * sizeof(int);
    cudaEventRecord(ws.kernel_start);
    score_all_reduction_kernel<<<n, threads_per_block, shared_bytes>>>(
        ws.grid, w, h, ws.px, ws.py, p, ws.cx, ws.cy, n, ws.score);
    cudaEventRecord(ws.kernel_stop);
    cudaEventSynchronize(ws.kernel_stop);
    ok = cudaGetLastError() == cudaSuccess;
  }

  cudaEventRecord(ws.d2h_start);
  ok = ok && cudaMemcpy(score->data(), ws.score, score_bytes,
                        cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaEventRecord(ws.d2h_stop);
  cudaEventSynchronize(ws.d2h_stop);

  if (h2d_ms) cudaEventElapsedTime(h2d_ms, ws.h2d_start, ws.h2d_stop);
  if (kernel_ms) {
    cudaEventElapsedTime(kernel_ms, ws.kernel_start, ws.kernel_stop);
  }
  if (d2h_ms) cudaEventElapsedTime(d2h_ms, ws.d2h_start, ws.d2h_stop);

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
  double alloc_ms = 0.0;
  float h2d_ms = 0.0f;
  float kernel_ms = 0.0f;
  float d2h_ms = 0.0f;
  bool used_cuda = false;

#ifdef __CUDACC__
  used_cuda = score_all_cuda(grid, w, h, px, py, cx, cy, score, &total_ms,
                             &alloc_ms, &h2d_ms, &kernel_ms, &d2h_ms);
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
    WriteGpuRuntimeLog(call_count, n, p, total_ms, alloc_ms, h2d_ms, kernel_ms,
                       d2h_ms, used_cuda);
    std::fprintf(stderr,
                 "[GPU reuse score_all] wrote runtime to %s "
                 "(call=%d total=%.6f ms alloc=%.6f ms h2d=%.6f ms "
                 "kernel=%.6f ms d2h=%.6f ms used_cuda=%d)\n",
                 kGpuRuntimeLogPath, call_count, total_ms, alloc_ms, h2d_ms,
                 kernel_ms, d2h_ms, used_cuda ? 1 : 0);
    std::fflush(stderr);
  }
}

}  // namespace cartographer_parallel
