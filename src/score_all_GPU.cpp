#include "cartographer_parallel/assignment.h"

#include <algorithm>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace cartographer_parallel {
namespace {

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
__global__ void score_all_kernel(const unsigned char* const grid, const int w,
                                 const int h, const int* const px,
                                 const int* const py, const int p,
                                 const int* const cx, const int* const cy,
                                 const int n, float* const score) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  int sum = 0;
  for (int j = 0; j < p; ++j) {
    const int x = px[j] + cx[i];
    const int y = py[j] + cy[i];
    if (x >= 0 && x < w && y >= 0 && y < h) {
      sum += grid[y * w + x];
    }
  }
  score[i] = static_cast<float>(sum) / (255.0f * static_cast<float>(p));
}

bool score_all_cuda(const std::vector<unsigned char>& grid, const int w,
                    const int h, const std::vector<int>& px,
                    const std::vector<int>& py, const std::vector<int>& cx,
                    const std::vector<int>& cy,
                    std::vector<float>* const score) {
  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  score->assign(n, 0.0f);
  if (w <= 0 || h <= 0 || p == 0 ||
      grid.size() < static_cast<size_t>(w * h)) {
    return true;
  }
  if (n == 0) return true;

  unsigned char* d_grid = nullptr;
  int* d_px = nullptr;
  int* d_py = nullptr;
  int* d_cx = nullptr;
  int* d_cy = nullptr;
  float* d_score = nullptr;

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

  if (ok) {
    const int threads_per_block = 256;
    const int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    score_all_kernel<<<num_blocks, threads_per_block>>>(
        d_grid, w, h, d_px, d_py, p, d_cx, d_cy, n, d_score);
    ok = cudaGetLastError() == cudaSuccess;
  }

  ok = ok && cudaMemcpy(score->data(), d_score, score_bytes,
                        cudaMemcpyDeviceToHost) == cudaSuccess;

  cudaFree(d_grid);
  cudaFree(d_px);
  cudaFree(d_py);
  cudaFree(d_cx);
  cudaFree(d_cy);
  cudaFree(d_score);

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

#ifdef __CUDACC__
  if (score_all_cuda(grid, w, h, px, py, cx, cy, score)) return;
#endif

  score_all_cpu_fallback(grid, w, h, px, py, cx, cy, score);
}

}  // namespace cartographer_parallel
