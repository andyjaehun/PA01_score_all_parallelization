#include "cartographer_parallel/assignment.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace cartographer_parallel {
namespace {

struct RuntimeSummary {
  int calls = 0;
  double total_ms = 0.0;
  double min_ms = std::numeric_limits<double>::max();
  double max_ms = 0.0;
  long long total_work_items = 0;
};

RuntimeSummary& summary() {
  static RuntimeSummary s;
  return s;
}

void print_summary() {
  const RuntimeSummary& s = summary();
  if (s.calls == 0) return;
  std::printf("[CPU runtime3 score_all-summary] calls=%d avg=%.6f ms "
              "min=%.6f ms max=%.6f ms total=%.6f ms avg_work=%.1f\n",
              s.calls, s.total_ms / s.calls, s.min_ms, s.max_ms, s.total_ms,
              static_cast<double>(s.total_work_items) / s.calls);
  std::fflush(stdout);
}

void register_summary_once() {
  static bool registered = false;
  if (!registered) {
    std::atexit(print_summary);
    registered = true;
  }
}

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
  register_summary_once();

  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
  const long long work_items = static_cast<long long>(n) * p;

  const auto t0 = std::chrono::high_resolution_clock::now();

  score->assign(n, 0.0f);
  if (w > 0 && h > 0 && p > 0 &&
      grid.size() >= static_cast<size_t>(w * h)) {
    for (int i = 0; i < n; ++i) {
      int sum = 0;
      for (int j = 0; j < p; ++j) {
        const int x = px[j] + cx[i];
        const int y = py[j] + cy[i];
        if (x >= 0 && x < w && y >= 0 && y < h) {
          sum += grid[y * w + x];
        }
      }
      (*score)[i] =
          static_cast<float>(sum) / (255.0f * static_cast<float>(p));
    }
  }

  const auto t1 = std::chrono::high_resolution_clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  RuntimeSummary& s = summary();
  ++s.calls;
  s.total_ms += ms;
  s.min_ms = std::min(s.min_ms, ms);
  s.max_ms = std::max(s.max_ms, ms);
  s.total_work_items += work_items;
}

}  // namespace cartographer_parallel
