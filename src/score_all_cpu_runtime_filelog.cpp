#include "cartographer_parallel/assignment.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>

namespace cartographer_parallel {
namespace {

const char* kRuntimeLogPath = "/tmp/score_all_runtime.csv";

void WriteRuntimeLog(const int call_count, const double avg_ms,
                     const double last_ms, const int n, const int p) {
  static bool wrote_header = false;
  std::ofstream log(kRuntimeLogPath, std::ios::app);
  if (!log) return;

  if (!wrote_header) {
    log << "call,avg_ms,last_ms,candidates,scan_points,work_items\n";
    wrote_header = true;
  }

  log << call_count << "," << avg_ms << "," << last_ms << "," << n << ","
      << p << "," << static_cast<long long>(n) * p << "\n";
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

  const auto t0 = std::chrono::high_resolution_clock::now();

  const int n = std::min(cx.size(), cy.size());
  const int p = std::min(px.size(), py.size());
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

  static int call_count = 0;
  static double total_ms = 0.0;
  ++call_count;
  total_ms += ms;

  // File logging is done after timing, so disk I/O is not included in last_ms.
  if (call_count <= 5 || call_count % 10 == 0) {
    WriteRuntimeLog(call_count, total_ms / call_count, ms, n, p);
    std::fprintf(stderr,
                 "[CPU filelog score_all] wrote runtime to %s "
                 "(call=%d avg=%.6f ms last=%.6f ms)\n",
                 kRuntimeLogPath, call_count, total_ms / call_count, ms);
    std::fflush(stderr);
  }
}

}  // namespace cartographer_parallel
