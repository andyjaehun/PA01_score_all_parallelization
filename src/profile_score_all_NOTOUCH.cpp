#include "cartographer_parallel/assignment.h"
#include <chrono>
#include <iostream>
#include <vector>

int main() {
  const int w = 1000;
  const int h = 1000;

  std::vector<unsigned char> grid(w * h, 100);

  std::vector<int> px;
  std::vector<int> py;
  std::vector<int> cx;
  std::vector<int> cy;
  std::vector<float> score;

  for (int i = 0; i < 10000; ++i) {
    px.push_back(i % 100);
    py.push_back((i / 100) % 100);
  }

  cartographer_parallel::make_cand(-100, 100, -100, 100, 5, &cx, &cy);

  auto start = std::chrono::high_resolution_clock::now();

  cartographer_parallel::score_all(grid, w, h, px, py, cx, cy, &score);

  auto end = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> elapsed = end - start;

  std::cout << "score_all elapsed time: "
            << elapsed.count()
            << " sec"
            << std::endl;

  std::cout << "candidate size: " << cx.size() << std::endl;
  std::cout << "point size: " << px.size() << std::endl;
  std::cout << "score size: " << score.size() << std::endl;

  return 0;
}