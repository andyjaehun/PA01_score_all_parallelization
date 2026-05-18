# PA_01 — score_all() 병렬화

OpenMP, CUDA를 이용한 score_all() 병렬화 및 성능 비교

---

## 실험 환경

- **장비**: NVIDIA Jetson Nano Developer Kit
- **CPU**: ARM Cortex-A57, 4코어
- **GPU**: Maxwell SM 5.3, 128 CUDA cores
- **OS**: Ubuntu 18.04 (Docker: dustynv/ros:melodic-ros-base-l4t-r32.7.1)
- **CUDA**: 10.2 (compute capability 5.3)

---

## 파일 구조

```
src/
├── score_all.cpp                    # 원본 CPU baseline (수정 금지)
│
├── [합성 데이터 benchmark 실험]
├── score_all_submit.cpp             # GPU CUDA 구현 (shared mem + GpuWorkspace + __ldg__)
├── score_all_CPU_boost1.cpp         # CPU -O3 + loop unrolling
├── score_all_CPU_boost2.cpp         # CPU -O3 + OpenMP static
├── score_all_CPU_boost3.cpp         # CPU -O3 + OpenMP dynamic
├── profile_score_all_multi.cpp      # GPU 멀티콜 프로파일러 (warm-up 제외)
├── profile_cpu_boost.cpp            # CPU 멀티콜 프로파일러
│
├── [rosbag 실험용 (타이밍 내장)]
├── score_all_cpu_log.cpp            # CPU 순차 + CSV 로그
├── score_all_boost1_log.cpp         # CPU -O3 + unroll + CSV 로그
├── score_all_omp_log.cpp            # CPU OpenMP static + CSV 로그
├── score_all_omp_dynamic_log.cpp    # CPU OpenMP dynamic + CSV 로그
│
└── [원본 파일]
    ├── fast_matcher.cpp
    └── fast_correlative_node.cpp

CMakeLists.txt                       # GPU 빌드 (score_all_submit.cpp)
CMakeLists_cpu_log.txt               # rosbag CPU 순차 빌드
CMakeLists_omp_log.txt               # rosbag OpenMP 빌드
```

---

## 빌드 방법

### GPU 합성 데이터 실험

```bash
# CMakeLists.txt = GPU 버전 (기본)
cd ~/catkin_ws
catkin_make -DCMAKE_BUILD_TYPE=Release
source devel/setup.bash
```

### CPU 합성 데이터 실험 (standalone)

```bash
cd ~/catkin_ws/src/cartographer_parallel/cartographer_parallel

# ARM pragma 제거 (Jetson Nano)
sed -i '/#pragma GCC target/d' src/score_all_CPU_boost1.cpp
sed -i '/#pragma GCC target/d' src/score_all_CPU_boost2.cpp
sed -i '/#pragma GCC target/d' src/score_all_CPU_boost3.cpp

# baseline -O0 + boost -O3 분리 컴파일
g++ -O0 -fopenmp -std=c++14 -I include -c src/score_all.cpp -o /tmp/score_all.o
g++ -O0 -fopenmp -std=c++14 -I include -c src/profile_cpu_boost.cpp -o /tmp/profile.o
g++ -O3 -march=native -fopenmp -std=c++14 -I include -c src/score_all_CPU_boost1.cpp -o /tmp/boost1.o
g++ -O3 -march=native -fopenmp -std=c++14 -I include -c src/score_all_CPU_boost2.cpp -o /tmp/boost2.o
g++ -O3 -march=native -fopenmp -std=c++14 -I include -c src/score_all_CPU_boost3.cpp -o /tmp/boost3.o
g++ -fopenmp /tmp/score_all.o /tmp/profile.o /tmp/boost1.o /tmp/boost2.o /tmp/boost3.o -o /tmp/profile_cpu_fair
```

### GPU 합성 데이터 실험 (standalone nvcc)

```bash
cd ~/catkin_ws/src/cartographer_parallel/cartographer_parallel

nvcc -O3 -gencode arch=compute_53,code=sm_53 -std=c++14 \
    -I include -x cu \
    src/score_all_submit.cpp \
    src/profile_score_all_multi.cpp \
    -o /tmp/profile_gpu
```

---

## 실행 방법

### CPU 합성 데이터

```bash
OMP_NUM_THREADS=4 /tmp/profile_cpu_fair
```

### GPU 합성 데이터

```bash
rm -f /tmp/score_all_runtime.csv
/tmp/profile_gpu
```

### rosbag CPU 순차 실험

```bash
# CMakeLists.txt를 CMakeLists_cpu_log.txt 내용으로 교체 후
catkin_make -DCMAKE_BUILD_TYPE=Release
source devel/setup.bash
rm -f /tmp/score_all_cpu_runtime.csv
roslaunch cartographer_parallel cartographer_parallel_with_bag.launch ns:="student_06"
```

### rosbag OpenMP 실험

```bash
# CMakeLists.txt를 CMakeLists_omp_log.txt 내용으로 교체 후
catkin_make -DCMAKE_BUILD_TYPE=Release
source devel/setup.bash
rm -f /tmp/score_all_omp_runtime.csv
roslaunch cartographer_parallel cartographer_parallel_with_bag.launch ns:="student_06"
```

---

## 주요 결과

### rosbag 실험 결과

| 버전 | Steady Mean |
|------|------------|
| CPU baseline | 0.352 ms |
| CPU boost1 (-O3) | 0.325 ms |
| CPU boost2 (OpenMP static) | 0.320 ms |
| CPU boost3 (OpenMP dynamic) | 0.321 ms |
| GPU CUDA | 0.768 ms |

rosbag 데이터(candidates=256, scan_points=1081)가 너무 작아 GPU overhead가 우세하였음.

### 합성 데이터 실험 결과 (candidates=1681, scan_points=10000)

| 버전 | Steady Mean | Speedup |
|------|------------|---------|
| CPU baseline (-O0) | 699.990 ms | 1.00x |
| CPU boost1 (-O3) | 73.496 ms | 9.52x |
| CPU boost2 (OpenMP static) | 35.946 ms | 19.47x |
| CPU boost3 (OpenMP dynamic) | 35.788 ms | 19.56x |
| **GPU CUDA** | **15.750 ms** | **44.44x** |

---

## Correctness

모든 버전에서 CPU baseline과 score 비교 결과 `max_diff = 0.000000` (PASS)
