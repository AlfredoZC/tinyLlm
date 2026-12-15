// The same source runs on a real GPU (nvcc) and, without CUDA, as plain C++
// where cuda_compat.h emulates the launch with threads.
#include <vector>

#include "cuda_compat.h"
#include "test_framework.h"

__global__ void vectorAddKernel(const float* a, const float* b, float* out, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    out[index] = a[index] + b[index];
  }
}

TEST(vector_add_kernel_matches_cpu_loop) {
  constexpr int kCount = 1000;  // not a multiple of the block size: exercises the bounds check
  constexpr unsigned kBlockSize = 128;

  std::vector<float> a(kCount), b(kCount), expected(kCount);
  for (int i = 0; i < kCount; ++i) {
    a[i] = 0.5f * static_cast<float>(i);
    b[i] = 3.0f - static_cast<float>(i);
    expected[i] = a[i] + b[i];
  }
  // Sentinel output so a kernel that never ran cannot pass by accident.
  std::vector<float> result(kCount, -12345.0f);

  const size_t bytes = kCount * sizeof(float);
  float *deviceA = nullptr, *deviceB = nullptr, *deviceOut = nullptr;
  CHECK(cudaMalloc(&deviceA, bytes));
  CHECK(cudaMalloc(&deviceB, bytes));
  CHECK(cudaMalloc(&deviceOut, bytes));
  CHECK(cudaMemcpy(deviceA, a.data(), bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(deviceOut, result.data(), bytes, cudaMemcpyHostToDevice));

  launch(vectorAddKernel, dim3(cdiv(kCount, kBlockSize)), dim3(kBlockSize), deviceA, deviceB,
         deviceOut, kCount);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  CHECK(cudaMemcpy(result.data(), deviceOut, bytes, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(deviceA));
  CHECK(cudaFree(deviceB));
  CHECK(cudaFree(deviceOut));

  for (int i = 0; i < kCount; ++i) {
    EXPECT_NEAR(result[i], expected[i], 1e-6);
  }
}

int main() {
  cudaDeviceProp properties{};
  CHECK(cudaGetDeviceProperties(&properties, 0));
  std::printf("backend: %s, device: %s\n", CUDA_BACKEND, properties.name);
  return RUN_ALL_TESTS();
}
