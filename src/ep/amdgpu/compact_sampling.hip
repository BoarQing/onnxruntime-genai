// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hip_custom_kernels.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

// The existing HIP EP kernel produces up to 32 sorted candidates. Only one
// lane computes the CDF, keeping the result in the same order as CPU sampling.
__global__ void PickToken(const __half* scores, const int64_t* ids, int k,
                          float top_p, float temperature, double draw, int32_t* output) {
  if (k == 1) {
    *output = static_cast<int32_t>(ids[0]);
    return;
  }
  if (__heq(scores[k - 1], scores[k])) {
    *output = -1;
    return;
  }
  float weights[32];
  float sum = 0;
  const float best = __half2float(scores[0]);
  for (int i = 0; i < k; ++i) {
    weights[i] = expf((__half2float(scores[i]) - best) * (1.0f / temperature));
    sum += weights[i];
  }
  for (int i = 0; i < k; ++i) weights[i] /= sum;
  float kept = 0;
  int count = 0;
  do {
    kept += weights[count++];
  } while (count < k && (top_p <= 0 || top_p >= 1 || kept < top_p));
  if (count < k && __heq(scores[count - 1], scores[count])) {
    *output = -1;
    return;
  }
  double cutoff = draw * kept;
  for (int i = 0; i < count - 1; ++i) {
    cutoff -= weights[i];
    if (cutoff < 0) {
      *output = static_cast<int32_t>(ids[i]);
      return;
    }
  }
  *output = static_cast<int32_t>(ids[count - 1]);
}

extern "C" __declspec(dllexport) bool OgaCompactSupported() {
  int device;
  hipDeviceProp_t properties{};
  if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess)
    return false;
  const char* arch = properties.gcnArchName;
  return std::strncmp(arch, "gfx1151", 7) == 0 && (arch[7] == 0 || arch[7] == ':');
}

extern "C" __declspec(dllexport) size_t OgaCompactScratch(int64_t vocab, int k) {
  return 512 + hip_top_k_workspace_bytes(0, 1, &vocab, k == 1 ? k : k + 1);
}

extern "C" __declspec(dllexport) int OgaCompactPick(const void* logits, int64_t vocab, int k, float p,
                                                    float temperature, double draw, void* storage,
                                                    size_t capacity, int32_t* host_id) {
  if (k < 1 || k >= 32 || capacity < OgaCompactScratch(vocab, k)) return -1;
  auto* bytes = static_cast<unsigned char*>(storage);
  auto* values = reinterpret_cast<__half*>(bytes);
  auto* ids = reinterpret_cast<int64_t*>(bytes + 64);
  auto* result = reinterpret_cast<int32_t*>(bytes + 320);
  if (hip_top_k(nullptr, logits, values, ids, 0, 1, 1, 1, &vocab, k == 1 ? k : k + 1, HIP_DTYPE_FLOAT16,
                bytes + 512, capacity - 512) != 0) return -1;
  PickToken<<<1, 1>>>(values, ids, k, p, temperature, draw, result);
  if (hipGetLastError() != hipSuccess) return -1;
  return hipMemcpy(host_id, result, sizeof(*host_id), hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}
