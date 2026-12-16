/*
* Copyright (c) 2024 by SageAttention team.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*   http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*
* OPT-IN M2 path for SM75: int8 QK + int8 PV.
* Derived from the NVIDIA/ComfyUI reference (qk_int_sv_i8_cuda_comfy.cuh):
* softmax probabilities are quantized to unsigned INT8 (0..255) and V to
* signed INT8 per channel, so PV runs on u8s8 tensor cores. On SM75 the
* reference m16n8k32 u8s8 instruction does not exist; mma_sync_m16n8k32_row_col_
* u8s8s32 in mma.cuh transparently falls back to 4 x m8n8k16, and the V operand
* is pre-permuted by the quantizer into the m8n8k16 layout.
*/

#include "../torch_compat.h"

#include "../utils.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>
#include <torch/extension.h>

#include "../cp_async.cuh"
#include "../mma.cuh"
#include "../permuted_smem.cuh"
#include "../math.cuh"
#include "../dispatch_utils.h"

#include "attn_utils.cuh"
#include "attn_cuda_sm80.h"

// ----------------------------------------------------------------------------
// Comfy-kitchen-derived helpers, inlined so this TU stays self-contained
// (file structure identical to the original sage repo: no extra headers).
// ----------------------------------------------------------------------------
namespace comfy_kit {

__device__ __forceinline__ float warp_reduce_fmax(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  return v;
}

__device__ __forceinline__ int8_t float_to_int8_rn(float value) {
  int32_t quantized;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;"
               : "=r"(quantized)
               : "f"(value));
  return static_cast<int8_t>(quantized);
}

__device__ __forceinline__ int8_t quant_int8_rcp(float v, float inv_scale) {
  return float_to_int8_rn(v * inv_scale);
}

// ptr must be 4-byte aligned.
__device__ __forceinline__ void store4_i8(int8_t *ptr, int8_t a, int8_t b,
                                          int8_t c, int8_t d) {
  *reinterpret_cast<int32_t *>(ptr) =
      (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) |
      ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

// 4-element vectorized loads (float2 for 16-bit types, float4 for fp32).
template <typename T>
struct VectorLoader4;

template <>
struct VectorLoader4<half> {
  __forceinline__ __device__ static void load(const half *ptr, float *out) {
    float2 raw = __ldg(reinterpret_cast<const float2 *>(ptr));
    const half *vals = reinterpret_cast<const half *>(&raw);
    out[0] = static_cast<float>(vals[0]);
    out[1] = static_cast<float>(vals[1]);
    out[2] = static_cast<float>(vals[2]);
    out[3] = static_cast<float>(vals[3]);
  }
};

template <>
struct VectorLoader4<nv_bfloat16> {
  __forceinline__ __device__ static void load(const nv_bfloat16 *ptr, float *out) {
    float2 raw = __ldg(reinterpret_cast<const float2 *>(ptr));
    const nv_bfloat16 *vals = reinterpret_cast<const nv_bfloat16 *>(&raw);
    out[0] = static_cast<float>(vals[0]);
    out[1] = static_cast<float>(vals[1]);
    out[2] = static_cast<float>(vals[2]);
    out[3] = static_cast<float>(vals[3]);
  }
};

template <>
struct VectorLoader4<float> {
  __forceinline__ __device__ static void load(const float *ptr, float *out) {
    float4 raw = __ldg(reinterpret_cast<const float4 *>(ptr));
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  }
};

} // namespace comfy_kit

// Runtime fp16/bf16/fp32 dispatch for the per-thread QK quantizer.
#define KITCHEN_DISPATCH_FP_DTYPE(dtype_code, type_name, ...)                 \
  [&] {                                                                       \
    switch (dtype_code) {                                                     \
      case 0: {                                                               \
        using type_name = float;                                              \
        return __VA_ARGS__();                                                 \
      }                                                                       \
      case 1: {                                                               \
        using type_name = half;                                               \
        return __VA_ARGS__();                                                 \
      }                                                                       \
      case 2: {                                                               \
        using type_name = nv_bfloat16;                                        \
        return __VA_ARGS__();                                                 \
      }                                                                       \
      default:                                                                \
        throw std::runtime_error(                                             \
            "unsupported dtype code for per-thread QK quantization");         \
    }                                                                         \
  }()

// =============================================================================
// Per-thread QK quantization + reference int8 PV kernel (comfy-kitchen
// behavior, inlined into this TU; file structure matches the original sage
// repo). The per-thread quantizer applies a block-Hadamard rotation to Q and K
// (dot-product preserving, kills outliers) and optionally centers K on a
// sampled anchor key; the kernel consumes the kitchen per-thread scale layout.
// =============================================================================

// A fixed random diagonal makes the following Hadamard a randomized
// orthogonal transform instead of aligning every row to the same structured
// basis. Q and K use the same signs, so their exact dot product is unchanged.
__device__ __forceinline__ void convrot4(float *values) {
  const float x0 = values[0];
  const float x1 = values[1];
  const float x2 = values[2];
  const float x3 = values[3];
  const float a0 = x0 + x1;
  const float a1 = x0 - x1;
  const float a2 = x2 + x3;
  const float a3 = x2 - x3;
  values[0] = (a0 + a2) * 0.5f;
  values[1] = (a1 + a3) * 0.5f;
  values[2] = (a0 - a2) * 0.5f;
  values[3] = (a1 - a3) * 0.5f;
}

__device__ __forceinline__ void apply_convrot_sign128(float *values,
                                                      const int lane) {
  constexpr uint32_t signs_0 = 0x1035997bu;
  constexpr uint32_t signs_1 = 0x8087f5eeu;
  constexpr uint32_t signs_2 = 0xee2e4e1au;
  constexpr uint32_t signs_3 = 0x71132418u;
  const uint32_t signs =
      lane < 8    ? signs_0
      : lane < 16 ? signs_1
      : lane < 24 ? signs_2
                  : signs_3;
  const int shift = (lane & 7) * 4;
#pragma unroll
  for (int channel = 0; channel < 4; ++channel) {
    const uint32_t flip = ((signs >> (shift + channel)) & 1u) ^ 1u;
    values[channel] =
        __uint_as_float(__float_as_uint(values[channel]) ^ (flip << 31));
  }
}

__device__ __forceinline__ void convrot64(float *values) {
  convrot4(values);
  const int half_lane = threadIdx.x & 15;
  const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;

#pragma unroll
  for (int bit = 1; bit < 16; bit <<= 1) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float other = __shfl_xor_sync(mask, values[c], bit, 16);
      values[c] =
          (half_lane & bit) ? other - values[c] : values[c] + other;
    }
  }

#pragma unroll
  for (int c = 0; c < 4; ++c)
    values[c] *= 0.25f;
}

__device__ __forceinline__ void convrot128_plain(float *values) {
  convrot4(values);
  const int lane = threadIdx.x & 31;

#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float other = __shfl_xor_sync(0xffffffffu, values[c], bit);
      values[c] = (lane & bit) ? other - values[c] : values[c] + other;
    }
  }

#pragma unroll
  for (int c = 0; c < 4; ++c)
    values[c] *= 0.1767766952966369f;
}

__device__ __forceinline__ void convrot128(float *values) {
  apply_convrot_sign128(values, threadIdx.x & 31);
  convrot128_plain(values);
}

// ---------------------------------------------------------------------------
// Q processing: per-thread quantization, WARPQ rows per warp group, ROTATION
// applied before the abs-max scale so the rotated range drives the scale.
// ---------------------------------------------------------------------------
#pragma nv_diag_suppress 1056
template <typename T, int NR, int BLKQ, int WARPQ, int CHANNEL_TILES,
          int ROTATION, bool ALIGNED4>
__forceinline__ __device__ void
process_q(const T *__restrict__ in, int8_t *__restrict__ out,
          float *__restrict__ sc_buf, const int oblk, const int L,
          const int C, const int64_t stride_n) {
  constexpr int NSUB = BLKQ / WARPQ;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const int otld = wid * 2 + g;
    const int base = (oblk / NSUB) * BLKQ + (oblk % NSUB) * WARPQ + otld;

    float v[CHANNEL_TILES * NR * 4];
    float mx = 0.f;

#pragma unroll
    for (int i = 0; i < CHANNEL_TILES * NR * 4; ++i)
      v[i] = 0.f;

#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int tile_base = tile * NR * 4;
      if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
            comfy_kit::VectorLoader4<T>::load(&in[(int64_t)n * stride_n + ch], &v[vi]);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[vi]), fabsf(v[vi + 1])),
                                 fmaxf(fabsf(v[vi + 2]), fabsf(v[vi + 3]))));
          }
        }
      } else if (ch < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              v[vi + c] =
                  (ch + c < C)
                      ? static_cast<float>(
                            __ldg(&in[(int64_t)n * stride_n + ch + c]))
                      : 0.f;
              mx = fmaxf(mx, fabsf(v[vi + c]));
            }
          }
        }
      }
    }

    if constexpr (ROTATION != 0) {
#pragma unroll
      for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          if constexpr (ROTATION == 128)
            convrot128(&v[(tile * NR + j) * 4]);
          else if constexpr (ROTATION == 129)
            convrot128_plain(&v[(tile * NR + j) * 4]);
          else if constexpr (ROTATION == 64)
            convrot64(&v[(tile * NR + j) * 4]);
          else
            convrot4(&v[(tile * NR + j) * 4]);
        }
      }
      mx = 0.f;
#pragma unroll
      for (int j = 0; j < CHANNEL_TILES * NR * 4; ++j)
        mx = fmaxf(mx, fabsf(v[j]));
    }

    mx = comfy_kit::warp_reduce_fmax(mx);
    const float sc = mx / 127.f + 1e-7f;
    const float inv_sc = 1.f / sc;

    if (lane == 0)
      sc_buf[oblk * 8 + otld] = sc;

#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int tile_base = tile * NR * 4;
      if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
            comfy_kit::store4_i8(&out[(int64_t)n * C + ch],
                                 comfy_kit::quant_int8_rcp(v[vi], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 1], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 2], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 3], inv_sc));
          }
        }
      } else if (ch < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (ch + c < C)
                out[(int64_t)n * C + ch + c] =
                    comfy_kit::quant_int8_rcp(v[vi + c], inv_sc);
            }
          }
        }
      }
    }
  }
}
#pragma nv_diag_default 1056

// ---------------------------------------------------------------------------
// K processing: same per-thread quantization; when anchor_index >= 0 the
// anchor key is subtracted before abs-max / rotation / quantization (exactly
// softmax-invariant, shrinks the quantized range).
// ---------------------------------------------------------------------------
template <typename T, int NL, int WARPK, int CHANNEL_TILES, int ROTATION,
          bool ALIGNED4>
__forceinline__ __device__ void
process_k(const T *__restrict__ in, int8_t *__restrict__ out,
          float *__restrict__ sc_buf, const int oblk, const int L, const int C,
          const int anchor_index, const int64_t stride_n) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int otld = wid;

  float bias[CHANNEL_TILES * 4];
#pragma unroll
  for (int i = 0; i < CHANNEL_TILES * 4; ++i)
    bias[i] = 0.f;

  if (anchor_index >= 0) {
#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int64_t anchor_offset =
          (int64_t)anchor_index * stride_n + ch;
      if (ALIGNED4 || ch + 3 < C) {
        comfy_kit::VectorLoader4<T>::load(&in[anchor_offset], &bias[tile * 4]);
      } else if (ch < C) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          bias[tile * 4 + c] =
              (ch + c < C)
                  ? static_cast<float>(__ldg(&in[anchor_offset + c]))
                  : 0.f;
      }
    }
  }

  float v[CHANNEL_TILES * 2 * NL * 4];
  float mx = 0.f;

#pragma unroll
  for (int i = 0; i < CHANNEL_TILES * 2 * NL * 4; ++i)
    v[i] = 0.f;

#pragma unroll
  for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
    const int ch = tile * 128 + (lane << 2);
    const int tile_base = tile * 2 * NL * 4;
    if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
            comfy_kit::VectorLoader4<T>::load(&in[(int64_t)n * stride_n + ch], &v[vi]);
#pragma unroll
            for (int c = 0; c < 4; ++c)
              v[vi + c] -= bias[tile * 4 + c];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[vi]), fabsf(v[vi + 1])),
                                 fmaxf(fabsf(v[vi + 2]), fabsf(v[vi + 3]))));
          }
        }
      }
    } else if (ch < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              v[vi + c] =
                  (ch + c < C)
                      ? static_cast<float>(
                            __ldg(&in[(int64_t)n * stride_n + ch + c])) -
                            bias[tile * 4 + c]
                      : 0.f;
              mx = fmaxf(mx, fabsf(v[vi + c]));
            }
          }
        }
      }
    }
  }

  if constexpr (ROTATION != 0) {
#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
#pragma unroll
      for (int j = 0; j < 2 * NL; ++j) {
        if constexpr (ROTATION == 128)
          convrot128(&v[(tile * 2 * NL + j) * 4]);
        else if constexpr (ROTATION == 129)
          convrot128_plain(&v[(tile * 2 * NL + j) * 4]);
        else if constexpr (ROTATION == 64)
          convrot64(&v[(tile * 2 * NL + j) * 4]);
        else
          convrot4(&v[(tile * 2 * NL + j) * 4]);
      }
    }
    mx = 0.f;
#pragma unroll
    for (int j = 0; j < CHANNEL_TILES * 2 * NL * 4; ++j)
      mx = fmaxf(mx, fabsf(v[j]));
  }

  mx = comfy_kit::warp_reduce_fmax(mx);
  const float sc = mx / 127.f + 1e-7f;
  const float inv_sc = 1.f / sc;

  if (lane == 0)
    sc_buf[oblk * 4 + otld] = sc;

#pragma unroll
  for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
    const int ch = tile * 128 + (lane << 2);
    const int tile_base = tile * 2 * NL * 4;
    if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
            comfy_kit::store4_i8(&out[(int64_t)n * C + ch],
                                 comfy_kit::quant_int8_rcp(v[vi], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 1], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 2], inv_sc),
                                 comfy_kit::quant_int8_rcp(v[vi + 3], inv_sc));
          }
        }
      }
    } else if (ch < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (ch + c < C)
                out[(int64_t)n * C + ch + c] =
                    comfy_kit::quant_int8_rcp(v[vi + c], inv_sc);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Model-independent K stabilization detector: samples nine evenly spaced keys
// per (batch, head), picks the sampled key that minimizes residual energy, and
// enables centering only when it reduces sampled energy without increasing
// sampled abs-max by more than 12.5%.
// ---------------------------------------------------------------------------
constexpr int CENTER_DETECT_THREADS = 128;
constexpr int CENTER_SAMPLES = 9;
constexpr int CENTER_MAX_CHANNELS = 256;

template <typename T>
__global__ __launch_bounds__(CENTER_DETECT_THREADS) void detect_k_anchor(
    const T *__restrict__ k_in, int *__restrict__ anchor_indices, const int Lk,
    const int C, const int H_kv, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_n) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t bh_offset =
      (int64_t)b * stride_b + (int64_t)h * stride_h;

  __shared__ float samples[CENTER_SAMPLES * CENTER_MAX_CHANNELS];
  __shared__ float warp_original_energy[4];
  __shared__ float warp_original_max[4];
  __shared__ float warp_candidate_distance[CENTER_SAMPLES][4];
  __shared__ float warp_best_energy[4];
  __shared__ float warp_best_max[4];
  __shared__ int selected_candidate;

  for (int index = tid; index < CENTER_SAMPLES * C;
       index += CENTER_DETECT_THREADS) {
    const int sample = index / C;
    const int channel = index - sample * C;
    const int row = sample * (Lk - 1) / (CENTER_SAMPLES - 1);
    samples[index] = static_cast<float>(
        __ldg(&k_in[bh_offset + (int64_t)row * stride_n + channel]));
  }
  __syncthreads();

  float original_energy = 0.f;
  float original_max = 0.f;
  float candidate_distance[CENTER_SAMPLES];
#pragma unroll
  for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
    candidate_distance[candidate] = 0.f;
  }

  for (int channel = tid; channel < C; channel += CENTER_DETECT_THREADS) {
    float channel_sum = 0.f;
#pragma unroll
    for (int sample = 0; sample < CENTER_SAMPLES; ++sample) {
      const float value = samples[sample * C + channel];
      original_energy = fmaf(value, value, original_energy);
      original_max = fmaxf(original_max, fabsf(value));
      channel_sum += value;
    }
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      const float distance =
          CENTER_SAMPLES * samples[candidate * C + channel] - channel_sum;
      candidate_distance[candidate] =
          fmaf(distance, distance, candidate_distance[candidate]);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    original_energy +=
        __shfl_down_sync(0xffffffffu, original_energy, offset);
    original_max = fmaxf(
        original_max, __shfl_down_sync(0xffffffffu, original_max, offset));
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      candidate_distance[candidate] += __shfl_down_sync(
          0xffffffffu, candidate_distance[candidate], offset);
    }
  }

  if (lane == 0) {
    warp_original_energy[warp] = original_energy;
    warp_original_max[warp] = original_max;
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      warp_candidate_distance[candidate][warp] =
          candidate_distance[candidate];
    }
  }
  __syncthreads();

  if (tid == 0) {
    int best_candidate = 0;
    float best_distance = 3.402823466e+38F;
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      float distance = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        distance += warp_candidate_distance[candidate][w];
      }
      if (distance < best_distance) {
        best_candidate = candidate;
        best_distance = distance;
      }
    }
    selected_candidate = best_candidate;
  }
  __syncthreads();

  float best_energy = 0.f;
  float best_max = 0.f;
  for (int channel = tid; channel < C; channel += CENTER_DETECT_THREADS) {
    const float anchor = samples[selected_candidate * C + channel];
#pragma unroll
    for (int sample = 0; sample < CENTER_SAMPLES; ++sample) {
      const float residual = samples[sample * C + channel] - anchor;
      best_energy = fmaf(residual, residual, best_energy);
      best_max = fmaxf(best_max, fabsf(residual));
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    best_energy += __shfl_down_sync(0xffffffffu, best_energy, offset);
    best_max = fmaxf(
        best_max, __shfl_down_sync(0xffffffffu, best_max, offset));
  }
  if (lane == 0) {
    warp_best_energy[warp] = best_energy;
    warp_best_max[warp] = best_max;
  }
  __syncthreads();

  if (tid == 0) {
    float total_original_energy = 0.f;
    float total_original_max = 0.f;
    float total_best_energy = 0.f;
    float total_best_max = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      total_original_energy += warp_original_energy[w];
      total_original_max =
          fmaxf(total_original_max, warp_original_max[w]);
      total_best_energy += warp_best_energy[w];
      total_best_max = fmaxf(total_best_max, warp_best_max[w]);
    }

    const bool improves_range =
        total_best_energy < total_original_energy &&
        total_best_max <= total_original_max * 1.125f;
    anchor_indices[b * H_kv + h] =
        improves_range
            ? selected_candidate * (Lk - 1) / (CENTER_SAMPLES - 1)
            : -1;
  }
}

// ---------------------------------------------------------------------------
// Standalone Q and K kernels (launched on separate streams / grids).
// ---------------------------------------------------------------------------
template <typename T, int NR, int BLKQ, int WARPQ, int CHANNEL_TILES,
          int ROTATION, bool ALIGNED4>
__global__ __launch_bounds__(128, 4) void quant_q_kernel(
    const T *__restrict__ q_in, int8_t *__restrict__ q_out,
    float *__restrict__ q_sb, const int Lq, const int C, const int H_q,
    const int q_sc_per_h, const int64_t stride_b, const int64_t stride_h,
    const int64_t stride_n) {
  const int oblk = blockIdx.x;
  const int h = blockIdx.y, b = blockIdx.z;
  const int64_t in_bh = (int64_t)b * stride_b + (int64_t)h * stride_h;
  const int64_t out_bh = ((int64_t)b * H_q + h) * Lq * C;
  const int64_t sbh = ((int64_t)b * H_q + h) * q_sc_per_h;
  process_q<T, NR, BLKQ, WARPQ, CHANNEL_TILES, ROTATION, ALIGNED4>(
      q_in + in_bh, q_out + out_bh, q_sb + sbh, oblk, Lq, C, stride_n);
}

template <typename T, int NL, int WARPK, int CHANNEL_TILES, int ROTATION,
          bool ALIGNED4>
__global__ __launch_bounds__(128, 4) void quant_k_kernel(
    const T *__restrict__ k_in, int8_t *__restrict__ k_out,
    float *__restrict__ k_sb, const int *__restrict__ anchor_indices,
    const int Lk, const int C,
    const int H_kv, const int k_sc_per_h, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_n) {
  const int oblk = blockIdx.x;
  const int h = blockIdx.y, b = blockIdx.z;
  const int64_t in_bh = (int64_t)b * stride_b + (int64_t)h * stride_h;
  const int64_t out_bh = ((int64_t)b * H_kv + h) * Lk * C;
  const int64_t sbh = ((int64_t)b * H_kv + h) * k_sc_per_h;
  const int anchor_index = __ldg(&anchor_indices[b * H_kv + h]);
  process_k<T, NL, WARPK, CHANNEL_TILES, ROTATION, ALIGNED4>(
      k_in + in_bh, k_out + out_bh, k_sb + sbh, oblk, Lk, C, anchor_index,
      stride_n);
}

// ---------------------------------------------------------------------------
// Fused Q+K kernel – fallback for non-standard tile configs.
// ---------------------------------------------------------------------------
template <typename T, int NR, int NL, int BLKQ, int WARPQ, int BLKK, int WARPK,
          int CHANNEL_TILES, int ROTATION, bool ALIGNED4>
__global__ __launch_bounds__(128, 3) void quant_qk_fused(
    const T *__restrict__ q_in, int8_t *__restrict__ q_out,
    float *__restrict__ q_sb, const T *__restrict__ k_in,
    int8_t *__restrict__ k_out, float *__restrict__ k_sb,
    const int *__restrict__ anchor_indices,
    const int Lq, const int Lk, const int C, const int q_oblk_count,
    const int H_q, const int H_kv, const int q_sc_per_h, const int k_sc_per_h,
    const int64_t q_stride_b, const int64_t q_stride_h,
    const int64_t q_stride_n, const int64_t k_stride_b,
    const int64_t k_stride_h, const int64_t k_stride_n) {
  const int h = blockIdx.y, b = blockIdx.z;

  if (blockIdx.x < (unsigned)q_oblk_count) {
    if (h >= H_q)
      return;
    const int64_t in_bh = (int64_t)b * q_stride_b + (int64_t)h * q_stride_h;
    const int64_t out_bh = ((int64_t)b * H_q + h) * Lq * C;
    const int64_t sbh = ((int64_t)b * H_q + h) * q_sc_per_h;
    process_q<T, NR, BLKQ, WARPQ, CHANNEL_TILES, ROTATION, ALIGNED4>(
        q_in + in_bh, q_out + out_bh, q_sb + sbh, blockIdx.x, Lq, C,
        q_stride_n);
  } else {
    if (h >= H_kv)
      return;
    const int64_t in_bh = (int64_t)b * k_stride_b + (int64_t)h * k_stride_h;
    const int64_t out_bh = ((int64_t)b * H_kv + h) * Lk * C;
    const int64_t sbh = ((int64_t)b * H_kv + h) * k_sc_per_h;
    const int anchor_index = __ldg(&anchor_indices[b * H_kv + h]);
    process_k<T, NL, WARPK, CHANNEL_TILES, ROTATION, ALIGNED4>(
        k_in + in_bh, k_out + out_bh, k_sb + sbh,
        (int)blockIdx.x - q_oblk_count, Lk, C, anchor_index, k_stride_n);
  }
}

// Host entry: per-thread QK quantization (rotation + anchor centering) with
// kitchen's scale layout, consumable by the kernel's kPerThread branch.
void launch_quant_qk_per_thread_int8(
    const void *q, void *q_int8, void *q_scale, const void *k, void *k_int8,
    void *k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
    int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
    int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void *anchor_indices,
    cudaStream_t stream) {
  if (C != 64 && C != 128 && C != 256) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: padded head_dim must be 64, 128, or 256");
  }
  const int expected_warpq = C == 256 ? 16 : 32;
  if (BLKQ != 128 || WARPQ != expected_warpq ||
      (BLKK != 64 && BLKK != 128) || WARPK != BLKK ||
      (C == 64 && BLKK != 64)) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: unsupported block/warp configuration");
  }
  if (!anchor_indices) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: anchor_indices scratch is required");
  }
  const size_t element_size = input_dtype_code == 0 ? sizeof(float) : sizeof(half);
  const size_t vector_size = 4 * element_size;
  const auto stride_ok = [](int64_t stride, int extent) {
    return extent < 2 || (stride > 0 && stride % 4 == 0);
  };
  const auto is_vector_aligned = [vector_size, &stride_ok](const void *ptr, int64_t stride_b,
                                                            int64_t stride_h, int64_t stride_n,
                                                            int extent_b, int extent_h,
                                                            int extent_n) {
    return reinterpret_cast<uintptr_t>(ptr) % vector_size == 0 &&
           stride_ok(stride_b, extent_b) && stride_ok(stride_h, extent_h) &&
           stride_ok(stride_n, extent_n);
  };
  if (!is_vector_aligned(q, q_stride_b, q_stride_h, q_stride_n, B, H_q, Lq) ||
      !is_vector_aligned(k, k_stride_b, k_stride_h, k_stride_n, B, H_kv, Lk)) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: Q/K base pointers and B/H/N strides must preserve 4-element alignment");
  }

  const int q_oblk = (Lq + BLKQ - 1) / BLKQ * (BLKQ / WARPQ);
  const int k_oblk = (Lk + BLKK - 1) / BLKK * (BLKK / WARPK);
  const int q_sc_per_h = q_oblk * 8;
  const int k_sc_per_h = k_oblk * 4;
  auto *anchor_ptr = static_cast<int *>(anchor_indices);
  dim3 gd(H_kv, B);
  KITCHEN_DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
    detect_k_anchor<T><<<gd, CENTER_DETECT_THREADS, 0, stream>>>(
        (const T *)k, anchor_ptr, Lk, C, H_kv, k_stride_b, k_stride_h,
        k_stride_n);
  });
  cudaError_t anchor_error = cudaGetLastError();
  if (anchor_error != cudaSuccess) {
    throw std::runtime_error(std::string("detect_k_anchor kernel launch failed: ") +
                             cudaGetErrorString(anchor_error));
  }

#define LAUNCH_SPLIT(T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4)                   \
  do {                                                                         \
    dim3 gq(q_oblk, H_q, B);                                                   \
    quant_q_kernel<T, NR, BQ, WQ, CT, ROT, A4>                                 \
        <<<gq, 128, 0, stream>>>((const T *)q, (int8_t *)q_int8,               \
                                 (float *)q_scale, Lq, C, H_q, q_sc_per_h,     \
                                 q_stride_b, q_stride_h, q_stride_n);           \
    cudaError_t q_error = cudaGetLastError();                                   \
    if (q_error != cudaSuccess)                                                 \
      throw std::runtime_error(std::string("quant_q kernel launch failed: ") + \
                               cudaGetErrorString(q_error));                    \
    dim3 gk(k_oblk, H_kv, B);                                                  \
    quant_k_kernel<T, NL, WK, CT, ROT, A4>                                     \
        <<<gk, 128, 0, stream>>>(                                              \
        (const T *)k, (int8_t *)k_int8, (float *)k_scale, anchor_ptr, Lk, C,   \
        H_kv, k_sc_per_h, k_stride_b, k_stride_h, k_stride_n);                 \
    cudaError_t k_error = cudaGetLastError();                                   \
    if (k_error != cudaSuccess)                                                 \
      throw std::runtime_error(std::string("quant_k kernel launch failed: ") + \
                               cudaGetErrorString(k_error));                    \
  } while (0)

#define LAUNCH_FUSED(T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4)                   \
  do {                                                                         \
    const int H_max = H_q > H_kv ? H_q : H_kv;                                 \
    dim3 g(q_oblk + k_oblk, H_max, B);                                         \
    quant_qk_fused<T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4>                     \
        <<<g, 128, 0, stream>>>(                                                \
        (const T *)q, (int8_t *)q_int8, (float *)q_scale, (const T *)k,        \
        (int8_t *)k_int8, (float *)k_scale, anchor_ptr, Lq, Lk, C,             \
        q_oblk, H_q, H_kv, q_sc_per_h, k_sc_per_h, q_stride_b, q_stride_h,     \
        q_stride_n, k_stride_b, k_stride_h, k_stride_n);                       \
    cudaError_t qk_error = cudaGetLastError();                                  \
    if (qk_error != cudaSuccess)                                                \
      throw std::runtime_error(                                                 \
          std::string("quant_qk fused kernel launch failed: ") +              \
          cudaGetErrorString(qk_error));                                        \
  } while (0)

#define LAUNCH_C64(T, ROT)                                                      \
  LAUNCH_FUSED(T, 4, 8, 128, 32, 64, 64, 1, ROT, false)

#define LAUNCH_C128_CTA64(T, ROT)                                              \
  LAUNCH_FUSED(T, 4, 8, 128, 32, 64, 64, 1, ROT, true)

#define LAUNCH_C128_CTA128(T, ROT)                                             \
  LAUNCH_FUSED(T, 4, 16, 128, 32, 128, 128, 1, ROT, true)

#define LAUNCH_C256_CTA64(T, ROT)                                              \
  LAUNCH_SPLIT(T, 2, 8, 128, 16, 64, 64, 2, ROT, true)

#define LAUNCH_C256_CTA128(T, ROT)                                             \
  LAUNCH_SPLIT(T, 2, 16, 128, 16, 128, 128, 2, ROT, true)

#define DISPATCH_C64(T, LAUNCHER)                                              \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 64);                                                         \
    }                                                                          \
  } while (0)

#define DISPATCH_C128(T, LAUNCHER)                                             \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 128);                                                        \
    }                                                                          \
  } while (0)

#define DISPATCH_C256(T, LAUNCHER)                                             \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 129);                                                        \
    }                                                                          \
  } while (0)

#define DO(T)                                                                  \
  do {                                                                         \
    if (C == 64) {                                                             \
      DISPATCH_C64(T, LAUNCH_C64);                                             \
    } else if (C == 128) {                                                     \
      if (BLKK == 128) {                                                       \
        DISPATCH_C128(T, LAUNCH_C128_CTA128);                                  \
      } else {                                                                 \
        DISPATCH_C128(T, LAUNCH_C128_CTA64);                                   \
      }                                                                        \
    } else if (BLKK == 128) {                                                  \
      DISPATCH_C256(T, LAUNCH_C256_CTA128);                                    \
    } else {                                                                   \
      DISPATCH_C256(T, LAUNCH_C256_CTA64);                                     \
    }                                                                          \
  } while (0)

  KITCHEN_DISPATCH_FP_DTYPE(input_dtype_code, T, [&] { DO(T); });

#undef LAUNCH_SPLIT
#undef LAUNCH_FUSED
#undef LAUNCH_C64
#undef LAUNCH_C128_CTA64
#undef LAUNCH_C128_CTA128
#undef LAUNCH_C256_CTA64
#undef LAUNCH_C256_CTA128
#undef DISPATCH_C64
#undef DISPATCH_C128
#undef DISPATCH_C256
#undef DO
}

#define PACK_SIZE_QK 16 // as if it is int8
#define PACK_SIZE_V 16  // int8 (transposed V tile)
#define PACK_SIZE_O 8   // fp16

// treat as if int8 tensor core
#define MMA_QK_M 16
#define MMA_QK_N 16
#define MMA_QK_K 32

// unsigned INT8 (probabilities) x signed INT8 (V) tensor core
#define MMA_SV_M 16
#define MMA_SV_N 16
#define MMA_SV_K 32

// Unfused (masked-tile) softmax tail for the int8 PV path.
// RS already holds SCALED scores y = int32_score * sm_scale (base 2).
// m is kept in the SAME u8 offset domain as update_mdo_i32_u8 (max - S_U8_OFFSET),
// so the in-place converted probabilities p = 2^(y + negative_m) fill exactly
// the 0..255 range (argmax ~ 2^S_U8_OFFSET ~ 255.7 -> clamped to 255).
// The denominator d accumulates the exact unconverted probabilities in the
// same domain, so d = rowsum(p) and the final O/d division cancels the units.
template <uint32_t num_tiles_q, uint32_t num_tiles_k, uint32_t num_tiles_v>
__device__ __forceinline__ void update_mdo_u8_scaled(
    float RS[][num_tiles_k][8], float RO[][num_tiles_v][8],
    float m[][2], float d[][2])
{
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++)
    {
      const float m_prev = m[fq][k];
      float m_temp = -50000.0f;
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
        const float m_local = max(max(RS[fq][fk][k * 2], RS[fq][fk][k * 2 + 1]),
                                  max(RS[fq][fk][k * 2 + 4], RS[fq][fk][k * 2 + 5]));
        m_temp = max(m_temp, m_local);
      }
      m_temp -= S_U8_OFFSET;
      m_temp = max(m_temp, __shfl_xor_sync(0xffffffff, m_temp, 0x1));
      m_temp = max(m_temp, __shfl_xor_sync(0xffffffff, m_temp, 0x2));
      m[fq][k] = max(m_prev, m_temp);

      // rescale the previous accumulation relative to the new running max
      const float o_scale = (m_prev < m_temp) ? math::ptx_exp2(m_prev - m_temp) : 1.0f;
      d[fq][k] *= o_scale;
#pragma unroll
      for (uint32_t fv = 0; fv < num_tiles_v; fv++)
      {
        RO[fq][fv][k * 2] *= o_scale;
        RO[fq][fv][k * 2 + 1] *= o_scale;
        RO[fq][fv][k * 2 + 4] *= o_scale;
        RO[fq][fv][k * 2 + 5] *= o_scale;
      }

      const float negative_m = -m[fq][k];
      float tile_d = 0.0f;
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
        RS[fq][fk][k * 2] = math::ptx_exp2(RS[fq][fk][k * 2] + negative_m);
        RS[fq][fk][k * 2 + 1] = math::ptx_exp2(RS[fq][fk][k * 2 + 1] + negative_m);
        RS[fq][fk][k * 2 + 4] = math::ptx_exp2(RS[fq][fk][k * 2 + 4] + negative_m);
        RS[fq][fk][k * 2 + 5] = math::ptx_exp2(RS[fq][fk][k * 2 + 5] + negative_m);
        tile_d += RS[fq][fk][k * 2] + RS[fq][fk][k * 2 + 1] +
                  RS[fq][fk][k * 2 + 4] + RS[fq][fk][k * 2 + 5];
      }
      d[fq][k] += tile_d;
    }
  }
}

template <uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K,
          uint32_t head_dim,
          QuantGranularity Q_GRAN, QuantGranularity K_GRAN,
          typename DTypeOut = half,
          MaskMode mask_mode = MaskMode::kNone>
__global__ void qk_int8_pv_int8_attn_kernel(
    int8_t *__restrict__ Q, int8_t *__restrict__ K, int8_t *__restrict__ V,
    DTypeOut *__restrict__ O,
    float *__restrict__ Q_scale, float *__restrict__ K_scale,
    float *__restrict__ V_scale,
    const uint32_t qo_len, const uint32_t kv_len, const uint32_t num_kv_groups,
    const uint32_t stride_bz_q, const uint32_t stride_seq_q, const uint32_t stride_h_q,
    const uint32_t stride_bz_k, const uint32_t stride_seq_k, const uint32_t stride_h_k,
    const uint32_t stride_bz_v, const uint32_t stride_h_v, const uint32_t stride_d_v,
    const uint32_t stride_bz_o, const uint32_t stride_seq_o, const uint32_t stride_h_o,
    float sm_scale, const int fuse_v_scale) {
  static_assert(Q_GRAN == QuantGranularity::kPerBlock || Q_GRAN == QuantGranularity::kPerWarp || Q_GRAN == QuantGranularity::kPerThread,
                "Q_GRAN must be kPerBlock, kPerWarp or kPerThread");
  static_assert(K_GRAN == QuantGranularity::kPerBlock || K_GRAN == QuantGranularity::kPerWarp || K_GRAN == QuantGranularity::kPerThread,
                "K_GRAN must be kPerBlock, kPerWarp or kPerThread");
  static_assert(head_dim % 64 == 0, "head_dim must be a multiple of 64");
  static_assert(CTA_K % 32 == 0, "CTA_K must be a multiple of 32 (transposed V tile)");
  static_assert(CTA_Q / CTA_K <= 2, "for efficient causal implementation");

  constexpr uint32_t num_warps_q = CTA_Q / WARP_Q;
  constexpr uint32_t num_warps_k = CTA_K / WARP_K;
  constexpr uint32_t num_warps = num_warps_q * num_warps_k;
  constexpr uint32_t num_tiles_q = WARP_Q / MMA_QK_M;
  constexpr uint32_t num_tiles_k = WARP_K / MMA_QK_N;
  constexpr uint32_t num_tiles_qk_inner = head_dim / MMA_QK_K;
  constexpr uint32_t num_tiles_v = head_dim / MMA_SV_N;

  constexpr uint32_t QK_SMEM_STRIDE = head_dim; // int8
  constexpr uint32_t O_SMEM_STRIDE = head_dim; // fp16
  constexpr uint32_t V_SMEM_STRIDE = CTA_K;    // transposed V tile: [d, n]

  extern __shared__ int8_t smem[];

  const uint32_t lane_id = get_lane_id();
  const uint32_t warp_id = get_warp_id();

  // maximize L2 hit rate
  const uint32_t batch_id = blockIdx.z;
  const uint32_t bx = blockIdx.x;
  const uint32_t num_qo_heads = gridDim.y;
  const uint32_t head_id = blockIdx.y;

  // transfer to base 2 instead of base e with better numerical efficiency
  sm_scale *= math::log2e;

  // RS holds the fragment of S (int32 scores)
  int32_t RS[num_tiles_q][num_tiles_k][8];
  float RO[num_tiles_q][num_tiles_v][8];
  float m[num_tiles_q][2]; // max (in the u8 exp domain)
  float d[num_tiles_q][2]; // denominator (sum of u8 probabilities)

  uint32_t q_scale_idx, k_scale_idx;

  if constexpr (Q_GRAN == QuantGranularity::kPerBlock) {
    const uint32_t num_block_q = gridDim.x;
    q_scale_idx = batch_id * num_qo_heads * num_block_q + head_id * num_block_q + bx;
  } else if constexpr (Q_GRAN == QuantGranularity::kPerWarp) {
    const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
    q_scale_idx = batch_id * num_qo_heads * num_warp_block_q + head_id * num_warp_block_q + get_warp_idx_q<num_warps_q, num_warps_k>();
  } else if constexpr (Q_GRAN == QuantGranularity::kPerThread) {
    // head_dim==128 && WARP_Q==16 mirrors the comfy-kitchen quantizer layout:
    // per-thread Q quantization writes 8 scales per 32-row sub-block, and the
    // 128-row CTA maps to CTA_Q/32 = 4 such sub-blocks (bx * 4 * 8 scales).
    // Two WARP_Q=16 warps share one sub-block -> (warp_idx_q / 2) * 8.
    if constexpr (head_dim == 128 && WARP_Q == 16) {
      constexpr uint32_t quant_warps_q = CTA_Q / 32;
      // The quantizer writes scales per 128-row block (4 x 32-row sub-blocks),
      // so the per-head stride is ceil(Lq/128)*32 for every CTA_Q.
      const uint32_t num_warp_block_q = ((qo_len + 127) / 128) * 4;
      q_scale_idx = batch_id * num_qo_heads * (num_warp_block_q * 8) + head_id * (num_warp_block_q * 8) + bx * (quant_warps_q * 8) + (get_warp_idx_q<num_warps_q, num_warps_k>() / 2) * 8 + lane_id / 4;
    } else {
      const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
      q_scale_idx = batch_id * num_qo_heads * (num_warp_block_q * 8) + head_id * (num_warp_block_q * 8) + bx * (num_warps_q * 8) + get_warp_idx_q<num_warps_q, num_warps_k>() * 8 + lane_id / 4;
    }
  }

  if constexpr (K_GRAN == QuantGranularity::kPerBlock) {
    const uint32_t num_block_k = div_ceil(kv_len, CTA_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * num_block_k + (head_id / num_kv_groups) * num_block_k;
  } else if constexpr (K_GRAN == QuantGranularity::kPerWarp) {
    const uint32_t num_warp_block_k = div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * num_warp_block_k + (head_id / num_kv_groups) * num_warp_block_k + get_warp_idx_k<num_warps_q, num_warps_k>();
  } else if constexpr (K_GRAN == QuantGranularity::kPerThread) {
    const uint32_t num_warp_block_k = div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * (num_warp_block_k * 4) + (head_id / num_kv_groups) * (num_warp_block_k * 4) + get_warp_idx_k<num_warps_q, num_warps_k>() * 4 + lane_id % 4;
  }

  constexpr uint32_t k_scale_advance_offset =
      (K_GRAN == QuantGranularity::kPerBlock)  ? 1
      : (K_GRAN == QuantGranularity::kPerWarp) ? (CTA_K / WARP_K)
                                               : (CTA_K / WARP_K) * 4;

  // initialize RO, m, d
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
#pragma unroll
      for (uint32_t k = 0; k < 8; k++)
        RO[fq][fv][k] = 0.0f;
    }
  }
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) {
      m[fq][k] = -50000.0f;
      d[fq][k] = 1.0f;
    }
  }

  constexpr uint32_t K_smem_idx_offset = CTA_Q;
  constexpr uint32_t V_smem_idx_offset = CTA_Q + CTA_K;

  constexpr SwizzleMode swizzle_mode_QK =
      (QK_SMEM_STRIDE == 32)   ? SwizzleMode::k32B
      : (QK_SMEM_STRIDE == 64) ? SwizzleMode::k64B
                               : SwizzleMode::k128B;
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_Q(smem);
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_K(smem + K_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_V =
      (V_SMEM_STRIDE == 32) ? SwizzleMode::k32B
      : (V_SMEM_STRIDE == 64) ? SwizzleMode::k64B
                              : SwizzleMode::k128B;
  smem_t<swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V> smem_V(smem + V_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_O =
      (O_SMEM_STRIDE == 32) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_O, O_SMEM_STRIDE / PACK_SIZE_O> smem_O(smem);

  constexpr uint32_t global_to_shared_line_lanes_QK = (QK_SMEM_STRIDE == 32) ? 2
                                                      : (QK_SMEM_STRIDE == 64)
                                                          ? 4
                                                          : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_QK =
      (QK_SMEM_STRIDE == 32)   ? 16
      : (QK_SMEM_STRIDE == 64) ? 8
                               : 4;
  constexpr uint32_t global_to_shared_line_lanes_V =
      (V_SMEM_STRIDE == 32) ? 2
      : (V_SMEM_STRIDE == 64) ? 4
                              : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_V =
      (V_SMEM_STRIDE == 32) ? 16
      : (V_SMEM_STRIDE == 64) ? 8
                              : 4;
  constexpr uint32_t global_to_shared_line_lanes_O =
      (O_SMEM_STRIDE == 32) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_O =
      (O_SMEM_STRIDE == 32) ? 8 : 4;

  constexpr uint32_t QK_smem_iters_row =
      QK_SMEM_STRIDE / (global_to_shared_line_lanes_QK * PACK_SIZE_QK);
  constexpr uint32_t Q_smem_iters_col =
      CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t K_smem_iters_col =
      CTA_K / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t V_smem_iters_row =
      V_SMEM_STRIDE / (global_to_shared_line_lanes_V * PACK_SIZE_V);
  constexpr uint32_t V_smem_iters_col =
      head_dim / (num_warps * global_to_shared_copy_lines_per_warp_V);
  constexpr uint32_t O_smem_iters_row =
      O_SMEM_STRIDE / (global_to_shared_line_lanes_O * PACK_SIZE_O);
  constexpr uint32_t O_smem_iters_col =
      CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_O);

  int8_t *Q_lane_base_ptr =
      Q + batch_id * stride_bz_q + head_id * stride_h_q +
      (bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_q +
      (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  int8_t *K_lane_base_ptr =
      K + batch_id * stride_bz_k + (head_id / num_kv_groups) * stride_h_k +
      (CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_k +
      (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  // transposed V: global [b, h, d, n]; lane walk: d-column to the right (packed 16), rows advance by CTA_K
  int8_t *V_lane_base_ptr =
      V + batch_id * stride_bz_v + (head_id / num_kv_groups) * stride_h_v +
      head_dim / num_warps * warp_id * stride_d_v +
      (lane_id / global_to_shared_line_lanes_V) * stride_d_v +
      (lane_id % global_to_shared_line_lanes_V) * PACK_SIZE_V;

  uint32_t Q_smem_offset_load = smem_Q.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_QK * Q_smem_iters_col + lane_id / global_to_shared_line_lanes_QK,
      lane_id % global_to_shared_line_lanes_QK);
  uint32_t K_smem_offset_load = smem_K.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_QK * K_smem_iters_col + lane_id / global_to_shared_line_lanes_QK,
      lane_id % global_to_shared_line_lanes_QK);
  uint32_t V_smem_offset_load = smem_V.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_V * V_smem_iters_col + lane_id / global_to_shared_line_lanes_V,
      lane_id % global_to_shared_line_lanes_V);

  uint32_t Q_smem_offset_mma = smem_Q.get_permuted_offset(
      get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id % 16,
      lane_id / 16);
  uint32_t K_smem_offset_mma = smem_K.get_permuted_offset(
      get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + lane_id % 8 + (lane_id / 16) * 8,
      (lane_id / 8) % 2);

  // for causal / out-of-bound masking
  uint32_t Q_idx_lane_base = bx * CTA_Q + get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / 4;
  uint32_t K_idx_lane_base = get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + 2 * (lane_id % 4);

  // for loading
  uint32_t Q_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;
  uint32_t K_load_idx_lane_base = CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;

  const uint32_t num_iterations = div_ceil(mask_mode == MaskMode::kCausal ? min(kv_len, (bx + 1) * CTA_Q) : kv_len, CTA_K);

  // load Q with predicate
  load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK,
                       QK_smem_iters_row, Q_smem_iters_col, swizzle_mode_QK,
                       QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_Q>(
      &Q_lane_base_ptr, Q_smem_offset_load, stride_seq_q, smem_Q,
      Q_load_idx_lane_base, qo_len);
  cp_async::commit_group();
  cp_async::wait_group<0>();
  __syncthreads();

  // for num_tiles_qk_inner == 1, we load all Qs into registers
  uint32_t RQ[num_tiles_q][4];
  if constexpr (num_tiles_qk_inner == 1) {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
      smem_Q.ldmatrix_m8n8x4(Q_smem_offset_mma, RQ[fq]);
      Q_smem_offset_mma = smem_Q.advance_offset_by_row<16>(Q_smem_offset_mma);
    }

  }

  // load K (tile 0) with predicate
  load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK,
                       QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                       QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
      &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K,
      K_load_idx_lane_base, kv_len);
  cp_async::commit_group();

  float q_scale = Q_scale[q_scale_idx];

  float original_sm_scale = sm_scale;
  float dequant_scale = q_scale * K_scale[k_scale_idx + 0 * k_scale_advance_offset];
  sm_scale = original_sm_scale * dequant_scale;

  // load V (tile 0)
  load_int8_V_global_to_share<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V,
                              V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                              V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
      &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
  cp_async::commit_group();

  K_load_idx_lane_base += CTA_K;

  // unmasked middle tiles
#pragma unroll
  for (uint32_t iter = 1; iter < num_iterations - 1; iter++) {
    // K(iter-1)/V(iter-1) were stored by the previous iteration
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(smem_K, RS, RQ, K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    // sm75 register double-buffer: issue tile `iter`'s global loads into
    // registers now; the latency hides under the softmax update and the SV
    // mma below instead of stalling the loop on a synchronous cp.async stand-in.
    uint4 kregs[QK_smem_iters_row * K_smem_iters_col];
    uint4 vregs[V_smem_iters_row * V_smem_iters_col];
    prefetch_global_to_regs<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK,
                            QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                            QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
        &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K, kregs);
    prefetch_V_to_regs<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V,
                       V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                       V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
        &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V, vregs);

    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    update_mdo_i32_u8<num_tiles_q, num_tiles_k, num_tiles_v>(RS, RO, m, d, sm_scale, S_U8_OFFSET, RS_u8);
    K_idx_lane_base += CTA_K;

    dequant_scale = q_scale * K_scale[k_scale_idx + iter * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(smem_V, RS, RS_u8, RO);

    __syncthreads();
    // every thread has finished reading smem_K / smem_V; recycle them
    store_regs_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK,
                        QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                        QK_SMEM_STRIDE / PACK_SIZE_QK>(kregs, K_smem_offset_load, smem_K);
    store_regs_to_share<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V,
                        V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                        V_SMEM_STRIDE / PACK_SIZE_V>(vregs, V_smem_offset_load, smem_V);

    K_load_idx_lane_base += CTA_K;
  }

  // second last tile, apply causal mask
  if (num_iterations > 1) {
    // ensure K is ready
    cp_async::wait_group<1>();
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(smem_K, RS, RQ, K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    float RS_soft[num_tiles_q][num_tiles_k][8];
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const float score = __int2float_rz(RS[fq][fk][k]);
          RS_soft[fq][fk][k] = score * sm_scale;
        }
      }
    }

    if constexpr (mask_mode == MaskMode::kCausal) {
      apply_causal_mask<num_tiles_q, num_tiles_k>(Q_idx_lane_base, K_idx_lane_base, RS_soft);
    }

    update_mdo_u8_scaled<num_tiles_q, num_tiles_k, num_tiles_v>(RS_soft, RO, m, d);
    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    RS_to_u8<num_tiles_q, num_tiles_k>(RS_soft, RS_u8);
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t k = 0; k < 2; k++)
        // pv_scale == 1.0f: update_mdo_u8_scaled already re-based probabilities
        // on the current running max, so the new tile needs no extra scaling.
        // (This register slot carries the scale bits into compute_int8_sv's
        // fma; writing 0 would silently drop the entire tile.)
        RS[fq][0][k] = 0x3f800000;
    }
    K_idx_lane_base += CTA_K;

    __syncthreads();

    // load K with predicate
    load_global_to_share<global_to_shared_line_lanes_QK, global_to_shared_copy_lines_per_warp_QK,
                         QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                         QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
        &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K,
        K_load_idx_lane_base, kv_len);
    cp_async::commit_group();

    // ensure V is ready
    cp_async::wait_group<1>();
    __syncthreads();

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(smem_V, RS, RS_u8, RO);

    __syncthreads();
    // load next V
    load_int8_V_global_to_share<global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V,
                                V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                                V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
        &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
    K_load_idx_lane_base += CTA_K;
  }

  // last tile, apply causal mask and out-of-bound mask
  {
    // ensure K is ready
    cp_async::wait_group<1>();
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(smem_K, RS, RQ, K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DataType::kInt8>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    float RS_soft[num_tiles_q][num_tiles_k][8];
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const float score = __int2float_rz(RS[fq][fk][k]);
          RS_soft[fq][fk][k] = score * sm_scale;
        }
      }
    }

    if constexpr (mask_mode == MaskMode::kCausal) {
      apply_causal_mask<num_tiles_q, num_tiles_k>(Q_idx_lane_base, K_idx_lane_base, RS_soft);
    }
    apply_out_of_bound_mask<num_tiles_q, num_tiles_k>(K_idx_lane_base, RS_soft, kv_len);

    update_mdo_u8_scaled<num_tiles_q, num_tiles_k, num_tiles_v>(RS_soft, RO, m, d);

    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    RS_to_u8<num_tiles_q, num_tiles_k>(RS_soft, RS_u8);
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t k = 0; k < 2; k++)
        // pv_scale == 1.0f: update_mdo_u8_scaled already re-based probabilities
        // on the current running max, so the new tile needs no extra scaling.
        // (This register slot carries the scale bits into compute_int8_sv's
        // fma; writing 0 would silently drop the entire tile.)
        RS[fq][0][k] = 0x3f800000;
    }
    K_idx_lane_base += CTA_K;

    // ensure V is ready
    cp_async::wait_group<0>();
    __syncthreads();

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(smem_V, RS, RS_u8, RO);

    __syncthreads();
  }

  // aggregate d (partial sums per thread) and divide O by d
  normalize_d<num_tiles_q, num_tiles_v, ComputeUnit::kCudaCore>(RO, m, d);

  // fuse per-channel V dequant scales (V was quantized per (b, h, d)).
  // m16n8k32 C fragment layout: this lane owns d-channels
  // {fv*16 + 2*(lane%4) + (k&1)} (k<4) and the same +8 (k>=4 = n+8 half).
  // Verified by the one-hot probe test (probe_fuse_vscale.py).
  if (fuse_v_scale != 0) {
    const int c0 = 2 * (lane_id % 4);
    float *VScaleTile =
        V_scale + batch_id * (num_qo_heads / num_kv_groups) * head_dim +
        (head_id / num_kv_groups) * head_dim + c0;
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      float2 lo = *(const float2 *)(VScaleTile + fv * 16);
      float2 hi = *(const float2 *)(VScaleTile + fv * 16 + 8);
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const float scale_value =
              (k < 4) ? ((k & 1) ? lo.y : lo.x) : ((k & 1) ? hi.y : hi.x);
          RO[fq][fv][k] *= scale_value;
        }
      }
    }
  }

  // save the result to shared memory (convert to output dtype)
  uint32_t smem_O_row_base = get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      uint32_t offset_O = smem_O.get_permuted_offset(
          smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O));

      // convert RO to half
      uint32_t RO_f16[4];
#pragma unroll
      for (uint32_t k = 0; k < 4; k++) {
        if constexpr (std::is_same<DTypeOut, half>::value) {
          ((half2 *)RO_f16)[k] = __float22half2_rn(((float2 *)RO[fq][fv])[k]);
        } else {
          ((nv_bfloat162 *)RO_f16)[k] = __float22bfloat162_rn(((float2 *)RO[fq][fv])[k]);
        }
      }

      ((uint32_t *)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[0];
      ((uint32_t *)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[1];

      offset_O = smem_O.get_permuted_offset(
          smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O) + 1);
      ((uint32_t *)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[2];
      ((uint32_t *)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[3];
    }
  }

  __syncwarp();

  // shared memory to global memory
  DTypeOut *O_lane_ptr =
      O + batch_id * stride_bz_o + head_id * stride_h_o +
      (bx * CTA_Q + WARP_Q * get_warp_idx_q<num_warps_q, num_warps_k>() + lane_id / global_to_shared_line_lanes_O) * stride_seq_o +
      lane_id % global_to_shared_line_lanes_O * PACK_SIZE_O;
  uint32_t offset_O = smem_O.get_permuted_offset(
      get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / global_to_shared_line_lanes_O,
      lane_id % global_to_shared_line_lanes_O);
  uint32_t O_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_O;

#pragma unroll
  for (uint32_t i = 0; i < O_smem_iters_col; i++) {
#pragma unroll
    for (uint32_t j = 0; j < O_smem_iters_row; j++) {
      if (O_load_idx_lane_base < qo_len) {
        smem_O.store_128b(offset_O, O_lane_ptr);
      }
      O_lane_ptr += (global_to_shared_line_lanes_O * PACK_SIZE_O);
      offset_O = smem_O.advance_offset_by_column<global_to_shared_line_lanes_O>(offset_O);
    }

    offset_O = smem_O.advance_offset_by_row<global_to_shared_copy_lines_per_warp_O>(
        offset_O - (O_smem_iters_row * global_to_shared_line_lanes_O));
    O_lane_ptr += ((global_to_shared_copy_lines_per_warp_O * stride_seq_o) -
                   (O_smem_iters_row * global_to_shared_line_lanes_O * PACK_SIZE_O));
    O_load_idx_lane_base += global_to_shared_copy_lines_per_warp_O;
  }
}

// =============================================================================
// V int8 quantization (per-channel, transposed output with m8n8k16 permutation)
// V [B, H, N, D] (fp16/bf16) -> out [B, H, D, padded_N] (int8), scale [B, H, D]
// =============================================================================
namespace {
constexpr int kVDTile = 16;

__device__ __forceinline__ float warp_reduce_fmax(float val)
{
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
  return val;
}

__device__ __forceinline__ float warp_reduce_fsum(float val)
{
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_xor_sync(0xffffffff, val, offset);
  return val;
}

// INT8 MMA 16-element inverse permutation (from the NVIDIA reference)
// Forward: fwd(j) maps {b3,b2,b1,b0} -> {b1,b3,b2,b0}.
// Inverse: inv(s) maps {b3,b2,b1,b0} -> {b2,b0,b3,b1}.
__device__ __forceinline__ int inv_perm16(int w)
{
  return (w & 1) | (((w >> 3) & 1) << 1) | (((w >> 1) & 1) << 2) | (((w >> 2) & 1) << 3);
}

template <typename T>
__device__ __forceinline__ void load_v_tile(const T *base, float out[kVDTile])
{
  static_assert(std::is_same<T, half>::value, "M2 quant path only supports fp16 V for now");
  // load kVDTile (=16) consecutive d-values for one n; base is 32B-aligned
  // (contiguous V with head_dim % 16 == 0)
  static_assert(kVDTile == 16, "load_v_tile expects kVDTile == 16");
  uint4 r0 = *reinterpret_cast<const uint4 *>(base);
  uint4 r1 = *reinterpret_cast<const uint4 *>(base + 8);
  const half *t0 = reinterpret_cast<const half *>(&r0);
  const half *t1 = reinterpret_cast<const half *>(&r1);
#pragma unroll
  for (int i = 0; i < 8; i++)
    out[i] = __half2float(t0[i]);
#pragma unroll
  for (int i = 0; i < 8; i++)
    out[8 + i] = __half2float(t1[i]);
}

// M2: single-layer per-channel int8 quantizer (absmax/127 scale, full s8 range).
// (The M3 hi/lo double layer was reverted: probes show V contributes ~1e-5 to
//  the output error, so its 2x mma + 2x V bandwidth cost was pure overhead;
//  the video scanline root cause is the u8 PROBABILITY quantization, fixed
//  with deterministic dithering in the u8 pack step instead.)
template <typename T, int THREADS>
__global__ void quant_v_int8_kernel(const T *__restrict__ v, int8_t *__restrict__ out,
                                    float *__restrict__ scale_out, int N, int padded_N, int H, int D,
                                    int64_t sb, int64_t sh, int64_t sn)
{
  const int d_tiles = D / kVDTile;
  const int d_tile = blockIdx.x % d_tiles;
  const int bh = blockIdx.x / d_tiles;
  const int h = bh % H;
  const int b = bh / H;
  const int d0 = d_tile * kVDTile;

  const T *base = v + b * sb + h * sh + d0;
  constexpr int WARPS = THREADS / 32;

  // ---- pass 1: per-channel absmax via sm75 packed half2 (abs + vmax2.u32) ----
  static_assert(kVDTile == 16, "half2 absmax assumes kVDTile == 16");
  uint32_t mx2[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  auto absmax_u4x2 = [&](const uint4 &r0, const uint4 &r1) {
    uint32_t a[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] &= 0x7fff7fffu;
      asm("vmax2.u32.u32.u32 %0, %0, %1, %2;" : "+r"(mx2[i]) : "r"(a[i]), "r"(0u));
    }
  };

  int n = threadIdx.x;
  const int N_body = N - 3 * THREADS;
  for (; n < N_body; n += 4 * THREADS) {
    const T *p0 = base + (int64_t)n * sn;
    const T *p1 = base + (int64_t)(n + THREADS) * sn;
    const T *p2 = base + (int64_t)(n + 2 * THREADS) * sn;
    const T *p3 = base + (int64_t)(n + 3 * THREADS) * sn;
    absmax_u4x2(*reinterpret_cast<const uint4 *>(p0),
                *reinterpret_cast<const uint4 *>(p0 + 8));
    absmax_u4x2(*reinterpret_cast<const uint4 *>(p1),
                *reinterpret_cast<const uint4 *>(p1 + 8));
    absmax_u4x2(*reinterpret_cast<const uint4 *>(p2),
                *reinterpret_cast<const uint4 *>(p2 + 8));
    absmax_u4x2(*reinterpret_cast<const uint4 *>(p3),
                *reinterpret_cast<const uint4 *>(p3 + 8));
  }
  for (; n < N; n += THREADS) {
    const T *p = base + (int64_t)n * sn;
    absmax_u4x2(*reinterpret_cast<const uint4 *>(p),
                *reinterpret_cast<const uint4 *>(p + 8));
  }

  float mx[kVDTile];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    half2 h2 = *reinterpret_cast<const half2 *>(&mx2[i]);
    mx[i * 2] = __half2float(h2.x);
    mx[i * 2 + 1] = __half2float(h2.y);
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

#pragma unroll
  for (int di = 0; di < kVDTile; ++di)
    mx[di] = warp_reduce_fmax(mx[di]);

  __shared__ float warp_mx[kVDTile][WARPS];
  __shared__ float inv_sc_sh[kVDTile];

  if (lane == 0) {
#pragma unroll
    for (int di = 0; di < kVDTile; ++di)
      warp_mx[di][warp] = mx[di];
  }
  __syncthreads();

  if (threadIdx.x < kVDTile) {
    float val = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w)
      val = fmaxf(val, warp_mx[threadIdx.x][w]);

    float sc = fmaxf(val * (1.f / 127.f), 1e-12f);
    scale_out[(b * H + h) * D + d0 + threadIdx.x] = sc;
    inv_sc_sh[threadIdx.x] = 1.f / sc;
  }
  __syncthreads();

  float inv_sc[kVDTile];
#pragma unroll
  for (int di = 0; di < kVDTile; ++di)
    inv_sc[di] = inv_sc_sh[di];

  // ---- pass 2: quantize + permute in shared memory, then 16B coalesced stores ----
  const int64_t out_row = static_cast<int64_t>((b * H + h) * D + d0);
  __shared__ __align__(16) int8_t smem_v_out[kVDTile][THREADS];

  // Reverse block order keeps the tail of V hot in L2 from pass 1.
  // padded_N is a multiple of CTA_K (64/128), hence always a multiple of 16.
  const int n_blocks = (padded_N + THREADS - 1) / THREADS;
  for (int blk = n_blocks - 1; blk >= 0; --blk) {
    const int base_n = blk * THREADS;
    const int src = base_n + threadIdx.x;
    const int dst_local = (threadIdx.x & ~15) | inv_perm16(threadIdx.x & 15);

    if (src < N) {
      float tmp[kVDTile];
      load_v_tile<T>(base + (int64_t)src * sn, tmp);
#pragma unroll
      for (int di = 0; di < kVDTile; ++di) {
        int q;
        asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(tmp[di] * inv_sc[di]));
        q = min(max(q, -128), 127);
        smem_v_out[di][dst_local] = (int8_t)q;
      }
    } else if (src < padded_N) {
#pragma unroll
      for (int di = 0; di < kVDTile; ++di) {
        smem_v_out[di][dst_local] = 0;
      }
    }
    __syncthreads();

    // Every block (and any 16-aligned tail) writes coalesced 16B uint4 chunks.
    const int valid_n = min(THREADS, padded_N - base_n);
    const int n_vec = valid_n >> 4;
    const int total_vecs = kVDTile * n_vec;
    if (threadIdx.x < total_vecs) {
      const int di = threadIdx.x / n_vec;
      const int vec_idx = threadIdx.x % n_vec;
      const uint4 val = *reinterpret_cast<const uint4 *>(&smem_v_out[di][vec_idx << 4]);
      *reinterpret_cast<uint4 *>(out + (out_row + di) * padded_N + base_n + (vec_idx << 4)) = val;
    }
    __syncthreads();
  }
}

} // namespace

// ----------------------------------------------------------------------------
// host entry points
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> qk_int8_pv_int8_attn(torch::Tensor query,
                                                torch::Tensor key,
                                                torch::Tensor v_int8,
                                                torch::Tensor v_scale,
                                                torch::Tensor output,
                                                torch::Tensor query_scale,
                                                torch::Tensor key_scale,
                                                int tensor_layout,
                                                int is_causal,
                                                int qk_quant_gran,
                                                float sm_scale,
                                                 int fuse_v_scale)
{
  CHECK_CUDA(query);
  CHECK_CUDA(key);
  CHECK_CUDA(v_int8);
  CHECK_CUDA(v_scale);
  CHECK_CUDA(output);
  CHECK_CUDA(query_scale);
  CHECK_CUDA(key_scale);

  CHECK_CONTIGUOUS(query);
  CHECK_CONTIGUOUS(key);
  CHECK_CONTIGUOUS(v_int8);
  CHECK_CONTIGUOUS(v_scale);
  CHECK_LASTDIM_CONTIGUOUS(output);
  CHECK_CONTIGUOUS(query_scale);
  CHECK_CONTIGUOUS(key_scale);

  CHECK_DTYPE(query, torch::kInt8);
  CHECK_DTYPE(key, torch::kInt8);
  CHECK_DTYPE(v_int8, torch::kInt8);
  CHECK_DTYPE(v_scale, torch::kFloat32);
  CHECK_DTYPE(query_scale, torch::kFloat32);
  CHECK_DTYPE(key_scale, torch::kFloat32);

  CHECK_DIMS(query, 4);
  CHECK_DIMS(key, 4);
  CHECK_DIMS(v_int8, 4);
  CHECK_DIMS(v_scale, 3);
  CHECK_DIMS(output, 4);
  CHECK_DIMS(query_scale, 3);
  CHECK_DIMS(key_scale, 3);

  const int head_dim = query.size(3);
  const int batch_size = query.size(0);

  int stride_bz_q = query.stride(0);
  int stride_bz_k = key.stride(0);
  // v_int8: [B, H, D, padded_N] contiguous
  int64_t stride_bz_v = v_int8.stride(0);
  int64_t stride_h_v = v_int8.stride(1);
  int64_t stride_d_v = v_int8.stride(2);
  const int padded_N = (int)v_int8.size(3);

  int stride_bz_o = output.stride(0);

  int qo_len, kv_len, num_qo_heads, num_kv_heads;
  int stride_seq_q, stride_seq_k, stride_seq_o;
  int stride_h_q, stride_h_k, stride_h_o;

  if (tensor_layout == 0)
  {
    qo_len = query.size(1);
    kv_len = key.size(1);
    num_qo_heads = query.size(2);
    num_kv_heads = key.size(2);
    CHECK_SHAPE(key, batch_size, kv_len, num_kv_heads, head_dim);
    CHECK_SHAPE(v_int8, batch_size, num_kv_heads, head_dim, padded_N);

    stride_seq_q = query.stride(1);
    stride_seq_k = key.stride(1);
    stride_seq_o = output.stride(1);

    stride_h_q = query.stride(2);
    stride_h_k = key.stride(2);
    stride_h_o = output.stride(2);
  }
  else if (tensor_layout == 1)
  {
    qo_len = query.size(2);
    kv_len = key.size(2);
    num_qo_heads = query.size(1);
    num_kv_heads = key.size(1);
    CHECK_SHAPE(key, batch_size, num_kv_heads, kv_len, head_dim);
    CHECK_SHAPE(v_int8, batch_size, num_kv_heads, head_dim, padded_N);

    stride_seq_q = query.stride(2);
    stride_seq_k = key.stride(2);
    stride_seq_o = output.stride(2);

    stride_h_q = query.stride(1);
    stride_h_k = key.stride(1);
    stride_h_o = output.stride(1);
  }
  else
  {
    throw std::invalid_argument("tensor_layout must be 0 or 1");
  }

  if (num_qo_heads % num_kv_heads != 0) {
    std::ostringstream err_msg;
    err_msg << "num_qo_heads (" << num_qo_heads << ") must be divisible by num_kv_heads (" << num_kv_heads << ")";
    throw std::invalid_argument(err_msg.str());
  }

  const int num_kv_groups = num_qo_heads / num_kv_heads;
  CHECK_SHAPE(v_scale, batch_size, num_kv_heads, head_dim);

  auto output_dtype = output.scalar_type();

  DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, {
    DISPATCH_CAUSAL(is_causal, IS_CAUSAL, {
      DISPATCH_QK_QUANT_GRAN(qk_quant_gran, QK_QUANT_GRAN, {
        DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(output_dtype, DTypeOut, {

          // SM75 tile: the u8-pack path needs num_tiles_k = WARP_K/16 >= 2
          // (CTA probe: 128/64 mirrors the comfy-kitchen tile)
          constexpr int CTA_Q = 128;
          constexpr int CTA_K = 64;
          constexpr int WARP_Q = 16;
          constexpr int WARP_K = 64;
          constexpr MaskMode mask_mode = IS_CAUSAL ? MaskMode::kCausal : MaskMode::kNone;

          if constexpr (QK_QUANT_GRAN == static_cast<int>(QuantGranularity::kPerWarp)) {
            CHECK_SHAPE(query_scale, batch_size, num_qo_heads, static_cast<long>(div_ceil(qo_len, CTA_Q) * (CTA_Q / WARP_Q)));
            CHECK_SHAPE(key_scale, batch_size, num_kv_heads, static_cast<long>(div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K)));
          } else if constexpr (QK_QUANT_GRAN == static_cast<int>(QuantGranularity::kPerThread)) {
            // comfy-kitchen per-thread layout: 8 scales per 32-row sub-block
            // (head_dim==128) or per-warp (general); K: 4 scales per CTA_K.
            CHECK_SHAPE(query_scale, batch_size, num_qo_heads, static_cast<long>(div_ceil(qo_len, CTA_Q) * ((HEAD_DIM == 128) ? (CTA_Q / 32) : (CTA_Q / WARP_Q)) * 8));
            CHECK_SHAPE(key_scale, batch_size, num_kv_heads, static_cast<long>(div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K) * 4));
          }

          size_t smem_max = std::max((size_t)(CTA_Q * HEAD_DIM + CTA_K * HEAD_DIM) * sizeof(int8_t)
                                        + (size_t)CTA_K * HEAD_DIM * sizeof(int8_t),
                                     (size_t)CTA_Q * HEAD_DIM * sizeof(half));
          // NOTE: fuse_v_scale!=0 applies the per-channel V dequant SCALE in
          // the epilogue; fuse_v_scale==0 keeps the legacy contract where the
          // caller multiplies v_scale in Python.
          auto kernel_func = qk_int8_pv_int8_attn_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM,
                                                         static_cast<QuantGranularity>(QK_QUANT_GRAN),
                                                         static_cast<QuantGranularity>(QK_QUANT_GRAN),
                                                         DTypeOut, mask_mode>;
          cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
          dim3 grid(div_ceil(qo_len, CTA_Q), num_qo_heads, batch_size);
          dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));

          kernel_func<<<grid, block, smem_max>>>(
              query.data_ptr<int8_t>(), key.data_ptr<int8_t>(), v_int8.data_ptr<int8_t>(),
              reinterpret_cast<DTypeOut *>(output.data_ptr()),
              reinterpret_cast<float *>(query_scale.data_ptr()), reinterpret_cast<float *>(key_scale.data_ptr()),
              reinterpret_cast<float *>(v_scale.data_ptr()),
              qo_len, kv_len, num_kv_groups,
              stride_bz_q, stride_seq_q, stride_h_q, stride_bz_k, stride_seq_k, stride_h_k,
              (uint32_t)stride_bz_v, (uint32_t)stride_h_v, (uint32_t)stride_d_v,
              stride_bz_o, stride_seq_o, stride_h_o, sm_scale, fuse_v_scale);
        });
      });
    });
  });

  return {};
}

std::vector<torch::Tensor> quant_v_int8(torch::Tensor v, int tensor_layout)
{
  CHECK_CUDA(v);
  CHECK_DTYPE(v, torch::kHalf);
  CHECK_DIMS(v, 4);
  CHECK_CONTIGUOUS(v);

  const int B = v.size(0);
  const int D = v.size(3);
  const int H = (tensor_layout == 0) ? v.size(2) : v.size(1);
  const int N = (tensor_layout == 0) ? v.size(1) : v.size(2);
  const int64_t sb = v.stride(0), sh = v.stride(tensor_layout == 0 ? 2 : 1), sn = v.stride(tensor_layout == 0 ? 1 : 2);

  if (D % kVDTile != 0)
    throw std::invalid_argument("quant_v_int8: head_dim must be a multiple of 16");

  // The int8 PV kernel reads CTA_K=32-column V tiles; the quantizer
  // zero-fills [N, padded_N), and n >= kv_len gets zero probability in the
  // kernel, so any tail is a no-op. Pad to a multiple of 64 so no tile ever
  // reads outside the allocation.
  const int p16 = ((N + 15) / 16) * 16;
  const int padded_N = std::max(64, ((p16 + 63) / 64) * 64);

  auto v_int8 = torch::empty({B, H, D, padded_N}, v.options().dtype(torch::kInt8));
  auto v_scale = torch::empty({B, H, D}, v.options().dtype(torch::kFloat32));

  const int blocks = B * H * (D / kVDTile);
  const int threads = (N <= 256) ? 128 : 512;
  if (threads == 128) {
    quant_v_int8_kernel<half, 128><<<blocks, 128>>>(
        reinterpret_cast<const half *>(v.data_ptr()), v_int8.data_ptr<int8_t>(),
        v_scale.data_ptr<float>(), N, padded_N, H, D, sb, sh, sn);
  } else {
    quant_v_int8_kernel<half, 512><<<blocks, 512>>>(
        reinterpret_cast<const half *>(v.data_ptr()), v_int8.data_ptr<int8_t>(),
        v_scale.data_ptr<float>(), N, padded_N, H, D, sb, sh, sn);
  }

  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("quant_v_int8 kernel launch failed: ") + cudaGetErrorString(error));

  return {v_int8, v_scale};
}

// =============================================================================
// Reference int8 PV kernel (comfy-kitchen behavior): same u8P x s8V tensor
// core path as qk_int8_pv_int8_attn_kernel, but consuming the per-thread QK
// scale layout (head_dim==128 && WARP_Q==16 special case) and the standard
// update_mdo / accumulate_d float softmax path for the tail tiles, which keeps
// the numeric result bit-identical to the ComfyUI kitchen reference (verified
// by probe_final_bitmatch.py). Inlined here so the TU stays self-contained.
// =============================================================================
template <uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K,
          uint32_t head_dim, DataType DTypeQK, QuantGranularity Q_GRAN,
          QuantGranularity K_GRAN, typename DTypeSVAccum = float,
          bool use_inst_buffer = false, typename DTypeOut = half,
          ComputeUnit DenominatorAccumUnit,
          MaskMode mask_mode = MaskMode::kNone, bool return_lse = false,
          bool fuse_v_scale = false, bool fuse_v_mean = false,
          bool use_pv_fp16_accu = false,
          bool fuse_fp32_probabilities = true>
__global__ void qk_int8_pv_int8_attn_kernel_perthread(
    int8_t *__restrict__ Q, int8_t *__restrict__ K, int8_t *__restrict__ V,
    DTypeOut *__restrict__ O, float *__restrict__ Lse,
    float *__restrict__ Q_scale, float *__restrict__ K_scale,
    float *__restrict__ V_scale, float *__restrict__ V_mean,
    const void *__restrict__ AttnMask, const int64_t mask_stride_b,
    const int64_t mask_stride_h, const int64_t mask_stride_q,
    const int64_t mask_stride_k, const int mask_dtype_code,
    const uint32_t qo_len, const uint32_t kv_len, const uint32_t num_kv_groups,
    const uint32_t stride_bz_q, const uint32_t stride_seq_q,
    const uint32_t stride_h_q, const uint32_t stride_bz_k,
    const uint32_t stride_seq_k, const uint32_t stride_h_k,
    const uint32_t stride_bz_v, const uint32_t stride_h_v,
    const uint32_t stride_d_v, const uint32_t stride_bz_o,
    const uint32_t stride_seq_o, const uint32_t stride_h_o, float sm_scale) {
  static_assert(DTypeQK == DataType::kInt8 || DTypeQK == DataType::kInt4,
                "DTypeQK must be int8 or int4");
  static_assert(Q_GRAN == QuantGranularity::kPerBlock ||
                    Q_GRAN == QuantGranularity::kPerWarp ||
                    Q_GRAN == QuantGranularity::kPerThread,
                "Q_GRAN must be kPerBlock, kPerWarp or kPerThread");
  static_assert(K_GRAN == QuantGranularity::kPerBlock ||
                    K_GRAN == QuantGranularity::kPerWarp ||
                    K_GRAN == QuantGranularity::kPerThread,
                "K_GRAN must be kPerBlock, kPerWarp or kPerThread");
  static_assert(head_dim % 64 == 0, "head_dim must be a multiple of 64");
  static_assert(CTA_K % 64 == 0);
  static_assert(CTA_Q / CTA_K <= 2); // for efficient causal implementation
  static_assert(head_dim <= 256 && CTA_K <= 128,
                "math::i2f_exact requires |Q.K| and |P.V| <= 2^22");

  constexpr uint32_t num_warps_q = CTA_Q / WARP_Q;
  constexpr uint32_t num_warps_k = CTA_K / WARP_K;
  constexpr uint32_t num_warps = num_warps_q * num_warps_k;
  constexpr uint32_t num_tiles_q = WARP_Q / MMA_QK_M;
  constexpr uint32_t num_tiles_k = WARP_K / MMA_QK_N;
  constexpr uint32_t num_tiles_qk_inner = (DTypeQK == DataType::kInt8)
                                              ? (head_dim / MMA_QK_K)
                                              : (head_dim / 2 / MMA_QK_K);
  constexpr uint32_t num_tiles_v = head_dim / MMA_SV_N;
  constexpr bool custom_mask = mask_mode == MaskMode::kCustom ||
                               mask_mode == MaskMode::kCustomKey;
  constexpr bool pre_scale_scores = custom_mask;
#if __CUDA_ARCH__ >= 1000
  constexpr bool use_fused_fp32_probabilities = fuse_fp32_probabilities;
#else
  constexpr bool use_fused_fp32_probabilities = true;
#endif
  constexpr uint32_t QK_SMEM_STRIDE =
      (DTypeQK == DataType::kInt8) ? (head_dim) : (head_dim / 2);
  constexpr uint32_t O_SMEM_STRIDE = head_dim;
  constexpr uint32_t V_SMEM_STRIDE = CTA_K;

  extern __shared__ int8_t smem[];

  const uint32_t lane_id = get_lane_id();
  const uint32_t warp_id = get_warp_id();

  // maximize L2 hit rate
  const uint32_t batch_id = blockIdx.z;
  const uint32_t bx = blockIdx.x;
  const uint32_t num_qo_heads = gridDim.y;
  const uint32_t head_id = blockIdx.y;

  // transfer to base 2 instead of base e with better numerical efficiency
  sm_scale *= math::log2e;

  // RS holds the fragment of S
  int32_t RS[num_tiles_q][num_tiles_k][8];
  DTypeSVAccum RO[num_tiles_q][num_tiles_v][8];
  float m[num_tiles_q][2]; // max
  float d[num_tiles_q][2]; // denominator
  bool valid[num_tiles_q][2];

  uint32_t q_scale_idx, k_scale_idx;

  if constexpr (Q_GRAN == QuantGranularity::kPerBlock) {
    const uint32_t num_block_q = gridDim.x;
    q_scale_idx =
        batch_id * num_qo_heads * num_block_q + head_id * num_block_q + bx;
  } else if constexpr (Q_GRAN == QuantGranularity::kPerWarp) {
    const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
    q_scale_idx = batch_id * num_qo_heads * num_warp_block_q +
                  head_id * num_warp_block_q + bx * num_warps_q +
                  get_warp_idx_q<num_warps_q, num_warps_k>();
  } else if constexpr (Q_GRAN == QuantGranularity::kPerThread) {
    if constexpr (head_dim == 128 && WARP_Q == 16) {
      constexpr uint32_t quant_warps_q = CTA_Q / 32;
      // The quantizer writes scales per 128-row block (4 x 32-row sub-blocks),
      // so the per-head stride is ceil(Lq/128)*32 for every CTA_Q.
      const uint32_t num_warp_block_q = ((qo_len + 127) / 128) * 4;
      q_scale_idx =
          batch_id * num_qo_heads * (num_warp_block_q * 8) +
          head_id * (num_warp_block_q * 8) + bx * (quant_warps_q * 8) +
          (get_warp_idx_q<num_warps_q, num_warps_k>() / 2) * 8 + lane_id / 4;
    } else {
      const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
      q_scale_idx =
          batch_id * num_qo_heads * (num_warp_block_q * 8) +
          head_id * (num_warp_block_q * 8) + bx * (num_warps_q * 8) +
          get_warp_idx_q<num_warps_q, num_warps_k>() * 8 + lane_id / 4;
    }
  }

  if constexpr (K_GRAN == QuantGranularity::kPerBlock) {
    const uint32_t num_block_k = div_ceil(kv_len, CTA_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * num_block_k +
                  (head_id / num_kv_groups) * num_block_k;
  } else if constexpr (K_GRAN == QuantGranularity::kPerWarp) {
    const uint32_t num_warp_block_k =
        div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * num_warp_block_k +
                  (head_id / num_kv_groups) * num_warp_block_k +
                  get_warp_idx_k<num_warps_q, num_warps_k>();
  } else if constexpr (K_GRAN == QuantGranularity::kPerThread) {
    const uint32_t num_warp_block_k =
        div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K);
    k_scale_idx =
        batch_id * (num_qo_heads / num_kv_groups) * (num_warp_block_k * 4) +
        (head_id / num_kv_groups) * (num_warp_block_k * 4) +
        get_warp_idx_k<num_warps_q, num_warps_k>() * 4 + lane_id % 4;
  }

  constexpr uint32_t k_scale_advance_offset =
      (K_GRAN == QuantGranularity::kPerBlock)  ? 1
      : (K_GRAN == QuantGranularity::kPerWarp) ? (CTA_K / WARP_K)
                                               : (CTA_K / WARP_K) * 4;

  // initialize o, m, d
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      if constexpr (std::is_same<DTypeSVAccum, float>::value) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          RO[fq][fv][k] = 0.0f;
        }
      }
    }
  }
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) {
      m[fq][k] = -50000.0f;
      d[fq][k] = 1.0f;
      valid[fq][k] = false;
    }
  }

  constexpr uint32_t K_smem_idx_offset = CTA_Q;
  constexpr uint32_t V_smem_idx_offset = CTA_Q + CTA_K;

  constexpr SwizzleMode swizzle_mode_QK =
      (QK_SMEM_STRIDE == 32)   ? SwizzleMode::k32B
      : (QK_SMEM_STRIDE == 64) ? SwizzleMode::k64B
                               : SwizzleMode::k128B;
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_Q(smem);
  smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK> smem_K(
      smem + K_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_V =
      (V_SMEM_STRIDE == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V> smem_V(
      smem + V_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_O =
      (O_SMEM_STRIDE == 32) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t<swizzle_mode_O, O_SMEM_STRIDE / PACK_SIZE_O> smem_O(smem);

  constexpr uint32_t global_to_shared_line_lanes_QK = (QK_SMEM_STRIDE == 32) ? 2
                                                      : (QK_SMEM_STRIDE == 64)
                                                          ? 4
                                                          : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_QK =
      (QK_SMEM_STRIDE == 32)   ? 16
      : (QK_SMEM_STRIDE == 64) ? 8
                               : 4;
  constexpr uint32_t global_to_shared_line_lanes_V =
      (V_SMEM_STRIDE == 64) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_V =
      (V_SMEM_STRIDE == 64) ? 8 : 4;
  constexpr uint32_t global_to_shared_line_lanes_O =
      (O_SMEM_STRIDE == 32) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_O =
      (O_SMEM_STRIDE == 32) ? 8 : 4;

  constexpr uint32_t QK_smem_iters_row =
      QK_SMEM_STRIDE / (global_to_shared_line_lanes_QK * PACK_SIZE_QK);
  constexpr uint32_t Q_smem_iters_col =
      CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t K_smem_iters_col =
      CTA_K / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t V_smem_iters_row =
      V_SMEM_STRIDE / (global_to_shared_line_lanes_V * PACK_SIZE_V);
  constexpr uint32_t V_smem_iters_col =
      head_dim / (num_warps * global_to_shared_copy_lines_per_warp_V);
  constexpr uint32_t O_smem_iters_row =
      O_SMEM_STRIDE / (global_to_shared_line_lanes_O * PACK_SIZE_O);
  constexpr uint32_t O_smem_iters_col =
      CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_O);

  int8_t *Q_lane_base_ptr =
      Q + batch_id * stride_bz_q + head_id * stride_h_q +
      (bx * CTA_Q + CTA_Q / num_warps * warp_id +
       lane_id / global_to_shared_line_lanes_QK) *
          stride_seq_q +
      (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  int8_t *K_lane_base_ptr =
      K + batch_id * stride_bz_k + (head_id / num_kv_groups) * stride_h_k +
      (CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) *
          stride_seq_k +
      (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  int8_t *V_lane_base_ptr =
      V + batch_id * stride_bz_v + (head_id / num_kv_groups) * stride_h_v +
      head_dim / num_warps * warp_id * stride_d_v +
      lane_id / global_to_shared_line_lanes_V * stride_d_v +
      (lane_id % global_to_shared_line_lanes_V) * PACK_SIZE_V;
  uint32_t Q_smem_offset_load = smem_Q.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_QK * Q_smem_iters_col +
          lane_id / global_to_shared_line_lanes_QK,
      lane_id % global_to_shared_line_lanes_QK);
  uint32_t K_smem_offset_load = smem_K.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_QK * K_smem_iters_col +
          lane_id / global_to_shared_line_lanes_QK,
      lane_id % global_to_shared_line_lanes_QK);
  uint32_t V_smem_offset_load = smem_V.get_permuted_offset(
      warp_id * global_to_shared_copy_lines_per_warp_V * V_smem_iters_col +
          lane_id / global_to_shared_line_lanes_V,
      lane_id % global_to_shared_line_lanes_V);

  uint32_t Q_smem_offset_mma = smem_Q.get_permuted_offset(
      get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id % 16,
      lane_id / 16);
  uint32_t K_smem_offset_mma = smem_K.get_permuted_offset(
      get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + lane_id % 8 +
          (lane_id / 16) * 8,
      (lane_id / 8) % 2);
  // for causal masking
  uint32_t Q_idx_lane_base =
      bx * CTA_Q + get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q +
      lane_id / 4;
  uint32_t K_idx_lane_base =
      get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + 2 * (lane_id % 4);

  // for loading
  uint32_t Q_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id +
                                  lane_id / global_to_shared_line_lanes_QK;
  uint32_t K_load_idx_lane_base =
      CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;

  const uint32_t num_iterations = div_ceil(
      mask_mode == MaskMode::kCausal ? min(kv_len, (bx + 1) * CTA_Q) : kv_len,
      CTA_K);

  // load Q with predicate
  load_global_to_share<global_to_shared_line_lanes_QK,
                       global_to_shared_copy_lines_per_warp_QK,
                       QK_smem_iters_row, Q_smem_iters_col, swizzle_mode_QK,
                       QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_Q>(
      &Q_lane_base_ptr, Q_smem_offset_load, stride_seq_q, smem_Q,
      Q_load_idx_lane_base, qo_len);
  cp_async::commit_group();
  cp_async::wait_group<0>();
  __syncthreads();

  // for num_tiles_qk_inner == 1, we load all Qs in register
  uint32_t RQ[num_tiles_q][4];
  if constexpr (num_tiles_qk_inner == 1) {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
      smem_Q.ldmatrix_m8n8x4(Q_smem_offset_mma, RQ[fq]);
      Q_smem_offset_mma = smem_Q.advance_offset_by_row<16>(Q_smem_offset_mma);
    }
  }
  // load K with predicate
  load_global_to_share<global_to_shared_line_lanes_QK,
                       global_to_shared_copy_lines_per_warp_QK,
                       QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                       QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
      &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K,
      K_load_idx_lane_base, kv_len);
  cp_async::commit_group();

  float q_scale = Q_scale[q_scale_idx];

  float original_sm_scale = sm_scale;
  float dequant_scale =
      q_scale * K_scale[k_scale_idx + 0 * k_scale_advance_offset];

  sm_scale = original_sm_scale * dequant_scale;

  // load V
  // V is padded to a complete CTA_K tile by the quantizer.
  load_int8_V_global_to_share<global_to_shared_line_lanes_V,
                             global_to_shared_copy_lines_per_warp_V,
                             V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                             V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
      &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
  cp_async::commit_group();

  K_load_idx_lane_base += CTA_K;

#pragma unroll
  for (uint32_t iter = 1; iter < num_iterations - 1; iter++) {
    // K(iter-1)/V(iter-1) were stored by the previous iteration
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_K, RS, RQ,
                                                             K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    // sm75 register double-buffer in perthread kernel: issue tile `iter`'s K/V
    // global loads into registers now so latency hides under softmax + SV mma.
    uint4 kregs[QK_smem_iters_row * K_smem_iters_col];
    uint4 vregs[V_smem_iters_row * V_smem_iters_col];
    prefetch_global_to_regs<global_to_shared_line_lanes_QK,
                            global_to_shared_copy_lines_per_warp_QK,
                            QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                            QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
        &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K, kregs);
    prefetch_V_to_regs<global_to_shared_line_lanes_V,
                       global_to_shared_copy_lines_per_warp_V,
                       V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                       V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
        &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V, vregs);

    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    if constexpr (use_fused_fp32_probabilities &&
                  mask_mode == MaskMode::kNone) {
      update_mdo_i32_u8<num_tiles_q, num_tiles_k, num_tiles_v>(
          RS, RO, m, d, sm_scale, S_U8_OFFSET, RS_u8);
    } else {
      float pv_scale[num_tiles_q][2];
      float RS_soft[num_tiles_q][num_tiles_k][8];
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
          for (uint32_t k = 0; k < 8; k++) {
            const float score = __int2float_rz(RS[fq][fk][k]);
            RS_soft[fq][fk][k] =
                pre_scale_scores ? score * sm_scale : score;
          }
        }
      }

      if constexpr (mask_mode == MaskMode::kCustom) {
        apply_custom_mask<num_tiles_q, num_tiles_k>(
            Q_idx_lane_base, K_idx_lane_base, RS_soft, valid, AttnMask,
            mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
            batch_id, head_id, qo_len, kv_len, mask_dtype_code, 1.0f);
      } else if constexpr (mask_mode == MaskMode::kCustomKey) {
        apply_custom_key_mask<num_tiles_q, num_tiles_k>(
            K_idx_lane_base, RS_soft, valid, AttnMask, mask_stride_b,
            mask_stride_h, mask_stride_k, batch_id, head_id, kv_len,
            mask_dtype_code, 1.0f);
      }

      update_mdo<num_tiles_q, num_tiles_k, num_tiles_v, true,
                 pre_scale_scores>(RS_soft, RO, m, d, pv_scale, sm_scale,
                                   S_U8_OFFSET);
      RS_to_u8<num_tiles_q, num_tiles_k>(RS_soft, RS_u8);

      if constexpr (DenominatorAccumUnit == ComputeUnit::kCudaCore) {
        accumulate_d<num_tiles_q, num_tiles_k>(RS_soft, d, pv_scale);
      }
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t k = 0; k < 2; k++)
          RS[fq][0][k] = __float_as_int(pv_scale[fq][k]);
      }
    }
    K_idx_lane_base += CTA_K;

    dequant_scale =
        q_scale * K_scale[k_scale_idx + iter * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(
        smem_V, RS, RS_u8, RO);
    __syncthreads();
    // every thread has finished reading smem_K / smem_V; store prefetched tiles
    store_regs_to_share<global_to_shared_line_lanes_QK,
                        global_to_shared_copy_lines_per_warp_QK,
                        QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                        QK_SMEM_STRIDE / PACK_SIZE_QK>(
        kregs, K_smem_offset_load, smem_K);
    store_regs_to_share<global_to_shared_line_lanes_V,
                        global_to_shared_copy_lines_per_warp_V,
                        V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
                        V_SMEM_STRIDE / PACK_SIZE_V>(
        vregs, V_smem_offset_load, smem_V);

    K_load_idx_lane_base += CTA_K;
  }

  // second last iter, apply causal mask
  if (num_iterations > 1) {
    // ensure K is ready
    cp_async::wait_group<1>();
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_K, RS, RQ,
                                                             K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    if constexpr (use_fused_fp32_probabilities &&
                  mask_mode == MaskMode::kNone) {
      update_mdo_i32_u8<num_tiles_q, num_tiles_k, num_tiles_v>(
          RS, RO, m, d, sm_scale, S_U8_OFFSET, RS_u8);
    } else {
      float pv_scale[num_tiles_q][2];
      float RS_soft[num_tiles_q][num_tiles_k][8];
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
          for (uint32_t k = 0; k < 8; k++) {
            const float score = __int2float_rz(RS[fq][fk][k]);
            RS_soft[fq][fk][k] =
                pre_scale_scores ? score * sm_scale : score;
          }
        }
      }

      if constexpr (mask_mode == MaskMode::kCausal) {
        apply_causal_mask<num_tiles_q, num_tiles_k>(
            Q_idx_lane_base, K_idx_lane_base, RS_soft,
            pre_scale_scores ? -50000.0f : -1.0e30f);
      } else if constexpr (mask_mode == MaskMode::kCustom) {
        apply_custom_mask<num_tiles_q, num_tiles_k>(
            Q_idx_lane_base, K_idx_lane_base, RS_soft, valid, AttnMask,
            mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
            batch_id, head_id, qo_len, kv_len, mask_dtype_code, 1.0f);
      } else if constexpr (mask_mode == MaskMode::kCustomKey) {
        apply_custom_key_mask<num_tiles_q, num_tiles_k>(
            K_idx_lane_base, RS_soft, valid, AttnMask, mask_stride_b,
            mask_stride_h, mask_stride_k, batch_id, head_id, kv_len,
            mask_dtype_code, 1.0f);
      }

      update_mdo<num_tiles_q, num_tiles_k, num_tiles_v, true,
                 pre_scale_scores>(RS_soft, RO, m, d, pv_scale, sm_scale,
                                   S_U8_OFFSET);
      RS_to_u8<num_tiles_q, num_tiles_k>(RS_soft, RS_u8);

      if constexpr (DenominatorAccumUnit == ComputeUnit::kCudaCore) {
        accumulate_d<num_tiles_q, num_tiles_k>(RS_soft, d, pv_scale);
      }
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t k = 0; k < 2; k++)
          RS[fq][0][k] = __float_as_int(pv_scale[fq][k]);
      }
    }
    K_idx_lane_base += CTA_K;

    __syncthreads();

    // load K with predicate
    load_global_to_share<global_to_shared_line_lanes_QK,
                         global_to_shared_copy_lines_per_warp_QK,
                         QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK,
                         QK_SMEM_STRIDE / PACK_SIZE_QK, CTA_K>(
        &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K,
        K_load_idx_lane_base, kv_len);
    cp_async::commit_group();

    dequant_scale =
        q_scale *
        K_scale[k_scale_idx + (num_iterations - 1) * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;

    // ensure V is ready
    cp_async::wait_group<1>();
    __syncthreads();

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(
        smem_V, RS, RS_u8, RO);

    __syncthreads();
    // load V
    load_int8_V_global_to_share<
        global_to_shared_line_lanes_V, global_to_shared_copy_lines_per_warp_V,
        V_smem_iters_row, V_smem_iters_col, swizzle_mode_V,
        V_SMEM_STRIDE / PACK_SIZE_V, CTA_K>(
        &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
    K_load_idx_lane_base += CTA_K;
  }

  // last iter, apply causal mask and out of bound mask
  {
    // ensure K is ready
    cp_async::wait_group<1>();
    __syncthreads();

    // compute QK^T
    if constexpr (num_tiles_qk_inner == 1) {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_K, RS, RQ,
                                                             K_smem_offset_mma);
    } else {
      compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                     num_tiles_qk_inner, swizzle_mode_QK,
                     QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(
          smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    float RS_soft[num_tiles_q][num_tiles_k][8];
    float pv_scale[num_tiles_q][2];
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const float score = __int2float_rz(RS[fq][fk][k]);
          RS_soft[fq][fk][k] =
              pre_scale_scores ? score * sm_scale : score;
        }
      }
    }

    if constexpr (mask_mode == MaskMode::kCausal) {
      apply_causal_mask<num_tiles_q, num_tiles_k>(
          Q_idx_lane_base, K_idx_lane_base, RS_soft,
          pre_scale_scores ? -50000.0f : -1.0e30f);
    } else if constexpr (mask_mode == MaskMode::kCustom) {
      apply_custom_mask<num_tiles_q, num_tiles_k>(
          Q_idx_lane_base, K_idx_lane_base, RS_soft, valid, AttnMask,
          mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
          batch_id, head_id, qo_len, kv_len, mask_dtype_code, 1.0f);
    } else if constexpr (mask_mode == MaskMode::kCustomKey) {
      apply_custom_key_mask<num_tiles_q, num_tiles_k>(
          K_idx_lane_base, RS_soft, valid, AttnMask, mask_stride_b,
          mask_stride_h, mask_stride_k, batch_id, head_id, kv_len,
          mask_dtype_code, 1.0f);
    }
    apply_out_of_bound_mask<num_tiles_q, num_tiles_k>(
        K_idx_lane_base, RS_soft, kv_len,
        pre_scale_scores ? -50000.0f : -1.0e30f);

    update_mdo<num_tiles_q, num_tiles_k, num_tiles_v, true,
               pre_scale_scores>(RS_soft, RO, m, d, pv_scale, sm_scale,
                                 S_U8_OFFSET);

    uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
    RS_to_u8<num_tiles_q, num_tiles_k>(RS_soft, RS_u8);

    if constexpr (DenominatorAccumUnit == ComputeUnit::kCudaCore) {
      accumulate_d<num_tiles_q, num_tiles_k>(RS_soft, d, pv_scale);
    }
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t k = 0; k < 2; k++)
        RS[fq][0][k] = __float_as_int(pv_scale[fq][k]);
    }
    K_idx_lane_base += CTA_K;

    // ensure V is ready
    cp_async::wait_group<0>();
    __syncthreads();

    compute_int8_sv<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k,
                    num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(
        smem_V, RS, RS_u8, RO);

    __syncthreads();
  }

  normalize_d<num_tiles_q, num_tiles_v, ComputeUnit::kCudaCore>(RO, m, d);

  if constexpr (custom_mask) {
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t k = 0; k < 2; k++) {
        int row_valid = valid[fq][k] ? 1 : 0;
        row_valid |= __shfl_xor_sync(0xffffffff, row_valid, 0x1);
        row_valid |= __shfl_xor_sync(0xffffffff, row_valid, 0x2);
        valid[fq][k] = row_valid != 0;
      }
    }
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
      for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          if (!valid[fq][(k % 4) / 2])
            RO[fq][fv][k] = 0.0f;
        }
      }
    }
  }

  // ! here we just implement the case for fp32 acumulation
  if constexpr (fuse_v_scale) {
    float v_scale[4];
    float *V_scale_base_ptr =
        V_scale + batch_id * (num_qo_heads / num_kv_groups) * head_dim +
        (head_id / num_kv_groups) * head_dim + (lane_id % 4) * 2;
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      ((float2 *)v_scale)[0] = *((float2 *)(V_scale_base_ptr + fv * 16));
      ((float2 *)v_scale)[1] = *((float2 *)(V_scale_base_ptr + fv * 16 + 8));
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
          const float scale_value = v_scale[(k / 4) * 2 + (k % 2)];
          RO[fq][fv][k] *= scale_value;
        }
      }
    }
  }

  if constexpr (fuse_v_mean) {
    float v_mean[4];
    float *V_mean_base_ptr =
        V_mean + batch_id * (num_qo_heads / num_kv_groups) * head_dim +
        (head_id / num_kv_groups) * head_dim + (lane_id % 4) * 2;
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      ((float2 *)v_mean)[0] = *((float2 *)(V_mean_base_ptr + fv * 16));
      ((float2 *)v_mean)[1] = *((float2 *)(V_mean_base_ptr + fv * 16 + 8));
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
        RO[fq][fv][0] += v_mean[0];
        RO[fq][fv][1] += v_mean[1];
        RO[fq][fv][2] += v_mean[0];
        RO[fq][fv][3] += v_mean[1];
        RO[fq][fv][4] += v_mean[2];
        RO[fq][fv][5] += v_mean[3];
        RO[fq][fv][6] += v_mean[2];
        RO[fq][fv][7] += v_mean[3];
      }
    }
  }

  // save the result to shared memory
  uint32_t smem_O_row_base =
      get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q + lane_id / 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
      uint32_t offset_O = smem_O.get_permuted_offset(
          smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O));

      if constexpr (std::is_same<DTypeSVAccum, float>::value) {
        // convert RO to half
        uint32_t RO_f16[4];
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
          if constexpr (std::is_same<DTypeOut, half>::value) {
            ((half2 *)RO_f16)[k] = __float22half2_rn(((float2 *)RO[fq][fv])[k]);
          } else {
            ((nv_bfloat162 *)RO_f16)[k] =
                __float22bfloat162_rn(((float2 *)RO[fq][fv])[k]);
          }
        }

        ((uint32_t *)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[0];
        ((uint32_t *)(smem_O.base + offset_O +
                      8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] =
            RO_f16[1];

        offset_O = smem_O.get_permuted_offset(
            smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O) + 1);
        ((uint32_t *)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[2];
        ((uint32_t *)(smem_O.base + offset_O +
                      8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] =
            RO_f16[3];
      }
    }
  }

  __syncwarp();

  // shared memory to global memory
  DTypeOut *O_lane_ptr =
      O + batch_id * stride_bz_o + head_id * stride_h_o +
      (bx * CTA_Q + WARP_Q * get_warp_idx_q<num_warps_q, num_warps_k>() +
       lane_id / global_to_shared_line_lanes_O) *
          stride_seq_o +
      lane_id % global_to_shared_line_lanes_O * PACK_SIZE_O;
  uint32_t offset_O = smem_O.get_permuted_offset(
      get_warp_idx_q<num_warps_q, num_warps_k>() * WARP_Q +
          lane_id / global_to_shared_line_lanes_O,
      lane_id % global_to_shared_line_lanes_O);
  uint32_t O_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id +
                                  lane_id / global_to_shared_line_lanes_O;

#pragma unroll
  for (uint32_t i = 0; i < O_smem_iters_col; i++) {
#pragma unroll
    for (uint32_t j = 0; j < O_smem_iters_row; j++) {
      if (O_load_idx_lane_base < qo_len) {
        smem_O.store_128b(offset_O, O_lane_ptr);
      }
      O_lane_ptr += (global_to_shared_line_lanes_O * PACK_SIZE_O);
      offset_O = smem_O.advance_offset_by_column<global_to_shared_line_lanes_O>(
          offset_O);
    }

    offset_O =
        smem_O.advance_offset_by_row<global_to_shared_copy_lines_per_warp_O>(
            offset_O - (O_smem_iters_row * global_to_shared_line_lanes_O));
    O_lane_ptr +=
        ((global_to_shared_copy_lines_per_warp_O * stride_seq_o) -
         (O_smem_iters_row * global_to_shared_line_lanes_O * PACK_SIZE_O));
    O_load_idx_lane_base += global_to_shared_copy_lines_per_warp_O;
  }
}

// ----------------------------------------------------------------------------
// Host entry: comfy-kitchen reference path (per-thread QK quantization with
// block-Hadamard rotation + K anchor centering, per-channel V int8, u8P x s8V
// kernel). q/k/v: [B, H, L, D] (HND, layout=1) or [B, L, H, D] (NHD, layout=0),
// fp16/bf16/fp32, contiguous in the last dim. Returns the output in the same
// layout (bf16 for fp32 input, else input dtype).
// ----------------------------------------------------------------------------
torch::Tensor qk_int8_pv_int8_perthread_attn(torch::Tensor q, torch::Tensor k,
                                             torch::Tensor v, double scale,
                                             int64_t cta_k_override,
                                             int64_t tensor_layout) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q/k/v must be CUDA");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D");
  TORCH_CHECK(q.size(0) == k.size(0) && k.size(0) == v.size(0), "batch mismatch");
  TORCH_CHECK(q.size(3) == k.size(3) && k.size(3) == v.size(3), "head_dim mismatch");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
              "last dim must be contiguous");

  auto stream = at::cuda::getCurrentCUDAStream();

  const bool nhd = (tensor_layout == 0);
  // The reference path works on HND [B, H, L, D]; convert NHD input and the
  // output back. NOTE: the head-divisibility check happens after the layout
  // conversion because in NHD layout size(1) is the sequence length.
  torch::Tensor q_h = nhd ? q.transpose(1, 2).contiguous() : q.contiguous();
  torch::Tensor k_h = nhd ? k.transpose(1, 2).contiguous() : k.contiguous();
  torch::Tensor v_h = nhd ? v.transpose(1, 2).contiguous() : v.contiguous();

  const int B = q_h.size(0);
  const int H_q = q_h.size(1);
  const int Lq = q_h.size(2);
  const int H_kv = k_h.size(1);
  const int Lk = k_h.size(2);
  const int original_head_dim = q_h.size(3);

  TORCH_CHECK(H_q % H_kv == 0, "num_qo_heads must be divisible by num_kv_heads");
  TORCH_CHECK(k_h.size(2) == v_h.size(2), "kv_len mismatch");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && k.scalar_type() == v.scalar_type(),
              "q/k/v dtype mismatch");
  // The M2 reference path runs on fp16 (matches the SM75 int8 kernel); fp32 and
  // bf16 inputs are rejected rather than silently downcast.
  TORCH_CHECK(q.scalar_type() == torch::kFloat16,
              "qk_int8_pv_int8_perthread_attn supports fp16 only");

  const int kernel_head_dim =
      (original_head_dim <= 64) ? 64 : (original_head_dim <= 128) ? 128 : 256;

  torch::Tensor q_p = q_h, k_p = k_h, v_p = v_h;
  if (kernel_head_dim != original_head_dim) {
    q_p = torch::constant_pad_nd(q_h, {0, kernel_head_dim - original_head_dim});
    k_p = torch::constant_pad_nd(k_h, {0, kernel_head_dim - original_head_dim});
    v_p = torch::constant_pad_nd(v_h, {0, kernel_head_dim - original_head_dim});
  }
  q_p = q_p.contiguous();
  k_p = k_p.contiguous();
  v_p = v_p.contiguous();

  const int cta_k = (cta_k_override > 0)
                        ? (int)cta_k_override
                        : ((kernel_head_dim >= 128 && Lk > 1024) ? 128 : 64);
  TORCH_CHECK(cta_k == 64 || cta_k == 128, "cta_k must be 64 or 128");
  TORCH_CHECK(!(cta_k == 128 && kernel_head_dim == 64),
              "cta_k 128 requires head_dim >= 128");

  const int64_t padded_k_length = ((Lk + cta_k - 1) / cta_k) * cta_k;

  auto int8_opts = q.options().dtype(torch::kInt8);
  auto f32_opts = q.options().dtype(torch::kFloat32);
  auto i32_opts = q.options().dtype(torch::kInt32);

  torch::Tensor q_int8 = torch::empty({B, H_q, Lq, kernel_head_dim}, int8_opts);
  torch::Tensor k_int8 = torch::empty({B, H_kv, Lk, kernel_head_dim}, int8_opts);

  const int q_scales_per_block = (kernel_head_dim == 256) ? 64 : 32;
  torch::Tensor q_scale = torch::empty(
      {B, H_q, ((Lq + 127) / 128) * q_scales_per_block}, f32_opts);
  torch::Tensor k_scale = torch::empty(
      {B, H_kv, ((Lk + cta_k - 1) / cta_k) * 4}, f32_opts);

  torch::Tensor anchor_indices = torch::empty({B, H_kv}, i32_opts);

  const int input_dtype_code =
      (q.scalar_type() == torch::kFloat32) ? 0
      : (q.scalar_type() == torch::kFloat16) ? 1
                                             : 2;

  torch::Tensor output = torch::empty(
      {B, H_q, Lq, kernel_head_dim}, q.options().dtype(torch::kFloat16));

  // ---- Q/K per-thread quantization (rotation + anchor centering) ----
  const int warpq = (kernel_head_dim == 256) ? 16 : 32;
  launch_quant_qk_per_thread_int8(
      q_p.data_ptr(), q_int8.data_ptr(), q_scale.data_ptr(), k_p.data_ptr(),
      k_int8.data_ptr(), k_scale.data_ptr(), B, H_q, Lq, H_kv, Lk,
      kernel_head_dim, /*BLKQ=*/128, warpq, /*BLKK=*/cta_k, /*WARPK=*/cta_k,
      q_p.stride(0), q_p.stride(1), q_p.stride(2), k_p.stride(0), k_p.stride(1),
      k_p.stride(2), input_dtype_code, anchor_indices.data_ptr(), stream);

  // ---- V per-channel quantization [B,H,D,padded_N] (local M2 quantizer,
  //      bit-identical to the reference quant_v, verified by probe; padded to
  //      a full CTA_K tile so the kernel never reads outside the allocation) ----
  torch::Tensor v_int8 = torch::empty(
      {B, H_kv, kernel_head_dim, padded_k_length}, int8_opts);
  torch::Tensor v_scale = torch::empty({B, H_kv, kernel_head_dim}, f32_opts);
  const int v_threads = (Lk <= 256) ? 128 : 512;
  if (v_threads == 128) {
    quant_v_int8_kernel<half, 128><<<B * H_kv * (kernel_head_dim / kVDTile), 128, 0, stream>>>(
        reinterpret_cast<const half *>(v_p.data_ptr()), v_int8.data_ptr<int8_t>(),
        v_scale.data_ptr<float>(), Lk, (int)padded_k_length, H_kv,
        kernel_head_dim, v_p.stride(0), v_p.stride(1), v_p.stride(2));
  } else {
    quant_v_int8_kernel<half, 512><<<B * H_kv * (kernel_head_dim / kVDTile), 512, 0, stream>>>(
        reinterpret_cast<const half *>(v_p.data_ptr()), v_int8.data_ptr<int8_t>(),
        v_scale.data_ptr<float>(), Lk, (int)padded_k_length, H_kv,
        kernel_head_dim, v_p.stride(0), v_p.stride(1), v_p.stride(2));
  }
  cudaError_t verr = cudaGetLastError();
  if (verr != cudaSuccess) {
    throw std::runtime_error(std::string("quant_v_int8 kernel launch failed: ") +
                             cudaGetErrorString(verr));
  }
  v_int8 = v_int8.view({B * H_kv * kernel_head_dim, padded_k_length});
  v_scale = v_scale.view({B * H_kv * kernel_head_dim});

  // ---- attention kernel ----
  // v_int8 is [B*H*D, padded_N] row-major: row = (b*H+h)*D+d.
  const int64_t stride_bz_v = (int64_t)H_kv * kernel_head_dim * padded_k_length;
  const int64_t stride_h_v = (int64_t)kernel_head_dim * padded_k_length;
  const int64_t stride_d_v = padded_k_length;

  const float sm_scale = (float)(original_head_dim > 0
                                     ? (scale > 0 ? scale : 1.0 / std::sqrt((double)original_head_dim))
                                     : scale);

  if (kernel_head_dim == 128 && (cta_k == 64 || cta_k == 128)) {
    constexpr int HEAD_DIM = 128;
    size_t smem_max =
        std::max(static_cast<size_t>(128 * HEAD_DIM * sizeof(int8_t) +
                                     cta_k * HEAD_DIM * sizeof(int8_t) +
                                     cta_k * HEAD_DIM * sizeof(int8_t)),
                 static_cast<size_t>(128 * HEAD_DIM * sizeof(half)));
    dim3 grid(div_ceil(Lq, 128), H_q, B);
    dim3 block(32, (128 / 16));
    if (cta_k == 128) {
      auto kernel_func = qk_int8_pv_int8_attn_kernel_perthread<
          /*CTA_Q=*/128, /*CTA_K=*/128, /*WARP_Q=*/16, /*WARP_K=*/128,
          HEAD_DIM, DataType::kInt8, QuantGranularity::kPerThread,
          QuantGranularity::kPerThread, float, false, half,
          ComputeUnit::kCudaCore, MaskMode::kNone, false, true, false, false,
          /*fuse_fp32_probabilities=*/true>;
      cudaError_t error = cudaFuncSetAttribute(
          kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_max));
      if (error != cudaSuccess) {
        throw std::runtime_error(
            "qk_int8_pv_int8_perthread_attn failed to request " +
            std::to_string(smem_max) + " bytes of dynamic shared memory: " +
            cudaGetErrorString(error));
      }
      kernel_func<<<grid, block, smem_max, stream>>>(
          q_int8.data_ptr<int8_t>(), k_int8.data_ptr<int8_t>(),
          v_int8.data_ptr<int8_t>(), reinterpret_cast<half *>(output.data_ptr()), nullptr,
          q_scale.data_ptr<float>(), k_scale.data_ptr<float>(),
          v_scale.data_ptr<float>(), nullptr, nullptr, 0, 0, 0, 0, 0, Lq, Lk,
          H_q / H_kv, q_int8.stride(0), q_int8.stride(2), q_int8.stride(1),
          k_int8.stride(0), k_int8.stride(2), k_int8.stride(1),
          (uint32_t)stride_bz_v, (uint32_t)stride_h_v, (uint32_t)stride_d_v,
          output.stride(0), output.stride(2), output.stride(1), sm_scale);
    } else {
      auto kernel_func = qk_int8_pv_int8_attn_kernel_perthread<
          /*CTA_Q=*/128, /*CTA_K=*/64, /*WARP_Q=*/16, /*WARP_K=*/64,
          HEAD_DIM, DataType::kInt8, QuantGranularity::kPerThread,
          QuantGranularity::kPerThread, float, false, half,
          ComputeUnit::kCudaCore, MaskMode::kNone, false, true, false, false,
          /*fuse_fp32_probabilities=*/true>;
      cudaError_t error = cudaFuncSetAttribute(
          kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_max));
      if (error != cudaSuccess) {
        throw std::runtime_error(
            "qk_int8_pv_int8_perthread_attn failed to request " +
            std::to_string(smem_max) + " bytes of dynamic shared memory: " +
            cudaGetErrorString(error));
      }
      kernel_func<<<grid, block, smem_max, stream>>>(
          q_int8.data_ptr<int8_t>(), k_int8.data_ptr<int8_t>(),
          v_int8.data_ptr<int8_t>(), reinterpret_cast<half *>(output.data_ptr()), nullptr,
          q_scale.data_ptr<float>(), k_scale.data_ptr<float>(),
          v_scale.data_ptr<float>(), nullptr, nullptr, 0, 0, 0, 0, 0, Lq, Lk,
          H_q / H_kv, q_int8.stride(0), q_int8.stride(2), q_int8.stride(1),
          k_int8.stride(0), k_int8.stride(2), k_int8.stride(1),
          (uint32_t)stride_bz_v, (uint32_t)stride_h_v, (uint32_t)stride_d_v,
          output.stride(0), output.stride(2), output.stride(1), sm_scale);
    }
  } else {
    throw std::runtime_error(
        "qk_int8_pv_int8_perthread_attn: only head_dim==128 with cta_k 64/128 is supported");
  }

  cudaError_t launch_err = cudaGetLastError();
  if (launch_err != cudaSuccess) {
    throw std::runtime_error(
        std::string("qk_int8_pv_int8_perthread_attn kernel launch failed: ") +
        cudaGetErrorString(launch_err));
  }

  if (kernel_head_dim != original_head_dim) {
    output = output.narrow(3, 0, original_head_dim).contiguous();
  }
  return nhd ? output.transpose(1, 2).contiguous() : output;
}
