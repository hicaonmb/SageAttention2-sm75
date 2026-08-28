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
 */

#include <torch/extension.h>

torch::Tensor qk_int8_sv_f16_accum_f32_attn(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale,
                    int return_lse);

torch::Tensor qk_int8_sv_f16_accum_f16_attn(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale,
                    int return_lse);

torch::Tensor qk_int8_sv_f16_accum_f16_attn_inst_buf(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale,
                    int return_lse);

torch::Tensor qk_int8_sv_f16_accum_f16_fuse_v_mean_attn(torch::Tensor query,
                    torch::Tensor key,
                    torch::Tensor value,
                    torch::Tensor output,
                    torch::Tensor query_scale,
                    torch::Tensor key_scale,
                    torch::Tensor value_mean,
                    int tensor_layout,
                    int is_causal,
                    int qk_quant_gran,
                    float sm_scale,
                    int return_lse);

// OPT-IN M2: int8 QK + int8 PV (u8 probabilities x s8 V) for SM75.
// qk_int8_pv_int8_attn: entry point. V must be uint-quantized to int8 in the
//   TRANSPOSED layout [B, H, D, padded_N] (see quant_v_int8) with per-channel
//   scales [B, H, D].
// quant_v_int8: V fp16 [B, H, N, D] -> {v_int8 [B, H, D, padded_N], v_scale [B, H, D]}.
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
                    int fuse_v_scale);

std::vector<torch::Tensor> quant_v_int8(torch::Tensor v,
                    int tensor_layout);

// Reference int8 PV path with per-thread QK quantization (block-Hadamard
// rotation + K anchor centering), matching the comfy-kitchen kernel.
torch::Tensor qk_int8_pv_int8_perthread_attn(torch::Tensor q,
                    torch::Tensor k,
                    torch::Tensor v,
                    double scale,
                    int64_t cta_k_override,
                    int64_t tensor_layout);