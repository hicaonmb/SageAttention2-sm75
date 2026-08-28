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

#include "../torch_compat.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "attn_cuda_sm80.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.def("qk_int8_sv_f16_accum_f32_attn", &qk_int8_sv_f16_accum_f32_attn, "QK int8 sv f16 accum f32 attn per warp");
  m.def("qk_int8_sv_f16_accum_f16_attn", &qk_int8_sv_f16_accum_f16_attn, "QK int8 sv f16 accum f16 attn per warp");
  m.def("qk_int8_sv_f16_accum_f16_fuse_v_mean_attn", &qk_int8_sv_f16_accum_f16_fuse_v_mean_attn, "QK int8 sv f16 accum f16 attn per warp fuse v mean");

  m.def("qk_int8_sv_f16_accum_f16_attn_inst_buf", &qk_int8_sv_f16_accum_f16_attn_inst_buf, "QK int8 sv f16 accum f16 attn inst buf");

  // OPT-IN M2: int8 PV for SM75 (u8 probabilities x s8 V on tensor cores).
  // fuse_v_scale: 0 = dequant v_scale in Python (default, backward-compatible);
  // 1 = merge per-d v_scale into the kernel epilogue (skip the extra global
  // read/write pass). Non-zero values beyond 1 are normalized to 1.
  m.def("qk_int8_pv_int8_attn", &qk_int8_pv_int8_attn,
        "QK int8 + PV int8 attn (opt-in)",
        py::arg("query"), py::arg("key"), py::arg("v_int8"), py::arg("v_scale"),
        py::arg("output"), py::arg("query_scale"), py::arg("key_scale"),
        py::arg("tensor_layout"), py::arg("is_causal"), py::arg("qk_quant_gran"),
        py::arg("sm_scale"), py::arg("fuse_v_scale") = 0);
  m.def("quant_v_int8", &quant_v_int8, "Quantize V to per-channel int8 in transposed [B,H,D,padded_N] layout");

  // Reference int8 PV path with per-thread QK quantization (block-Hadamard
  // rotation + K anchor centering), matching the comfy-kitchen kernel that the
  // user verified as stripe-free. q/k/v: [B,H,L,D] (layout=1) or [B,L,H,D]
  // (layout=0); returns output in the same layout.
  m.def("qk_int8_pv_int8_perthread_attn", &qk_int8_pv_int8_perthread_attn,
        "QK int8 per-thread + PV int8 attn (kitchen-reference)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale") = -1.0,
        py::arg("cta_k_override") = 0, py::arg("tensor_layout") = 1);
}