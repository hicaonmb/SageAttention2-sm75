# SageAttention2 (SM75 fork)

> **更新记录（2026-12-16 10:43）— 已合入（SM75 M2 int8 PV 优化）**

> **优化项目**（修改文件：`csrc/math.cuh`、`csrc/qattn/attn_utils.cuh`、`csrc/qattn/qk_int8_pv_int8_cuda.cu`）：

> - **去除 XU-pipe 转换争用**：在 `sm_89` 以下使用 `math::i2f_exact`（魔数加减）和 `pack_u8x4_exact_nonneg`（`fminf` + `+2^23` + `__byte_perm`）替代原生 `I2F` / `cvt.rni` / `cvt.pack`，避免与 softmax 的 `MUFU.EX2` 争用 XU 流水线；增加 `head_dim <= 256 && CTA_K <= 128` 精确度静态断言，输出保持与优化前逐位一致（`torch.equal == True`）。
> - **主循环寄存器预取双缓冲**：在 `QK` MMA 后将下一 tile 的 K/V 从全局内存预取至寄存器，在 `PV` MMA 后写回共享内存，每轮迭代 `__syncthreads()` 由 4 次降至 2 次（主路径 `128×128` 编译结果 252 registers、0 spills）。
> - **整型** **`__dp4a`** **分母累加**（`update_mdo_i32_u8`）：直接对打包的 `uint8×4` 概率字节做整数点积累加分母。
> - **`quant_v_int8_kernel`** **前端优化**：Pass 1 采用符号位掩码 + `vmax2.u32` 计算 absmax，Pass 2 经共享内存合并写回，并将 `kVDTile` 从 8 提升至 16 实现 32B 满扇区加载（42K 下量化耗时由 \~8.2 ms 降至 \~5.08 ms）。
> - **修复** **`q_scale`** **per-head 步长**：使用 `num_warp_block_q = ((qo_len + 127) / 128) * 4` 对齐量化器的 128-row 分块布局。

> **与** **`ck-int8`（Comfy Kitchen 0.2.44）实测对比**（测试时间：`2026-12-16 10:35`，GPU：RTX 2080 Ti 22GB / SM75，`B=1, H=56, D=128, fp16`）：

| 序列长度 | 精度校验（vs `ck-int8`） | 本分支（`sage2-sm75`） | `ck-int8` | 加速比 |
| --- | --- | ---: | ---: | ---: |
| **15.8K**（真实视频 `s=15787`） | `rel_l2 = 0.000018` | **min 61.42 ms**（med 61.48 ms） | min 67.50 ms（med 67.78 ms） | **1.099x（快 9.01%）** |
| **42K**（合成 `s=42112`） | `rel_l2 = 0.000015` | **min 427.25 ms**（med 427.60 ms） | min 457.26 ms（med 458.05 ms） | **1.070x（快 6.56%）** |

SageAttention 的 NVIDIA Turing (SM75 / RTX 20xx) 适配分支。原仓库：[https://github.com/thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)

MMA 修复参考：[https://github.com/1506086927](https://github.com/1506086927)

## 特性

No triton needed. Using cuda backend.

- **M1（fp16 PV）**：int8 QK + fp16 PV，CUDA kernel（`sageattn_qk_int8_pv_fp16_cuda`），fp32 累加
- **M2（int8 PV，opt-in）**：int8 QK + uint8 P × int8 V tensor-core PV，V 投影跑在 INT8 张量核上（Turing 上吞吐 2 倍于 FP16），V 共享内存带宽减半。`sm75` 专属，`head_dim==128`，fp16
    - **QK 前端采用参考实现**：per-thread 量化 + block-Hadamard 旋转（保持点积不变、消除离群值）+ K anchor 采样居中（softmax 不变、缩小量化范围）。

## 安装 / 编译

```
python setup.py bdist_wheel
pip install --force-reinstall --no-deps dist/sageattention-2.1.2-cp312-cp312-win_amd64.whl
```

编译目标架构由本机 GPU 自动探测（`TORCH_CUDA_ARCH_LIST=7.5` 可固定）。`csrc/qattn/` 保持原始 sage 五文件结构：

```
csrc/qattn/
├── attn_cuda_sm80.h
├── attn_utils.cuh          # 含 int8 PV 参考路径的软max/掩码/累加重载
├── pybind_sm80.cpp         # 入口注册
├── qk_int8_pv_int8_cuda.cu # M2：per-thread QK 量化 + u8P×s8V kernel + 参考路径
└── qk_int_sv_f16_cuda_sm80.cu  # M1 fp16 PV
```

## 使用

### Python API

```
from sageattention import sageattn

# M2（int8 PV）
o = sageattn(q, k, v, tensor_layout="HND", pv_backend="int8")

# M1（fp16 PV）
o = sageattn(q, k, v, tensor_layout="HND")   # sm75 默认 fp16_cuda
o = sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout="HND", pv_accum_dtype="fp32")
```

三种后端均保留并可顶层导入：

| 入口 | 后端 |
| --- | --- |
| `sageattn_qk_int8_pv_int8_cuda` | M2 int8 PV（sm75） |
| `sageattn_qk_int8_pv_fp16_cuda` | M1 fp16 PV CUDA |

### ComfyUI 节点：`ComfyUI-Sage-sm75`

把 `ComfyUI-Sage-sm75/` 放入 `<ComfyUI>/custom_nodes/`，重启后节点下拉两个选项：

- `sageattn_qk_int8_pv_int8_cuda`（默认）— M2 速度更快
- `sageattn_qk_int8_pv_fp16_cuda` — M1 原生sage路径，速度慢

M2 快路径条件外的调用自动走完整 `sageattn(...)`，对任意模型安全。切换后端重跑节点即可，删除节点即还原（无 disabled 选项）。

## 性能（SM75 / RTX 2080 Ti，H8 HND，D128，fp16，API 层 vs M1）

| L | M1 | M2 | 加速 |
| --- | --- | --- | --- |
| 4096 | 1963 us | 1495 us | 1.31x |
| 8192 | 4932 us | 4116 us | 1.20x |
| 12000 | — | — | 1.33x |
| 20480 | — | — | 1.40x |
