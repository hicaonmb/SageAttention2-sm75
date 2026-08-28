# SageAttention2 (SM75 fork)

SageAttention 的 NVIDIA Turing (SM75 / RTX 20xx) 适配分支。原仓库：<https://github.com/thu-ml/SageAttention>

MMA 修复参考：<https://github.com/1506086927>

## 特性
No triton needed. Using cuda backend.
- **M1（fp16 PV）**：int8 QK + fp16 PV，CUDA kernel（`sageattn_qk_int8_pv_fp16_cuda`），fp32 累加
- **M2（int8 PV，opt-in）**：int8 QK + uint8 P × int8 V tensor-core PV，V 投影跑在 INT8 张量核上（Turing 上吞吐 2 倍于 FP16），V 共享内存带宽减半。`sm75` 专属，`head_dim==128`，fp16
  - **QK 前端采用参考实现**：per-thread 量化 + block-Hadamard 旋转（保持点积不变、消除离群值）+ K anchor 采样居中（softmax 不变、缩小量化范围）。

## 安装 / 编译

```bash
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

```python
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


