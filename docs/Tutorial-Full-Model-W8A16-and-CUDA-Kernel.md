# 全模型 W8A16 量化与 CUDA C++ 算子渐进优化实战指南

本教程承接 [CUDA Graph 与 LMHead W8A16 量化的收益边界](Tutorial-CUDA-Graph-and-LM-Head-Quantization.md)，目标是把此前针对单层 LMHead 的 0.6B 实验，升级为一套**同时覆盖推理引擎改造与 CUDA C++ 底层算子优化**的完整项目，并在 7B 模型上完成端到端性能与精度闭环。

整个实践拆分为 4 个里程碑（预计 3~4 周），每个里程碑都有明确的代码落点、验证命令与面试追问自检。

---

## 总体目标与架构演进

| 维度 | 之前（LMHead 实验） | 本教程目标（全模型 + CUDA C++） |
| --- | --- | --- |
| 量化范围 | 仅 `ParallelLMHead` | 全模型 Linear（`qkv_proj` / `o_proj` / `gate_up_proj` / `down_proj`）+ `lm_head` |
| 显存收益 | 同时保留 BF16 与 INT8 权重，显存反而增加 | 释放静态 BF16 权重，模型显存接近减半，`kv_blocks` 显著增加 |
| 算子实现 | 单一版 40 行 Triton kernel | 手写 CUDA C++（`V0 → V1 → V2` 渐进优化）+ Triton + cuBLAS 横向 NCU 对比 |
| 模型规模 | 本地 RTX 3060 6GB + `Qwen3-0.6B` | 本地 0.6B 调通，云端单卡（4090/A100）跑 `Qwen2.5-7B` / `Qwen3-8B` 最终基准 |

---

## Milestone 1：全模型 W8A16 量化接入 `nano-vllm`（约 1 周）

### 1.1 先解决一个关键设计问题：如何真正省下显存？

在目前的 [embed_head.py](../nanovllm/layers/embed_head.py) 中，`enable_w8a16()` 生成了 `w8a16_weight`，但保留了原 `self.weight`（BF16）给 Prefill 用。如果推广到全模型，显存不仅没省，反而会涨 50%。

工程上处理 Prefill 与 Decode 的权衡有两种常见做法，本教程采用**做法 A**：

- **做法 A（推荐，实现干净且 Prefill 性能几乎无损）**：
  - 权重加载完成后，对每个 Linear 层执行 per-channel（按输出通道）INT8 量化，保存 `w8a16_weight (int8)` 和 `w8a16_scale (fp32/bf16)`，然后**释放原 `self.weight`**（设为 `None` 或空张量）。
  - **Decode 阶段**（Memory-bound，batch 较小）：直接调用 W8A16 融合反量化算子（先复用 Triton，Milestone 2 切换为自写 CUDA C++）。
  - **Prefill 阶段**（Compute-bound，token 数大）：按层临时将 `w8a16_weight` 反量化回 BF16（`w_bf16 = w_int8.to(torch.bfloat16) * scale[:, None]`），直接交给 `F.linear` 走 cuBLAS Tensor Core GEMM，算完立刻释放临时张量。
  - **为什么合理**：Prefill 的计算量是 `2 * T * N * K`，反量化只读一次权重（`N * K`），只要 `T` 足够大，反量化开销占比极低，同时静态权重显存直接减半。
- **边界注意点（`tie_word_embeddings`）**：
  - Qwen3-0.6B 等小模型通常开启 `tie_word_embeddings=True`，`embed_tokens.weight` 与 `lm_head.weight` 共享底层张量。
  - `embed_tokens` 是查表操作（`F.embedding`），如果只量化 Linear 层而不量化 Embedding，要确保 `lm_head` 释放自身引用时不会误删 `embed_tokens` 所需的权重（或者对 Embedding 查表后做按行反量化）。

### 1.2 代码改造清单

1. **配置项扩展**（[nanovllm/config.py](../nanovllm/config.py)）：
   - 增加 `quant_backend: str = "none"`（支持 `"none"`、`"w8a16_triton"`、`"w8a16_cuda"`），兼容或统一原有的 `lm_head_backend`。
2. **统一量化打包与分发接口**（新建 `nanovllm/layers/w8a16_linear.py`）：
   - 将 [w8a16_lm_head.py](../nanovllm/layers/w8a16_lm_head.py) 中的 `pack_lm_head` 泛化为 `pack_w8a16_weight(weight)`，复用给所有 `LinearBase` 子类。
   - 提供统一入口 `w8a16_linear(x, packed, scales, bias=None, backend="triton")`。
3. **改造 `LinearBase` 及其子类**（[nanovllm/layers/linear.py](../nanovllm/layers/linear.py)）：
   - 在 `LinearBase` 中注册 `w8a16_weight` 与 `w8a16_scale` buffer，新增 `enable_w8a16(release_bf16: bool = True)` 方法。
   - 在 `ColumnParallelLinear.forward` 和 `RowParallelLinear.forward` 中（`QKVParallelLinear` 和 `MergedColumnParallelLinear` 均继承自 `ColumnParallelLinear`）：
     - 若未启用量化：走原 `F.linear`。
     - 若启用量化：通过 `get_context().is_prefill` 或 token 数阈值分流——小 batch Decode 走 W8A16 kernel，大 token Prefill 走临时反量化 + `F.linear`（注意 `RowParallelLinear` 在 `tp_size > 1` 时仍需保留 `dist.all_reduce` 和 rank 0 加 bias 的逻辑）。
4. **模型初始化时机**（[nanovllm/engine/model_runner.py](../nanovllm/engine/model_runner.py)）：
   - 在 `load_model(...)` 加载完 safetensors 权重后、**`allocate_kv_cache()` 之前**遍历所有 `LinearBase`（与 `ParallelLMHead`）调用 `enable_w8a16()`，并执行 `torch.cuda.empty_cache()`。
   - 这一步的顺序非常关键：**必须先释放 BF16 权重，再去分配 KV Cache**，这样 `allocate_kv_cache()` 才会把省下来的显存自动转化成更多 `num_kvcache_blocks`！

### 1.3 Milestone 1 验收标准

- [ ] **单层数值单测**：写 `tests/test_w8a16_linear.py`，覆盖 `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj` 四种常见 shape 和 `batch in [1, 4, 16, 64]`，验证 W8A16 输出与 BF16 参考值的最大误差和余弦相似度（通常 > 0.999）。
- [ ] **显存与 KV 容量验证**：在 0.6B 上对比 `quant_backend="none"` vs `"w8a16_triton"`，确认模型权重显存显著下降，且 `num_kvcache_blocks` 明确上升。
- [ ] **CUDA Graph 兼容性**：开启 `--graph` 在 `b1-short`、`b4-short`、`b16-short`、`mixed` 负载下跑通无报错。
- [ ] **端到端精度验证**：复用 `eval_generation.py` 和 `eval_gsm8k.py`（先跑 `--limit 50` 快速验证，最终在 7B 跑 250 题），确认全模型 W8A16 没有出现输出乱码或准确率崩塌。

---

## Milestone 2：手写 CUDA C++ W8A16 GEMV / 小 batch 算子（约 1.5~2 周）

这一步是**拉开和普通调包选手差距的核心**。我们要把 W8A16 Decode 算子用 CUDA C++ 从零写出来，按性能分析驱动做 3 个版本的迭代，最后接入 `nano-vllm`。

### 2.1 工程骨架搭建

建议在仓库下新建 `csrc/` 目录（或 `nanovllm/csrc/`），使用 `torch.utils.cpp_extension.load`（JIT 编译，开发调试最快，改完 `.cu` 文件直接运行即自动重编）：

```text
nanovllm/
  csrc/
    w8a16_gemv.cu        # V0 / V1 / V2 CUDA kernels + PyTorch binding
  layers/
    w8a16_cuda.py        # 封装 JIT 加载与 Python 调用接口
```

问题定义：
- 输入激活 $X \in \text{BF16}^{M \times K}$（Decode 时 $M = \text{batch}$，通常为 $1 \sim 32$）
- 量化权重 $W \in \text{INT8}^{N \times K}$（行主序，每行对应一个输出通道）
- 每行缩放因子 $S \in \text{FP32}^{N}$
- 输出 $Y \in \text{BF16}^{M \times N}$，满足 $Y[m, n] = S[n] \cdot \sum_{k=0}^{K-1} X[m, k] \cdot W[n, k]$

### 2.2 三个版本的渐进式优化路线

先集中把 **$M = 1$（GEMV）** 做到接近硬件显存带宽极限，再扩展到 **$M = 2 \sim 32$（小 batch GEMM）**。

#### V0：Naive Baseline（跑通正确性与编译链路）
- **映射方式**：每个 thread 负责计算输出矩阵的一个元素 $(m, n)$，内部用循环沿 $K$ 维逐个读取 `X[m, k]` 和 `W[n, k]`，转 `float` 累加，最后乘 `S[n]` 写回。
- **预期 NCU 现象**：
  - 同一 warp 内相邻线程访问不同行 `W[n, k]`，跨步为 $K$，**完全非合并访存（Uncoalesced Global Memory Access）**，L2/DRAM 带宽利用率极低，Duration 很慢。
- **目的**：拿到最低基准线，并用 `torch.allclose` 建立自动化正确性测试。

#### V1：Warp 协同 + 向量化访存（Coalesced + `int4` / `float4` + Warp Shuffle）
- **核心改动**：
  1. **改变线程映射**：让 **1 个 Warp（32 个线程）共同负责计算 1 行输出**，32 个线程沿 $K$ 维连续切分（线程 `lane_id` 读取相邻元素），彻底实现权重 $W$ 和激活 $X$ 的**合并访存**。
  2. **向量化加载**：
     - 权重 $W$（`int8`）使用 `int4`（128-bit，一次读 16 个 `int8`）或 `int2`（64-bit，一次读 8 个 `int8`）；
     - 激活 $X$（`bf16`）使用 `float4`（128-bit，一次读 8 个 `bf16`），要求 $K$ 是 8 或 16 的倍数（Qwen/Llama 均满足）。
     - 在寄存器内把 `int8` 拆包转为 `float`（或 `__nv_bfloat162`）做 FMA 累加。
  3. **Warp 内归约**：循环结束后，用 `__shfl_down_sync(0xffffffff, sum, offset)` 在寄存器内完成 32 线程归约，无需 Shared Memory 和 `__syncthreads()`，由 `lane_id == 0` 乘以 `S[n]` 写回结果。
- **预期 NCU 现象**：
  - `DRAM Throughput` 相比 V0 暴涨（在 3060/4090 上通常可打到 **75%~88%+**），Duration 缩短数倍甚至十倍。
  - 在大矩阵（如 7B 的 `down_proj` 或 `lm_head`）上，单卡 $M=1$ 耗时应明显快于 BF16 cuBLAS（因为搬运字节数减半）。

#### V2：小 Batch 权重复用 + 多行/Split-K 调优（解决小 $N$ 或 $M > 1$ 的瓶颈）
- **为什么 V1 还不够**：
  - 当 $M = 4, 8, 16$ 时，如果把 $M$ 当作独立的 $M$ 次 GEMV，权重 $W$ 会被重复从 DRAM 读 $M$ 次，带宽直接浪费！
  - 当某些层 $N$ 较小（例如 `o_proj` 或 0.6B 的小层）时，1 个 Warp 算 1 行会导致总 Warp 数偏少，SM Occupancy 偏低。
- **核心改动**：
  1. **小 Batch 权重复用（Register Blocking over $M$）**：
     - 当 $M \le 8$ 时，1 个 Warp 依然负责 1 行权重 $W[n, :]$，但外层维护长度为 `TILE_M`（如 4 或 8）的累加器数组 `float acc[TILE_M]`；
     - 每次向量化读入一块权重 `W[n, k..k+15]` 后，依次与 `X[0..TILE_M-1, k..k+15]` 相乘累加——**权重只从 DRAM 读一次，复用了 `TILE_M` 次！**
  2. **Shared Memory 缓存激活 $X$（可选进阶）**：
     - 同一 Block 内的多个 Warp（比如 4~8 个 Warp 负责连续 4~8 行 $N$）都需要读相同的 $X[m, :]$，可先协同把一小段 $X$ 加载到 Shared Memory，减少 L1/L2 重复请求。
  3. **Split-K（可选进阶，针对 $N$ 小 $K$ 大的层）**：
     - 当 `grid_n` 远小于 GPU SM 数量时，沿 $K$ 维切分多个 Block 并行归约（最后用 `atomicAdd` 或轻量第二阶段 kernel 合并），把 SM 吃满。

### 2.3 NCU 逐版对比记录表（必须产出）

选两个代表性 shape（例如 7B 里的 `gate_up_proj`: `N=37888, K=3584` 和 `o_proj`: `N=3584, K=3584`），在 `M = 1, 4, 8, 16` 下用 `ncu` 采集并填齐下表：

```bash
ncu -f --set full --launch-count 1 \
  --kernel-name 'regex:w8a16_gemv' \
  -o results/ncu/w8a16_v1_m1 \
  python -m scripts.bench_w8a16_cuda --version v1 --m 1 --n 3584 --k 3584
```

重点对比指标：
1. `Duration (us)` 与有效带宽（$\text{Effective BW} = \frac{\text{Weight Bytes} + \text{Act Bytes}}{\text{Duration}}$，对比显卡理论峰值带宽）
2. `Memory [%]`（DRAM Throughput）与 `Compute (SM) [%]`
3. `Achieved Occupancy [%]` 与 `Registers Per Thread`
4. `Warp State Statistics` 中的 Top 2 Stall 原因（如 `Stall Long Scoreboard`、`Stall Wait`、`Stall LG Throttle`）在 `V0 → V1 → V2` 中如何变化

---

## Milestone 3：云端单卡 7B 模型全量基准测试（约 3~4 天）

本地 3060 6GB 用来完成全部开发和 0.6B 验证；全部跑通后，花 30~50 元租一张单卡 **RTX 4090 (24GB)** 或 **A100 (40/80GB)**，下载 `Qwen2.5-7B-Instruct`（或 `Qwen3-8B`），一次性跑完以下 4 组实验并保存 JSON 与图表：

1. **显存与并发容量对比**：
   - 固定 `gpu_memory_utilization=0.9`，记录 BF16 vs 全模型 W8A16 的权重显存占用、`num_kvcache_blocks`、以及可同时承载的最大 2048-token 并发请求数。
2. **Decode 吞吐与延迟随 batch 变化的收益边界**：
   - 跑 `batch = 1, 4, 8, 16, 32, 64` + `mixed` 变长负载，分别对比 `BF16 + Graph`、`W8A16 (Triton) + Graph`、`W8A16 (CUDA V2) + Graph`。
   - **重点观察拐点**：找到 W8A16 相对 BF16 加速比最高（通常是小 batch）和开始持平/反超（大 batch 转向 Compute-bound，反量化指令开销暴露）的精确 batch 临界点，并用 Roofline 模型定量解释。
3. **算子级横向对比**：
   - 在 7B 的真实层 shape 下，对比 `cuBLAS BF16`、`Triton W8A16`、`CUDA V0 / V1 / V2` 的耗时与有效带宽。
4. **端到端质量与准确率评测**：
   - 复用 [eval_gsm8k.py](../scripts/tutorial_cuda_graph_and_lm_head_quantization/eval_gsm8k.py) 跑 250 题 5-shot，给出 `strict-match` 和 `flexible-extract` 的准确率差（pp），证明全模型 W8A16 在 7B 上的精度损失可控（通常在 ±0.5~1.0 pp 以内）。

---

## Milestone 4：面试高频追问自检（做完后能答上来才算真正掌握）

每完成一个里程碑，试着合上代码回答下面 6 个问题：

1. **为什么 Decode 阶段 W8A16 能加速，而 Prefill 阶段直接用 W8A16 反量化算子反而可能变慢？**
   - 提示：从算术强度（Arithmetic Intensity）与 GPU 拐点（Ridge Point = Peak FLOPS / Peak BW）定量推导。
2. **全模型 W8A16 释放 BF16 权重后，Prefill 临时反量化带来的额外开销有多大？会成为瓶颈吗？**
   - 提示：对比反量化读写的字节数与 Prefill GEMM 的计算耗时，以及 `torch.empty` 显存复用（PyTorch Caching Allocator）。
3. **你的 CUDA C++ V1 相比 V0 为什么快了这么多？NCU 里哪个指标变化最明显？**
   - 提示：Global Memory Coalescing（Sector / Transaction 数量骤降）、`int4` 向量化减少指令发射数与 LSU 压力、Warp Shuffle 省掉 Shared Memory 同步。
4. **在 `M = 4` 或 `M = 8` 时，你的 CUDA V2 相比把 V1 跑 `M` 次省了什么？当 `M` 继续增大到 64 以上，为什么需要换 Tensor Core（如 CUTLASS / Marlin 的 `mma.sync`）？**
   - 提示：权重复用 vs 算力墙（CUDA Core FP32 FMA 算力远低于 Tensor Core BF16 算力）。
5. **在 `Qwen3-0.6B` 和 `Qwen2.5-7B` 上，LMHead 占整体 Decode 时间的比例为什么差异这么大？**
   - 提示：计算 `vocab_size * hidden_size` 占总参数量的比例（0.6B 里词表参数占比极高，7B 里 Transformer Block 占绝对大头）。
6. **如果让你把这个方案继续往生产级演进（对标 vLLM / SGLang），下一步你会做什么？**
   - 提示：W4A16（进一步压缩带宽）+ 寄存器内位运算快速反量化（LOP3/Marlin 思想）、FP8 KV Cache、以及接入 Continuous Batching + Chunked Prefill 混排调度。
