# 全模型 W8A16 量化执行思路

本文档记录在 `nano-vllm` 上实现全模型 W8A16 量化的整体执行思路。相比此前仅量化单个 `LMHead`，本分支的目标是将量化推广到全模型线性层，真正释放静态 BF16 权重以换取更高的 KV Cache 容量，并在主流 7B 模型上验证端到端吞吐、显存与精度表现。

---

## 1. 核心设计思路

- **量化范围**：覆盖所有 `LinearBase` 子类（`qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj`）以及 `ParallelLMHead`，采用按输出通道（per-channel）对称 INT8 量化（权重 `int8` + 缩放因子 `scale`）。
- **释放静态 BF16 权重**：权重加载完成并打包成 W8A16 后，立即释放原始 BF16 权重并清理显存缓存，且该步骤放在 `allocate_kv_cache()` 之前执行，确保省出的显存直接转化为更多 `kv_blocks`。
- **Prefill / Decode 分流**：
  - **Decode（Memory-bound）**：调用 W8A16 融合反量化算子（如 Triton kernel），减少权重访存带宽。
  - **Prefill（Compute-bound）**：按层临时将 `int8` 权重反量化回 BF16 后走 `F.linear`（cuBLAS Tensor Core），算完即释放临时张量，兼顾显存与大 token 算力。
- **边界处理**：注意 `tie_word_embeddings=True` 时 `embed_tokens` 与 `lm_head` 共享权重的引用关系，避免误删 Embedding 查表所需的权重。

---

## 2. 大致执行步骤

### Step 1：配置与量化打包封装
- 在 [nanovllm/config.py](../nanovllm/config.py) 新增量化开关/后端配置项。
- 新建量化线性层模块（如 `nanovllm/layers/w8a16_linear.py`），统一封装 per-channel INT8 打包（`pack_w8a16_weight`）与 W8A16 前向分发接口。

### Step 2：改造 Linear 层与模型加载流程
- 改造 [nanovllm/layers/linear.py](../nanovllm/layers/linear.py) 中的 `LinearBase`、`ColumnParallelLinear`、`RowParallelLinear` 及 [nanovllm/layers/embed_head.py](../nanovllm/layers/embed_head.py)，注册量化权重与 scale，实现 `enable_w8a16()` 及 Prefill/Decode 分流逻辑。
- 在 [nanovllm/engine/model_runner.py](../nanovllm/engine/model_runner.py) 中，于权重加载之后、`allocate_kv_cache()` 之前统一触发全模型量化与 BF16 权重释放。

### Step 3：本地验证（0.6B 调通）
- **数值正确性**：编写单层单测，覆盖 4 种常见线性层 shape 与不同 batch，校验输出误差与余弦相似度。
- **功能与显存验证**：对比量化前后模型权重显存与 `num_kvcache_blocks` 变化；验证开启 CUDA Graph 在静态/变长负载下正常运行。
- **端到端生成检查**：抽样运行生成对比与小规模 GSM8K，确认无乱码或精度崩塌。

### Step 4：云端单卡 7B 全量基准评测
- 租用单卡 4090 / A100，在 `Qwen2.5-7B`（或 `Qwen3-8B`）上完成四组核心对比：
  1. **显存与并发容量**：BF16 vs W8A16 权重显存、`kv_blocks` 增量及可承载并发请求数。
  2. **收益边界曲线**：不同 batch（`1 ~ 64`）与变长负载下的 Decode 延迟、吞吐，找出 W8A16 从带宽受益转向计算/反量化受限的 batch 拐点。
  3. **Profiling 定位**：用 `nsys` / `ncu` 确认全模型量化后的新热点与 DRAM/L2 带宽变化。
  4. **精度评测**：跑 GSM8K 5-shot 250 题，对比 `strict-match` 与 `flexible-extract` 准确率差。

---

## 3. 关键思考问题

1. 为什么 Decode 阶段 W8A16 能带来加速，而 batch 增大或进入 Prefill 后优势会收窄甚至反转？
2. 释放静态 BF16 权重后，Prefill 按层临时反量化的开销占比有多大？是否会成为瓶颈？
3. 从 `0.6B` 切换到 `7B` 后，各层（Attention Linear / MLP / LMHead）的耗时占比和整体加速比发生了什么变化？
