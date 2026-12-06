# 复现 CUDA Graph 与 W8A16 LMHead 实验

这份教程复现博文中的对照。使用单卡 Qwen3-0.6B，固定 **batch=1、输入 128 个 token、输出 16 个 token**。三种 profiler 的入门命令见[基础教程](Tutorial.md)。

在项目根目录运行。模型默认从 `~/huggingface/Qwen3-0.6B` 加载。

```bash
source .venv/bin/activate
mkdir -p results/runs
run=$(mktemp -d "$PWD/results/runs/advanced.XXXXXX")
profile=scripts.tutorial.profile_inference
```

## 1. 用 CUDA Graph 减少发射开销

先用基础教程采集 eager trace，再采一份 Graph trace。对齐同一个 decode step，比较 CPU 的 CUDA launch 序列和 GPU kernel 之间的空档。最后在 profiler 外分别计时。 [Graph 执行路径](../nanovllm/engine/model_runner.py#L198)

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -o "$run/graph" \
  python -m "$profile" --mode cuda --graph

python -m "$profile"
python -m "$profile" --graph
```

博文记录的 decode 耗时从 **13.25 ms/step** 降到 **5.65 ms/step**。Prefill 仍走 eager，分别为 16.48 和 16.62 ms。

## 2. 定位并验证 W8A16 LMHead

用 PyTorch Profiler 在 decode 末尾找到 `lm_head` 内的词表投影。基线的输入是 `[1, 1024]`，权重有 151936 个词表行。博文定位到 `gemv2T_kernel_val`，Nsight Compute 显示其 DRAM 吞吐约为峰值的 96%。W8A16 将权重按词表行量化为 8 位整数，输入激活使用 BF16。Triton kernel 读入压缩权重，以 FP32 累加，再乘每行 scale 写出 logits。 [量化实现](../nanovllm/layers/w8a16_lm_head.py)

```bash
for backend in bf16 w8a16; do
  python -m "$profile" --mode torch --lm-head-backend "$backend" \
    --trace "$run/$backend.json"
  ncu --profile-from-start off --nvtx --nvtx-include 'decode/lm_head' \
    --launch-count 1 --section LaunchStats --section SpeedOfLight \
    -o "$run/$backend-head" python -m "$profile" --mode cuda --lm-head-backend "$backend"
  python -m "$profile" --lm-head-backend "$backend"
done
```

在 Perfetto 确认 W8A16 trace 的 `decode → lm_head` 执行了 `lm_head_w8a16_kernel`，再用 `ncu --import` 对比两份报告的 kernel Duration。博文中该投影的 kernel 耗时约减半，完整 decode 从 **13.12** 降到 **12.11 ms/step**，输出吞吐从 **75.35** 升到 **81.08 tok/s**。

## 3. 比较同一 hidden 的 logits

脚本让 BF16 引擎用 seed 0、温度 0.6 在 32 条固定 prompt 上生成，每条最多取 12 步 decode hidden，再喂给 BF16 和 W8A16 两个 LMHead。两份 logits 用 0.6 的温度转成概率计算 KL。 [评估脚本](../scripts/tutorial_advanced/eval_lm_head_quality.py)

```bash
python -m scripts.tutorial_advanced.eval_lm_head_quality \
  --output "$run/lm_head_quality.json"
```

| 指标 | 博文实测 | 含义 |
| --- | ---: | --- |
| Decode 样本数 | 383 步 | 参与配对比较的 hidden 数 |
| Top-1 一致率 | 99.74% | 两路第一名 token 相同的比例 |
| Top-5 平均重合率 | 99.32% | 每步两路前五名的重合比例，再取平均 |
| KL p95 | 0.00447 | 逐步计算 BF16 到 W8A16 概率分布的 KL 散度，再取第 95 百分位 |

[已保存的质量结果](../results/lm_head_quality.json) · [续篇实验](Tutorial-CUDA-Graph-and-LM-Head-Quantization.md)
