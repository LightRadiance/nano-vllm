# CUDA Graph 与 LMHead W8A16 量化的收益边界

从[进阶教程](Tutorial-Advanced.md)的固定负载出发，做三组对照。先改变请求形状，再测 LMHead 随 batch 的变化，最后让 BF16 和 W8A16 分别生成完整序列。

在项目根目录运行。各脚本默认使用单卡 Qwen3-0.6B，可以用 `--model` 指定本地目录。

```bash
source .venv/bin/activate
mkdir -p results/runs
run=$(mktemp -d "$PWD/results/runs/graph-and-w8a16.XXXXXX")
study=scripts.tutorial_cuda_graph_and_lm_head_quantization
```

## 1. CUDA Graph 在变长和动态 batch 下还有多少收益

保持 BF16，只切换 eager 和 Graph。固定负载统一生成 16 个 token。混合负载先提交三条输入长度为 128、512、256 的请求，第 4 个 decode step 后再提交两条，输出预算不同，请求会陆续完成。

| 负载 | 对照什么 |
| --- | --- |
| `b1-short`、`b1-long` | 单请求的输入从 128 增至 1024 token |
| `b3-short`、`b4-short`、`b8-short` | batch 3 和 4 都用 bucket 4，batch 8 用 bucket 8 |
| `mixed` | 不同长度的请求交错入队，实际 batch 先从 3 增至 5，再随请求完成下降 |

```bash
for workload in b1-short b1-long b3-short b4-short b4-long b8-short b8-long b16-short b24-short b32-short b40-short b48-short b56-short b64-short mixed; do
  python -m "$study.bench_decode" --workload "$workload" > "$run/$workload-eager.json"
  python -m "$study.bench_decode" --workload "$workload" --graph > "$run/$workload-graph.json"
done
```

```bash
for workload in b128-short b256-short b512-short; do
  python -m "$study.bench_decode" --workload "$workload" > "$run/$workload-eager.json"
  python -m "$study.bench_decode" --workload "$workload" --graph > "$run/$workload-graph.json"
done
```

先按相同负载对比 `decode_p50_ms`、`decode_p95_ms` 和 `decode_tok_s`。再读 `decode_by_batch`，看 p95 变化是否伴随某个实际 batch 的耗时变化。用 `prefill_total_p50_ms` 看 prefill 成本，用 `output_tok_s` 看包含 prefill 的吞吐。脚本默认预热两轮、计时五轮。两组使用相同的请求、入队规则和输出预算。 [基准脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/bench_decode.py)

用已安装 Pillow 的系统 Python 把上述结果汇总成 PNG。每次补完结果后，重新运行这条命令即可。

```bash
/usr/bin/python3 -m "$study.render_cuda_graph_table" --input-dir "$run"
```

图片默认保存为输入目录中的 `cuda_graph_summary.png`。省略 `--input-dir` 时，脚本读取 `results/runs/cuda_graph`。 [表格生成脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/render_cuda_graph_table.py)

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=graph \
  -o "$run/mixed-graph" python -m "$study.bench_decode" --workload mixed --graph --profile
```

这里将 cuda-graph-trace 设置为 graph，会使 graph 里的 kernel node 被忽略。 

如果长输入下总吞吐的提升变小，先看 prefill 是否占了更多时间。若差异发生在 decode，再对照相同实际 batch 的 Graph 区间、图外输入拷贝和 LMHead。

想要具体确认 Cuda Graph 的收益来自于哪里，可以观察以下命令输出，可以发现 Kernel 执行时间本身没有太大变化，但 cuLaunchKernel 减少了非常多。

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none   --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node   -o "$run/b4-short-graph-node-trace" python -m "$study.bench_decode" --workload b4-short --graph --profile
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none   --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node   -o "$run/b4-short-eager-node-trace" python -m "$study.bench_decode" --workload b4-short  --profile
for mode in eager graph; do
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$run/b4-short-$mode-node-trace.nsys-rep"
done
```

## 2. W8A16 的收益怎样随 batch 变化

W8A16 用 8 位整数存储 LMHead 权重，输入激活和输出 logits 使用 BF16。在单卡 BF16 模型里，`--lm-head-backend w8a16` 启用这条 Decode 路径，各个实际 batch 共用 `lm_head_w8a16_kernel`。Prefill 使用 BF16 LMHead。直接调用 Python API 时，可以传 `LLM(..., lm_head_backend="w8a16")`。 [后端分支](../nanovllm/layers/embed_head.py#L59) · [W8A16 kernel](../nanovllm/layers/w8a16_lm_head.py#L21)

### 测引擎的 Decode

先固定 eager 模式，比较同一负载的 BF16 和 W8A16。要测 Graph 模式，两种后端都加 `--graph`，结果文件名也改用 `-graph.json` 后缀。

```bash
lm_head_run="$run/lm-head"
mkdir -p "$lm_head_run"
```

```bash
for batch in 1 4 8 16 32; do
  workload=b$batch-short
  for backend in bf16 w8a16; do
    python -m "$study.bench_decode" --workload "$workload" --lm-head-backend "$backend" \
      > "$lm_head_run/$workload-$backend-eager.json"
  done
done
```

```bash
for batch in 1 4 8 16 32; do
  workload=b$batch-short
  for backend in bf16 w8a16; do
    python -m "$study.bench_decode" --workload "$workload" --lm-head-backend "$backend" --graph \
      > "$lm_head_run/$workload-$backend-graph.json"
  done
done
```

先读 `decode_by_batch`，确认两路的实际 batch 相同，并查看 `lm_head_path`。再比较 `decode_p50_ms` 和 `decode_tok_s`。换成 `output_tok_s` 就能看到算上 Prefill 的整轮收益。`w8a16_weight_mib` 和 `kv_blocks` 用来观察压缩权重及 scale 的额外显存对 KV 容量的影响。

用系统 Python 把整模型报告汇总成表格。脚本按同一负载和 Graph 设置配对 BF16 与 W8A16，写出 `lm_head_summary.png`。省略 `--input-dir` 时读取 `results/runs/lm-head`。 [表格生成脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/render_lm_head_table.py)

```bash
/usr/bin/python3 -m "$study.render_lm_head_table" --input-dir "$lm_head_run"
```

### 单独计时 LMHead

微基准使用引擎里的同一份投影实现。每个 batch 的两路共用一个 GPU hidden 张量，用 CUDA Events 测单次投影耗时。`speedup` 是 `bf16_us / w8a16_us`。默认比较脚本预设的所有 batch，用 `--batch` 指定其中一档或其它大小。 [单算子脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/bench_lm_head.py)

```bash
python -m "$study.bench_lm_head" > "$lm_head_run/projection.json"
python -m "$study.bench_lm_head" --batch 32
python -m "$study.bench_lm_head" --batch 32 --lm-head-backend w8a16
```

用系统 Python 将投影结果渲染为同目录的 `projection_summary.png`。 [投影表格脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/render_projection_table.py)

```bash
/usr/bin/python3 -m "$study.render_projection_table" --input "$lm_head_run/projection.json"
```

需要解释结果时，用 NCU 采 batch=1 和 batch=8 的两种投影。对比 Duration、DRAM 读取字节数、DRAM 吞吐和 SM 吞吐。每个 W8A16 program 负责一块词表行和一块 hidden 行。同一块权重供这批 hidden 共用，不同词表块的 program 会读取同一批 hidden。batch tile 至少有 16 行，实际 batch 为 1、4、8 时都用掩码填充到 16 行。 [NVIDIA 矩阵乘法指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

```bash
metrics=dram__bytes_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,sm__inst_executed_pipe_tensor.sum

for batch in 4 32 64; do
  for backend in bf16 w8a16; do
    ncu -f --profile-from-start off --nvtx --nvtx-include 'lm_head/'  \
      --launch-count 1 --import-source yes  \
      --section SpeedOfLight --section SourceCounters \
      --section Occupancy --section SchedulerStats --section WarpStateStats --section ComputeWorkloadAnalysis \
      --section MemoryWorkloadAnalysis --metrics "$metrics" \
      -o "$lm_head_run/head-b$batch-$backend" \
      python -m "$study.bench_lm_head" --batch "$batch" --profile "$backend"
  done
done

ncu --import "$lm_head_run/head-b1-w8a16.ncu-rep"
```

W8A16 kernel 在加载后转换权重，每个输出只在归约结束后乘一次 scale。用 NCU 的 Source 页定位转换和乘法指令，用读字节和 Duration 判断省带宽后的净收益。指令可以与访存重叠，Duration 体现整个 kernel 的成本。

## 3. 让两种后端各自生成

用同一条 prompt、seed 和温度运行两次，每次只处理一条请求。BF16 和 W8A16 都把自己采出的 token 送回下一步，遇到 EOS 就停，最多生成 192 个 token。再换一组种子，观察分叉是否稳定出现。 [生成对照脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/eval_generation.py)

```bash
for seed in 0 1; do
  for backend in bf16 w8a16; do
    python -m "$study.eval_generation" --lm-head-backend "$backend" --seed "$seed" \
      > "$lm_head_run/generation-$backend-$seed.json"
  done
  python -m "$study.eval_generation" --compare \
    "$lm_head_run/generation-bf16-$seed.json" "$lm_head_run/generation-w8a16-$seed.json" \
    > "$lm_head_run/quality-$seed.json"
done
```

看每条输出的公共前缀长度和首次分叉位置，衡量两路生成对量化的敏感度。三道短题按期望答案计数，三条长文本并排读，核对事实和指令遵循。把这里的回答质量和[同一 hidden 的 Top-1、Top-5 与 KL](Tutorial-Advanced.md#3-比较同一-hidden-的-logits)并列记录，就有了算子和完整生成两个层面的证据。

### 用 GSM8K 对比答题准确率

沿用 vLLM LLM Compressor 示例的 GSM8K 5-shot 设置，取测试集前 250 题。两路使用同一个模型和相同的 5 个训练集示例，按 `Question`、`Answer` 格式拼接提示。每题各生成一次，每步取 logits 最大的 token，最多生成 256 个 token。`--fewshot-seed` 只决定 5 道示例题的选择。 [vLLM 评估示例](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w8a8_int8/#4-evaluate-accuracy) · [GSM8K 任务配置](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.3/lm_eval/tasks/gsm8k/gsm8k.yaml)

在项目根目录激活 `.venv`，下载 GSM8K 的训练集和测试集。

```bash
study=scripts.tutorial_cuda_graph_and_lm_head_quantization
gsm8k_run="${lm_head_run:-results/runs/lm-head}/gsm8k"
gsm8k_data="$gsm8k_run/data"
mkdir -p "$gsm8k_data"
data_url=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
curl -fsSL --retry 2 "$data_url/train.jsonl" -o "$gsm8k_data/train.jsonl"
curl -fsSL --retry 2 "$data_url/test.jsonl" -o "$gsm8k_data/test.jsonl"
```

评估用单卡 eager 模式逐题运行，两路只切换 LMHead 后端。想先试跑，把两路的 `--limit 250` 都换成 `--limit 4`。使用其他本地权重时，两路传入相同的 `--model`。 [评估脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/eval_gsm8k.py)

```bash
for backend in bf16 w8a16; do
  python -m "$study.eval_gsm8k" --data-dir "$gsm8k_data" --lm-head-backend "$backend" \
    --num-fewshot 5 --fewshot-seed 0 --limit 250 --output "$gsm8k_run/gsm8k-$backend.json"
done
```

每份 JSON 保存逐题生成文本、提取的答案、逐题匹配结果，以及两种规则的答对题数和准确率。

| 指标 | 含义 |
| --- | --- |
| `strict-match` | 从 `#### 42` 这样的答案标记中提取数字，再与标准答案精确匹配 |
| `flexible-extract` | 从回答中提取最后一个匹配的数字，再与标准答案精确匹配 |
| 准确率差（pp） | W8A16 准确率减去 BF16 准确率，单位是百分点 |

用已安装 Pillow 的系统 Python 渲染。脚本按同一模型、few-shot 设置和题目顺序核对两份报告，输出 `$gsm8k_run/gsm8k_summary.png`。想知道哪些题发生了变化，可以对照两份 JSON 中相同 `index` 的 `exact_match` 和 `text`。 [渲染脚本](../scripts/tutorial_cuda_graph_and_lm_head_quantization/render_gsm8k_table.py)

```bash
/usr/bin/python3 -m "$study.render_gsm8k_table" --input-dir "$gsm8k_run"
```
