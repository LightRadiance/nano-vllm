# Nano-vLLM 单卡 Decode LMHead 优化进阶教程

在 Qwen3-0.6B 上为 **batch=1 的 decode** 实现一个可选的 INT8 权重 LMHead。用 Triton 在同一个 kernel 内读取 INT8 权重、转换、归约并写出 BF16 logits。最后交付一个有基准数据、正确性测试和启用条件的推理优化项目。

| 阶段 | 产物 |
| --- | --- |
| 建立基准 | 可重复的 benchmark 和逐步耗时 JSON |
| 验证瓶颈 | PyTorch 形状证据、Nsight Systems 时间线、Nsight Compute 计数器 |
| 实现并接入 | Triton kernel、权重预处理、后端开关和 BF16 回退 |
| 验证与交付 | 正确性测试、质量数据、eager 与 CUDA Graph 对照、结果报告 |

## 1. 从已有的 LMHead 报告提出假设

你已有的 RTX 3060 Laptop GPU 单卡、batch=1、eager 报告里，LMHead 的 `gemv2T_kernel_val` 约 **0.96 ms**，decode step 中位数约 **16.04 ms**，Nsight Compute 记录到 **96.43% 的 DRAM Throughput**。这个项目检验一个假设，即减少每步读取的权重字节数可以缩短投影耗时。复查时分别打开 `eager.nsys-rep` 和 `gemv_head_decode.ncu-rep`。

Qwen3-0.6B 的输出词表为 151,936，hidden size 为 1,024。一次 batch=1 的 BF16 投影读取整张权重，权重本身约 **296.75 MiB**。INT8 权重约 **148.38 MiB**，每行一个 FP32 scale 另占约 **0.58 MiB**。这些是张量大小，实际 DRAM 读取量用计数器测。按这份时间线，LMHead 约占 decode step 的 6%，即使投影耗时减半，整步的预期降幅也只有约 3%。实验报告分别记录 **DRAM 读取量、LMHead 耗时和整步耗时**。

沿代码确认边界。模型主体完成后，`compute_logits()` 调用 `ParallelLMHead`，得到 logits 后才做采样。现有 CUDA Graph 捕获的是模型主体，LMHead 在 replay 之后调用，所以两种执行模式都可以使用同一套 LMHead 后端。 [LMHead](../nanovllm/layers/embed_head.py#L46) · [Qwen3 投影入口](../nanovllm/models/qwen3.py#L212) · [ModelRunner](../nanovllm/engine/model_runner.py#L198)

## 2. 建立可复现的基准

在项目根目录使用 [基础教程](Tutorial.md) 的 Python 环境和本地 Qwen3-0.6B 权重。记录 Git commit、模型权重版本、GPU、驱动、PyTorch、CUDA、Triton 和 profiler 版本。固定随机种子、KV Cache 配置和输入长度，顺序运行实验。

- **主负载**用 `batch=1`、输入 128 token、输出 64 token。关闭 EOS 提前停止，每轮有一次 prefill 和 63 次 decode。
- **覆盖负载**用 batch `1 / 4 / 8`、输入 `128 / 512` token。输入长度和总 token 数保证整批正常落入一个 prefill step。
- **主指标**是 decode 每步耗时的 p50 和 p95。另报 decode token/s、引擎输出 token/s 和首 token 耗时。首 token 耗时从入队前量到第一个 prefill step 返回，输入已经是 token IDs，适用范围是本离线引擎。
- **复测口径**每个进程先跑两轮同形状的预热，再记录十轮。关键 A/B 至少交替跑三个独立进程，保留每个进程的数据。

用 [bench_decode.py](../scripts/bench_decode.py) 建立 BF16 基线。完成 INT8 路径接入后，传 `--lm-head-backend int8` 复测同一负载。

```bash
source .venv/bin/activate
mkdir -p results/runs
lmhead_runs=$(mktemp -d "$PWD/results/runs/lmhead.XXXXXX")
python -m scripts.bench_decode > "$lmhead_runs/bf16-eager-b1-p128.json"
```

在这里，`LLM.step()` 返回正数表示 prefill 调度的输入 token 数，负数表示本轮 decode 的序列数。Rank 0 取回采样结果时使用 `.tolist()`，因此这条路径的 step 墙钟时间包含 GPU 完成采样所需的等待。decode token/s 使用完整 decode 窗口，输出 token/s 使用从入队到完成的窗口。每轮换一批确定性的 prompt，控制重复 prompt 带来的前缀缓存影响。 [step 返回值](../nanovllm/engine/llm_engine.py#L49) · [采样与结果回传](../nanovllm/engine/model_runner.py#L216)

## 3. 采集能复查的热点证据

[采集脚本](../scripts/profile_inference.py#L70) 在预热后为 LMHead 加上 `lm_head` 标记。PyTorch 模式使用 `record_function`，Nsight 模式使用 NVTX。在单卡 decode 分支内，这个范围对应词表投影。

分别采集三份报告。PyTorch trace 检查 `aten::mm` 形状 `[1, 1024] × [1024, 151936]`，Systems 在 GPU 时间线上确认 `decode → lm_head`，Compute 在同一个范围内取一次 launch。以后换 kernel 名或 batch 时，仍可用这个范围锁定调用位置。 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [Nsight Systems NVTX 标记](https://docs.nvidia.com/nsight-systems/UserGuide/#marking-and-labeling-regions) · [Nsight Compute NVTX 过滤](https://docs.nvidia.com/nsight-compute/NsightComputeCli/#nvtx-filtering)

```bash
python -m scripts.profile_inference --mode torch --trace "$lmhead_runs/bf16-torch.json"

nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$lmhead_runs/bf16-eager" python -m scripts.profile_inference --mode cuda

ncu --profile-from-start off --nvtx --nvtx-include 'decode/lm_head' \
  --launch-count 1 --section LaunchStats --section SpeedOfLight \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum \
  -o "$lmhead_runs/bf16-head" python -m scripts.profile_inference --mode cuda

ncu --import "$lmhead_runs/bf16-head.ncu-rep" --page raw --print-units base |
  rg 'dram__bytes_(read|write)\.sum|gpu__time_duration\.sum'
```

记录同一 launch 的 DRAM 读写字节数、DRAM 吞吐占峰值比例、SM 吞吐和 GPU duration。上面的硬件计数器适用于这次的 GA106。换卡后可以用 `ncu --query-metrics` 查询。GPU 计数器用于解释访存机制，最终延迟与吞吐统一用无 profiler 基准比较，避免把 replay、时钟与缓存设置混进 A/B。 [Nsight Compute 指标与回放](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 4. 实现独立的 INT8 GEMV

每个词表行算一个对称量化 scale，`s = max(abs(w)) / 127`，再把 `round(w / s)` 限幅到 `[-127, 127]`。在线计算时，一个 Triton program 负责几行词表，读入一段连续的 INT8 权重与向量 `x`，用 FP32 做乘加归约，然后乘 scale 写出 logits。权重转换发生在 kernel 内，显存中没有逐步生成的反量化矩阵。

[INT8 GEMV 实现](../nanovllm/layers/int8_lm_head.py) 接收一行连续的 CUDA hidden states、行优先的 INT8 权重和每行一个 FP32 scale。

[单元测试](../tests/test_int8_lm_head.py) 用小矩阵覆盖全零权重行、词表尾块和 hidden 尾块。参考计算和 kernel 共用 `packed` 与 `scales`，用来单独检查索引、掩码和归约。 [Triton 掩码加载](https://triton-lang.org/main/python-api/generated/triton.language.load.html) · [Triton 归约](https://triton-lang.org/main/python-api/generated/triton.language.sum.html)

```bash
python -m unittest discover -s tests -p 'test_int8_lm_head.py'
```

### 用 CUDA Events 比较四组配置

在项目根目录运行 [bench_lm_head.py](../scripts/bench_lm_head.py)。脚本从本地 checkpoint 读取实际的 BF16 权重，预先打包出 INT8 权重和 scale。五组调用共用一个固定种子的 BF16 hidden 向量 `[1, 1024]`，权重与输入都在 GPU 上就绪后再预热和计时。

```bash
source .venv/bin/activate
mkdir -p results/runs
lmhead_micro=$(mktemp -d "$PWD/results/runs/lmhead-micro.XXXXXX")
python -m scripts.bench_lm_head | tee "$lmhead_micro/timings.txt"
```

每组先启动 20 次。每个计时窗口在当前 CUDA stream 记录 start，连续调用 50 次，再记录 end。等待 `end.synchronize()` 后，把 `start.elapsed_time(end)` 的毫秒数乘 1000 并除以 50，得到这一窗口的平均 μs/call。表里的 median、min、max 来自七个窗口。脚本交替改变各组的测量顺序，最后用 `BF16 median / INT8 median` 计算加速比。 [CUDA Event 计时](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)

| `block_rows` | `num_warps` | 预期 Grid Size | 预期 Block Size |
| --- | --- | --- | --- |
| 4 | 4 | 37,984 | 128 |
| 8 | 4 | 18,992 | 128 |
| 8 | 8 | 18,992 | 256 |
| 16 | 8 | 9,496 | 256 |

这里的 Grid Size 是 `ceil(151936 / block_rows)`，Block Size 是 `num_warps × 32`。比较 `(8, 4)` 和 `(8, 8)` 可以固定每个 block 处理的词表行数，只改变协作线程数。比较 `(8, 8)` 和 `(16, 8)` 则固定线程数，只改变每个 block 的工作量。

### 给 BF16 和候选配置各采一次 NCU

脚本的 `--profile` 模式在预热之后开启 CUDA profiler，并在 `lm_head` NVTX 范围内只调用一次投影。先采 BF16 和下面两组同 Grid 的配置，再按计时结果给其余候选换参数复采。

```bash
profile_lmhead() {
  local name=$1
  shift
  local dram=dram__bytes_read.sum,dram__bytes_write.sum
  local sectors=l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
  ncu --profile-from-start off --nvtx --nvtx-include 'lm_head/' \
    --launch-count 1 --section LaunchStats --section Occupancy --section SpeedOfLight \
    --metrics "$dram,$sectors" -o "$lmhead_micro/$name" \
    python -m scripts.bench_lm_head "$@"
}

profile_lmhead bf16 --profile bf16
profile_lmhead int8-r8-w4 --profile int8 --block-rows 8 --num-warps 4
profile_lmhead int8-r8-w8 --profile int8 --block-rows 8 --num-warps 8

ncu --import "$lmhead_micro/int8-r8-w4.ncu-rep" --page raw --print-units base |
  rg 'gpu__time_duration\.sum|dram__bytes_(read|write)\.sum|launch__registers_per_thread\s|launch__occupancy_limit_registers|mem_local_op_(ld|st)\.sum'
```

- 先核对 Grid 和 Block，再记录 `dram__bytes_read.sum` 和 `gpu__time_duration.sum`。两者相除，**byte/ns 的数值就是 GB/s**，表示实际 DRAM 读带宽。要算读写合计带宽，把写入字节数也加到分子。如果读流量和读带宽都下降，先用这两个数解释为什么耗时降得比字节数少。
- 如果较慢的一组用更多寄存器，去 **Occupancy** 看 **Block Limit Registers** 和可驻留 block 数。对比两份报告的 local load/store sectors。如果较慢的配置出现额外 local 访问，寄存器溢出是值得验证的假设。
- 用无 profiler 的 median 选出最快且差距可复现的配置。把该配置的参数带回小矩阵测试，再接入第 5 节的 decode 路径。 [Nsight Compute 指标与回放](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [Local memory 指标](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

## 5. 接到 Nano-vLLM 的 decode 路径

1. [Config](../nanovllm/config.py#L19) 接收 `lm_head_backend`，默认值为 `bf16`。
2. [ModelRunner](../nanovllm/engine/model_runner.py#L31) 在权重加载后、预热与 KV Cache 分配前启用 INT8。[ParallelLMHead](../nanovllm/layers/embed_head.py#L59) 在单卡且 LMHead 权重为 BF16 时打包一次，将 INT8 权重和 scale 注册为非持久化 buffer。
3. [LMHead 的 forward](../nanovllm/layers/embed_head.py#L63) 在 decode、输入为同设备上的连续单行 BF16 CUDA tensor 时使用已打包的 INT8 权重。prefill 和批量 decode 使用原投影。

基准和采集脚本都可用 `--lm-head-backend int8` 启用这条路径。 [PyTorch Module buffer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_buffer)

Qwen3-0.6B 的 LMHead 和输入 embedding 共享 BF16 权重。原始权重继续服务 embedding 和回退分支，INT8 方案会新增约 **149 MiB 常驻 buffer**。报告里同时记录 buffer 字节数和 KV Cache block 数。引擎按显存余量预分配 KV Cache，INT8 的成本也可能表现为 block 数下降。 [共享权重](../nanovllm/models/qwen3.py#L201) · [KV Cache 分配](../nanovllm/engine/model_runner.py#L105)

## 6. 验证数值、质量和性能

**执行路径。** 跑 `batch=1` 的 eager 和 graph，用 Systems 确认每个 decode step 的 `lm_head` 范围命中 `lm_head_int8_kernel`。同一请求的 prefill 应命中 cuBLAS 路径。再用 `batch=4` 和 `batch=8` 检查回退，在相同 hidden 上比较 BF16 logits。给这些分支各加一个回归用例，并通过 `LLM.generate()` 校对完成序列数、输出 token 数和 EOS 提前结束。

**量化质量。** [评估脚本](../scripts/eval_lm_head_quality.py) 从 32 条固定中英文 prompt 的 BF16 生成过程收集 decode hidden。对每条 hidden 分别计算 BF16 和 INT8 logits，再统计 Top-1 一致率、Top-5 平均重合率和 KL p95。两份 logits 先转 FP32，再按同一个 temperature 计算 log softmax。单步 KL 用 `F.kl_div(log_q, log_p, reduction="sum", log_target=True)`，其中 `p` 是 BF16 分布。当前门槛是至少 256 个样本、Top-1 至少 95% 和 KL p95 至多 0.01。 [已有评估结果](../results/lm_head_quality.json) · [PyTorch KL divergence](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html)

```bash
python -m scripts.eval_lm_head_quality --output "$lmhead_runs/lm_head_quality.json"
```

**性能对照。** 先复采第 3 节的报告。给每个脚本命令加 `--lm-head-backend int8` 并换输出名。核对两版的 DRAM bytes 和投影耗时，再对主负载跑四组无 profiler 基准。

| 对照 | 要回答的问题 |
| --- | --- |
| BF16 eager → INT8 eager | 单独替换 LMHead 后，decode 变快多少 |
| BF16 graph → INT8 graph | 在已有 CUDA Graph 的情况下，LMHead 优化还能贡献多少 |
| BF16 eager → BF16 graph | 现有 Graph 路径带来的收益，用来区分两种优化 |
| BF16 → INT8，batch=4 或 8 | 回退负载的延迟、吞吐及 KV Cache 容量是否满足预期 |

跑三轮配对采集，每一轮交换两种后端的先后顺序。然后按第 2 节的负载矩阵补齐输入长度和 batch。使用同一模型、随机种子和配置比较每次进程的统计值。

```bash
for run in 1 2 3; do
  backends=(bf16 int8)
  if (( run % 2 == 0 )); then backends=(int8 bf16); fi
  for backend in "${backends[@]}"; do
    python -m scripts.bench_decode --lm-head-backend "$backend" \
      > "$lmhead_runs/$backend-eager-b1-p128-run$run.json"
    python -m scripts.bench_decode --lm-head-backend "$backend" --graph \
      > "$lmhead_runs/$backend-graph-b1-p128-run$run.json"
  done
done
```

结果表写清场景、LMHead μs（Systems）、DRAM 读 MiB（Compute）、decode p50/p95 ms、decode token/s、首 token ms 和 KV Cache blocks。延迟降幅用 `(BF16 - INT8) / BF16`，吞吐增幅用 `(INT8 - BF16) / BF16`。先看独立运行之间的波动，再判断差值。项目的启用条件是数值测试通过、量化质量过线、主负载改善超过测量波动、回退负载的 p95 与容量符合你的使用预算。

## 7. 整理交付物和简历表述

交付一份实现、测试、基准和复现说明。报告选一张带 LMHead 标记的前后对照时间线、一张 workload 结果表、一段解释。解释里回答三件事。

- 原算子为什么选这个优化方向，权重读取量减少了多少。
- 算子的改善传到整步后剩下多少，和 LMHead 在临界路径上的占比是否一致。
- 为了这点收益付出了多少常驻显存和量化误差，在哪些负载下启用。

**简历模板**

> 在 Nano-vLLM 中实现单卡、batch=1 decode 的 Triton INT8 LMHead，支持按条件启用与 BF16 回退。用 Nsight Systems 和 Nsight Compute 定位访存热点并建立对照基准。在 Qwen3-0.6B 和 [GPU] 上，LMHead 耗时从 [A] μs 降至 [B] μs，decode p50 从 [C] ms 降至 [D] ms，固定 hidden 样本的 top-1 一致率为 [E]%。

按实测填写项目规模、数字和条件。如果改善只在算子级可重复，就写算子延迟与 DRAM 读流量，并在报告中量化整步占比与额外显存。
