# 用 Nano-vLLM 学推理性能分析

用同一批请求练三遍。**Nsight Systems 找时间花在哪一段，PyTorch Profiler 把那段时间对应到算子，Nsight Compute 解释某个 GPU kernel 为什么慢。** 最后开关一次 CUDA Graph，用实测结果检验你的判断。

## 0. 跑一个小基线

[练习脚本](../scripts/tutorial/profile_inference.py)默认使用单卡和 Qwen3-0.6B，固定 **1 条请求、128 个输入 token、16 个输出 token**。脚本先跑一批同形状的请求预热，再采集一次 prefill 和 15 次 decode。

在项目根目录运行以下命令。

```bash
source .venv/bin/activate
mkdir -p results/runs
out=$(mktemp -d "$PWD/results/runs/basics.XXXXXX")

python -m scripts.tutorial.profile_inference
```

记下 `Prefill` 耗时、`Decode` 平均每步耗时和输出 `tok/s`。模型默认位于 `~/huggingface/Qwen3-0.6B`，可以用 `--model` 指定本地路径。

## 1. Nsight Systems · 找到 GPU 在忙什么、在等什么

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -o "$out/eager" \
  python -m scripts.tutorial.profile_inference --mode cuda

nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$out/eager.nsys-rep"
```

用 Nsight Systems 打开 `eager.nsys-rep`，在 NVTX 轨道找到 `prefill` 和重复出现的 `decode`。放大一个 decode step，对齐 **CPU 上的 CUDA API** 和 **GPU 上的 kernel、内存拷贝**。先判断这一轮主要是少数 kernel 占时，还是许多短 kernel 之间有可见空档。终端里的 `Total Time` 和 `Instances` 可以帮你挑出值得细看的 kernel。 [Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/)

回到源码，对照 `prepare_decode()` 里的 HtoD 拷贝，以及 `run()` 末尾的 `.tolist()`。如果看到 CPU 在同步处停留，沿时间轴看看它在等哪段 GPU 工作。 [prepare_decode](../nanovllm/engine/model_runner.py#L174) · [run](../nanovllm/engine/model_runner.py#L216)

## 2. PyTorch Profiler · 把时间对应到算子

```bash
python -m scripts.tutorial.profile_inference --mode torch --trace "$out/torch.json"
```

终端会分别打印按 **Self CPU** 和 **Self Device** 耗时排序的算子表。用 Perfetto 打开 `torch.json`，定位一个 `decode`，选一个排在前面的算子，查看它的输入形状和关联的 GPU kernel。可以从 `aten::copy_` 或 `aten::linear` 找起，以你的报告为准。练习目标是把第 1 步看到的一段活动，追到具体算子或源码调用。 [PyTorch Profiler 文档](https://docs.pytorch.org/docs/stable/profiler.html) · [Perfetto](https://ui.perfetto.dev/)

## 3. Nsight Compute · 解释一个 kernel 的表现

先挑一个源码里容易认的目标，也就是写入 KV Cache 的 Triton kernel。下面只采集 decode 阶段第一次匹配的 launch。 [store_kvcache_kernel](../nanovllm/layers/attention.py#L11)

```bash
ncu --profile-from-start off --nvtx --nvtx-include 'decode/' \
  --kernel-name 'regex:store_kvcache_kernel' --launch-count 1 \
  --section LaunchStats --section SpeedOfLight \
  -o "$out/kv-decode" python -m scripts.tutorial.profile_inference --mode cuda

ncu --import "$out/kv-decode.ncu-rep"
```

先看 **Grid Size**，再看 **Compute Throughput** 和 **DRAM Throughput**。把 `decode/` 改成 `prefill/`，换个报告名再跑一次。源码按 `store_kvcache_kernel[(N,)]` 启动，每个 program 处理一个 token，所以默认负载下应看到 **decode 的 Grid Size 为 1，prefill 为 128**。如果吞吐指标都低、grid 又很小，可以把「并行工作量太少」作为假设，再用 `--batch 8` 验证。练熟后，把正则换成第 1 步找到的实际热点。 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) · [指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 4. 做一次单变量对照

把第 1 步的报告名改成 `"$out/graph"`，在脚本参数末尾加 `--graph`，重新采集。对比相同位置的 decode step，观察 CPU launch 序列和 GPU 空档有什么变化。这个项目在 decode 中 replay 模型主体，logits 计算和采样仍可在图外观察。 [CUDA Graph 执行路径](../nanovllm/engine/model_runner.py#L198)

最后分别在无 profiler 的情况下跑 `python -m scripts.tutorial.profile_inference` 和 `python -m scripts.tutorial.profile_inference --graph`，各跑三次，比较 `Decode ms/step` 的中位数。用 trace 解释变化，用基线量化收益。

练习脚本已用项目的真实调度器和模拟模型验证步数、输出 token 计数与 PyTorch trace 标签。GPU 报告需要在可用的 NVIDIA GPU 上采集。
