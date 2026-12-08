"""Measure decode with fixed batches and staggered request arrivals."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import torch
from torch.cuda import profiler as cuda_profiler

from nanovllm import LLM, SamplingParams
from nanovllm.config import LM_HEAD_BACKENDS, normalize_lm_head_backend


@dataclass(frozen=True)
class Request:
    input_tokens: int
    output_tokens: int
    after_decode_steps: int = 0


WORKLOADS = {
    "b1-short": (Request(128, 16),),
    "b1-long": (Request(1024, 16),),
    "b3-short": (Request(128, 16),) * 3,
    "b4-short": (Request(128, 16),) * 4,
    "b4-long": (Request(1024, 16),) * 4, 
    "b8-short": (Request(128, 16),) * 8,
    "b8-long": (Request(1024, 16),) * 8, 
    "b16-short": (Request(128, 16),) * 16,
    "b16-long": (Request(1024, 16),) * 16, 
    "b24-short": (Request(128, 16),) * 24,
    "b32-short": (Request(128, 16),) * 32,
    "b40-short": (Request(128, 16),) * 40,
    "b48-short": (Request(128, 16),) * 48,
    "b56-short": (Request(128, 16),) * 56,
    "b64-short": (Request(128, 16),) * 64,
    "b128-short": (Request(128, 16),) * 128,
    "b256-short": (Request(128, 16),) * 256,
    "b512-short": (Request(128, 16),) * 512,
    "mixed": (
        Request(128, 12), Request(512, 24), Request(256, 32),
        Request(128, 16, 4), Request(256, 24, 4),
    ),
}


def measure(llm, workload, seed):
    rng = Random(seed)
    torch.manual_seed(seed)
    vocab = min(10000, llm.model_runner.config.hf_config.vocab_size)
    waiting = deque(
        (
            request.after_decode_steps,
            [rng.randrange(vocab) for _ in range(request.input_tokens)],
            SamplingParams(temperature=0.6, max_tokens=request.output_tokens, ignore_eos=True),
        )
        for request in workload
    )
    completed = []
    prefill_ms = []
    decode = []
    torch.cuda.synchronize()
    start = perf_counter_ns()
    while waiting or not llm.is_finished():
        while waiting and waiting[0][0] <= len(decode):
            _, prompt, sampling = waiting.popleft()
            llm.add_request(prompt, sampling)
        if llm.is_finished():
            raise RuntimeError("No active request can advance to the next arrival")
        start_step = perf_counter_ns()
        outputs, scheduled = llm.step()
        step_ms = (perf_counter_ns() - start_step) / 1e6
        if scheduled < 0:
            decode.append({"batch": -scheduled, "ms": step_ms})
        else:
            prefill_ms.append(step_ms)
        completed.extend(len(tokens) for _, tokens in outputs)

    elapsed_s = (perf_counter_ns() - start) / 1e9
    if sorted(completed) != sorted(request.output_tokens for request in workload):
        raise RuntimeError("Generation completed with unexpected output lengths")
    return {
        "prefill_ms": prefill_ms,
        "decode": decode,
        "output_tok_s": sum(completed) / elapsed_s,
    }


def capture(llm, workload, seed):
    runner = llm.model_runner
    original = runner.run_model

    def marked(input_ids, positions, is_prefill):
        if is_prefill:
            label = "prefill"
        else:
            batch = input_ids.size(0)
            suffix = "eager"
            if not runner.enforce_eager:
                bucket = next(b for b in runner.graph_bs if b >= batch)
                suffix = f"g{bucket}"
            label = f"decode_b{batch}_{suffix}"
        with torch.cuda.nvtx.range(label):
            return original(input_ids, positions, is_prefill)

    runner.run_model = marked
    try:
        with cuda_profiler.profile():
            return measure(llm, workload, seed)
    finally:
        runner.run_model = original


def p95(values):
    return quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--workload", choices=WORKLOADS, default="b1-short")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument(
        "--lm-head-backend", type=normalize_lm_head_backend, choices=LM_HEAD_BACKENDS, default="bf16",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--profile", action="store_true", help="Capture one run under Nsight Systems")
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("--warmup and --repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    model = args.model.expanduser()
    start_init = perf_counter_ns()
    llm = LLM(
        str(model), enforce_eager=not args.graph, tensor_parallel_size=1,
        max_num_seqs=64, max_model_len=2048, max_num_batched_tokens=2048,
        gpu_memory_utilization=0.8, lm_head_backend=args.lm_head_backend,
    )
    torch.cuda.synchronize()
    init_ms = (perf_counter_ns() - start_init) / 1e6
    runner = llm.model_runner
    head = runner.model.lm_head
    if args.lm_head_backend == "w8a16" and head.w8a16_weight is None:
        parser.error("This model cannot enable the W8A16 LMHead")
    config = runner.config
    workload = WORKLOADS[args.workload]
    block_size = config.kvcache_block_size
    required_blocks = sum(
        (request.input_tokens + request.output_tokens + block_size - 1) // block_size
        for request in workload
    )
    if config.num_kvcache_blocks < required_blocks:
        parser.error(f"{args.workload} requires at least {required_blocks} KV blocks")

    for seed in range(args.warmup):
        measure(llm, workload, seed)
    if args.profile:
        trials = [capture(llm, workload, args.warmup)]
    else:
        trials = [measure(llm, workload, seed) for seed in range(args.warmup, args.warmup + args.repeats)]

    times_by_batch = defaultdict(list)
    for trial in trials:
        for step in trial["decode"]:
            times_by_batch[step["batch"]].append(step["ms"])
    step_times = [ms for times in times_by_batch.values() for ms in times]
    decode_tokens = sum(batch * len(times) for batch, times in times_by_batch.items())
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "model": model.name,
        "workload": args.workload,
        "graph": args.graph,
        "profiled": args.profile,
        "lm_head_backend": args.lm_head_backend,
        "trials": trials,
        "init_ms": init_ms,
        "kv_blocks": config.num_kvcache_blocks,
        "w8a16_weight_mib": sum(
            buffer.nbytes for buffer in (head.w8a16_weight, head.w8a16_scale) if buffer is not None
        ) / 2**20,
        "prefill_total_p50_ms": median(sum(trial["prefill_ms"]) for trial in trials),
        "decode_p50_ms": median(step_times),
        "decode_p95_ms": p95(step_times),
        "decode_tok_s": decode_tokens * 1000 / sum(step_times),
        "output_tok_s": median(trial["output_tok_s"] for trial in trials),
        "decode_by_batch": {
            batch: {
                "steps": len(times),
                "p50_ms": median(times),
                "p95_ms": p95(times),
                "graph_bucket": next(b for b in runner.graph_bs if b >= batch) if args.graph else None,
                "lm_head_path": "w8a16" if head.w8a16_weight is not None else "bf16",
            }
            for batch, times in sorted(times_by_batch.items())
        },
    }, indent=2))


if __name__ == "__main__":
    main()
