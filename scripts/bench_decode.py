import argparse
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.config import Config


def measure(llm, prompts, sampling):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    for prompt in prompts:
        llm.add_request(prompt, sampling)
    completed, prefill_tokens = llm.step()
    first = perf_counter_ns()
    assert prefill_tokens == sum(map(len, prompts))

    step_ms = []
    decode_tokens = 0
    while not llm.is_finished():
        step_start = perf_counter_ns()
        outputs, scheduled = llm.step()
        step_ms.append((perf_counter_ns() - step_start) / 1e6)
        assert scheduled == -len(prompts)
        decode_tokens -= scheduled
        completed.extend(outputs)
    end = perf_counter_ns()

    output_tokens = sum(len(tokens) for _, tokens in completed)
    assert len(completed) == len(prompts)
    assert output_tokens == len(prompts) * sampling.max_tokens
    assert len(step_ms) == sampling.max_tokens - 1
    return {
        "ttft_ms": (first - start) / 1e6,
        "decode_step_ms": step_ms,
        "decode_tokens": decode_tokens,
        "output_tokens": output_tokens,
        "decode_tok_s": decode_tokens * 1e9 / (end - first),
        "output_tok_s": output_tokens * 1e9 / (end - start),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--batch", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument("--prompt-len", type=int, choices=(128, 512), default=128)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--lm-head-backend", choices=("bf16", "int8"), default="bf16")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.lm_head_backend == "int8" and "lm_head_backend" not in Config.__dataclass_fields__:
        parser.error("Wire up the INT8 backend before benchmarking it")

    llm = LLM(
        str(args.model.expanduser()), enforce_eager=not args.graph,
        tensor_parallel_size=1, max_num_seqs=8,
        max_model_len=1024, max_num_batched_tokens=4096,
        lm_head_backend=args.lm_head_backend,
    )
    head = llm.model_runner.model.lm_head
    buffers = [getattr(head, name, None) for name in ("int8_weight", "int8_scale")]
    int8_buffer_bytes = sum(t.numel() * t.element_size() for t in buffers if t is not None)
    sampling = SamplingParams(temperature=0.6, max_tokens=64, ignore_eos=True)
    rng = Random(0)
    trials = []
    for repeat in range(args.repeats + 2):
        if repeat == 2:
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(repeat)
        prompts = [[rng.randrange(10000) for _ in range(args.prompt_len)] for _ in range(args.batch)]
        result = measure(llm, prompts, sampling)
        if repeat >= 2:
            trials.append(result)

    all_steps = [t for trial in trials for t in trial["decode_step_ms"]]
    print(json.dumps({
        "batch": args.batch, "prompt_len": args.prompt_len,
        "output_len": sampling.max_tokens, "graph": args.graph,
        "lm_head_backend": args.lm_head_backend,
        "decode_p50_ms": median(all_steps),
        "decode_p95_ms": quantiles(all_steps, n=100, method="inclusive")[94],
        "ttft_p50_ms": median(trial["ttft_ms"] for trial in trials),
        "decode_tok_s": median(trial["decode_tok_s"] for trial in trials),
        "output_tok_s": median(trial["output_tok_s"] for trial in trials),
        "kv_blocks": llm.model_runner.config.num_kvcache_blocks,
        "int8_buffer_bytes": int8_buffer_bytes,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "trials": trials,
    }))


if __name__ == "__main__":
    main()
