"""Profile one small, repeatable Nano-vLLM inference workload."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.cuda import profiler as cuda_profiler
from torch.profiler import ProfilerActivity, profile, record_function

from nanovllm import LLM, SamplingParams
from nanovllm.config import LM_HEAD_BACKENDS, normalize_lm_head_backend


def run_steps(llm, mark):
    # The lab's batch and prompt sizes fit in one prefill step.
    start = perf_counter()
    with mark("prefill"):
        completed, _ = llm.step()
    prefill_end = perf_counter()

    decode_steps = 0
    while not llm.is_finished():
        with mark("decode"):
            outputs, _ = llm.step()
        completed.extend(outputs)
        decode_steps += 1

    torch.cuda.synchronize()
    end = perf_counter()
    output_tokens = sum(len(token_ids) for _, token_ids in completed)
    return prefill_end - start, end - prefill_end, decode_steps, output_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "torch", "cuda"), default="baseline")
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 128), default=1)
    parser.add_argument("--prompt-len", type=int, choices=(128, 512), default=128)
    parser.add_argument("--graph", action="store_true", help="Enable CUDA Graph replay for decode")
    parser.add_argument(
        "--lm-head-backend", type=normalize_lm_head_backend, choices=LM_HEAD_BACKENDS, default="bf16",
    )
    parser.add_argument("--trace", type=Path, default=Path("results/runs/torch-trace.json"))
    args = parser.parse_args()

    llm = LLM(
        str(args.model.expanduser()),
        enforce_eager=not args.graph,
        tensor_parallel_size=1,
        max_num_seqs=128,
        max_model_len=1024,
        max_num_batched_tokens=4096,
        lm_head_backend=args.lm_head_backend,
    )
    sampling = SamplingParams(temperature=0.6, max_tokens=16, ignore_eos=True)
    rng = Random(0)
    warmup, prompts = (
        [[rng.randrange(10000) for _ in range(args.prompt_len)] for _ in range(args.batch)]
        for _ in range(2)
    )

    # Warm up the same shapes with different tokens to avoid a prefix-cache hit.
    llm.generate(warmup, sampling, use_tqdm=False)
    torch.cuda.synchronize()
    torch.manual_seed(0)
    for prompt in prompts:
        llm.add_request(prompt, sampling)

    if args.mode in ("torch", "cuda"):
        mark = record_function if args.mode == "torch" else torch.cuda.nvtx.range
        head = llm.model_runner.model.lm_head
        original_forward = head.forward

        def marked_forward(x):
            with mark("lm_head"):
                return original_forward(x)

        head.forward = marked_forward

    if args.mode == "torch":
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            run_steps(llm, record_function)
        events = prof.key_averages()
        print(events.table(sort_by="self_cpu_time_total", row_limit=10))
        print(events.table(sort_by="self_device_time_total", row_limit=10))
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(args.trace))
        print(f"Trace saved to {args.trace}")
    elif args.mode == "cuda":
        with cuda_profiler.profile():
            run_steps(llm, torch.cuda.nvtx.range)
    else:
        prefill, decode, decode_steps, output_tokens = run_steps(llm, nullcontext)
        print(f"Prefill: {prefill * 1e3:.2f} ms")
        print(f"Decode: {decode * 1e3 / decode_steps:.2f} ms/step ({decode_steps} steps)")
        print(f"Output: {output_tokens} tokens, {output_tokens / (prefill + decode):.2f} tok/s")


if __name__ == "__main__":
    main()
