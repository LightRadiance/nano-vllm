"""Measure the batch-one LMHead projection in isolation."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.cuda import profiler as cuda_profiler

from nanovllm.layers.int8_lm_head import int8_lm_head, pack_lm_head


TILES = ((4, 4), (8, 4), (8, 8), (16, 8))


def load_weight(model):
    config = json.loads((model / "config.json").read_text())
    keys = ("lm_head.weight",)
    if config.get("tie_word_embeddings"):
        keys = ("model.embed_tokens.weight", *keys)
    shards = sorted(model.glob("*.safetensors"))
    for key in keys:
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as weights:
                if key in weights.keys():
                    return weights.get_tensor(key)
    raise FileNotFoundError(f"No LMHead weight found in {model}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50, help="Launches per timed window")
    parser.add_argument("--repeats", type=int, default=7, help="Timed windows per case")
    parser.add_argument("--profile", choices=("bf16", "int8"), help="Capture a single launch for NCU")
    parser.add_argument("--block-rows", type=int, choices=(4, 8, 16), default=8, help="For --profile int8")
    parser.add_argument("--num-warps", type=int, choices=(4, 8), default=4, help="For --profile int8")
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("--warmup, --iters and --repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    weight = load_weight(args.model.expanduser())
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        parser.error("Expected a two-dimensional BF16 weight")
    weight = weight.cuda().contiguous()
    generator = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(1, weight.shape[1], dtype=weight.dtype, device=weight.device, generator=generator)

    cases = []
    if args.profile != "int8":
        cases.append(("bf16", partial(F.linear, x, weight)))
    if args.profile != "bf16":
        packed, scales = pack_lm_head(weight)
        tiles = ((args.block_rows, args.num_warps),) if args.profile else TILES
        for rows, warps in tiles:
            run = partial(int8_lm_head, x, packed, scales, block_rows=rows, num_warps=warps)
            cases.append((f"int8-r{rows}-w{warps}", run))

    stream = torch.cuda.current_stream(device=weight.device)
    for _, run in cases:
        for _ in range(args.warmup):
            run()
    stream.synchronize()

    if args.profile:
        _, run = cases[0]
        with cuda_profiler.profile():
            with torch.cuda.nvtx.range("lm_head"):
                run()
            stream.synchronize()
        return

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = {name: [] for name, _ in cases}
    for repeat in range(args.repeats):
        order = cases if repeat % 2 == 0 else reversed(cases)
        for name, run in order:
            start.record(stream)
            for _ in range(args.iters):
                run()
            end.record(stream)
            end.synchronize()
            timings[name].append(start.elapsed_time(end) * 1000 / args.iters)

    print(f"{torch.cuda.get_device_name(weight.device)} | hidden {tuple(x.shape)} | weight {tuple(weight.shape)}")
    print(f"{args.warmup} warm-up launches | {args.repeats} windows × {args.iters} launches per case")
    print(f"{'case':<16} {'median us/call':>15} {'min':>10} {'max':>10} {'speedup':>10}")
    baseline = median(timings["bf16"])
    for name, samples in timings.items():
        center = median(samples)
        print(f"{name:<16} {center:15.2f} {min(samples):10.2f} {max(samples):10.2f} {baseline / center:9.2f}x")


if __name__ == "__main__":
    main()
