"""Time the engine's BF16 and W8A16 LMHead projections with GPU inputs."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.cuda import profiler as cuda_profiler

from nanovllm.config import LM_HEAD_BACKENDS, normalize_lm_head_backend
from nanovllm.layers.w8a16_lm_head import pack_lm_head, w8a16_lm_head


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


def measure(calls, stream, iters, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = {name: [] for name in calls}
    for repeat in range(repeats):
        order = calls.items() if repeat % 2 == 0 else reversed(calls.items())
        for name, run in order:
            start.record(stream)
            for _ in range(iters):
                run()
            end.record(stream)
            end.synchronize()
            timings[name].append(start.elapsed_time(end) * 1000 / iters)
    return timings


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--batch", type=int, help="Positive batch size. The default sweep covers 1, 4, 8, 16, 32, 64")
    parser.add_argument(
        "--lm-head-backend", type=normalize_lm_head_backend, choices=LM_HEAD_BACKENDS,
        help="Time a single backend. The default compares both.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--profile", type=normalize_lm_head_backend, choices=LM_HEAD_BACKENDS,
        help="Capture one launch under Nsight Compute",
    )
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("--warmup, --iters and --repeats must be positive")
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be positive")
    if args.profile and args.batch is None:
        parser.error("--profile requires --batch")
    if args.profile and args.lm_head_backend not in (None, args.profile):
        parser.error("--profile and --lm-head-backend must select the same backend")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    backend = args.profile or args.lm_head_backend
    model = args.model.expanduser()
    weight = load_weight(model)
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        parser.error("Expected a two-dimensional BF16 weight")
    weight = weight.cuda().contiguous()

    projections = {}
    metadata = {}
    if backend != "w8a16":
        projections["bf16"] = partial(F.linear, weight=weight)
    if backend != "bf16":
        packed, scales = pack_lm_head(weight)
        projections["w8a16"] = partial(w8a16_lm_head, packed=packed, scales=scales)
        metadata["w8a16_kernel"] = "lm_head_w8a16_kernel"
        torch.set_float32_matmul_precision("highest")

    check_w8a16 = not args.profile and "w8a16" in projections
    stream = torch.cuda.current_stream()
    generator = torch.Generator(device=weight.device).manual_seed(0)

    results = []
    for batch in (args.batch,) if args.batch else (1, 4, 8, 16, 32, 64):
        x = torch.randn(batch, weight.shape[1], device=weight.device, dtype=weight.dtype, generator=generator)
        calls = {name: partial(project, x) for name, project in projections.items()}
        if check_w8a16:
            reference = F.linear(x.float(), packed[:128].float()) * scales[:128]
            torch.testing.assert_close(calls["w8a16"]()[:, :128], reference.to(x.dtype), rtol=1.6e-2, atol=2e-2)
        for run in calls.values():
            for _ in range(args.warmup):
                run()
        stream.synchronize()

        if args.profile:
            with cuda_profiler.profile():
                with torch.cuda.nvtx.range("lm_head"):
                    calls[args.profile]()
                stream.synchronize()
            return

        timings = measure(calls, stream, args.iters, args.repeats)
        result = {"batch": batch, **metadata, "windows_us": timings}
        result.update({f"{name}_us": median(windows) for name, windows in timings.items()})
        if backend is None:
            result["speedup"] = result["bf16_us"] / result["w8a16_us"]
        results.append(result)
    print(json.dumps({
        "model": model.name,
        "gpu": torch.cuda.get_device_name(weight.device),
        "measurements": results,
    }, indent=2))


if __name__ == "__main__":
    main()
