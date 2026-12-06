"""Compare independently sampled BF16 and W8A16 generations."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.config import LM_HEAD_BACKENDS, normalize_lm_head_backend


# The first cases are read side by side. The remaining cases have exact answers.
CASES = (
    ("checklist", "写一份三步排查清单，解释为什么同一个文件读第二遍通常更快。每步给一个理由和一个可执行的检查。", None),
    ("story", "写一篇三段短故事，以「那封信没有署名」开头，结尾交代寄信人是谁。", None),
    ("tutorial", "Write a brief tutorial on measuring database query latency. Include a reproducible example and explain two sources of timing noise.", None),
    ("sum", "只输出阿拉伯数字。27 加 38 等于多少？", "65"),
    ("extract", "Extract the order ID from 'city=Paris; order_id=482; status=ready'. Reply with just the digits.", "482"),
    ("choice", "下列哪个数最大？A. 12 B. 29 C. 19。只回复选项字母。", "B"),
)


def generate(args):
    model = args.model.expanduser().resolve()
    llm = LLM(
        str(model), enforce_eager=True, tensor_parallel_size=1,
        max_num_seqs=1, max_model_len=1024, max_num_batched_tokens=1024,
        gpu_memory_utilization=0.8, lm_head_backend=args.lm_head_backend,
    )
    runner = llm.model_runner
    if args.lm_head_backend == "w8a16" and runner.model.lm_head.w8a16_weight is None:
        raise ValueError("This model cannot enable the W8A16 LMHead")
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    cases = []
    for index, (case, prompt, answer) in enumerate(CASES):
        tokens = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
        )
        if len(tokens) + args.max_tokens > runner.config.max_model_len:
            raise ValueError(f"Prompt plus generation budget exceeds the context length for {case}")
        seed = args.seed + index
        torch.manual_seed(seed)
        result, = llm.generate([tokens], sampling, use_tqdm=False)
        cases.append({
            "id": case,
            "prompt": prompt,
            "answer": answer,
            "seed": seed,
            "token_ids": result["token_ids"],
            "text": llm.tokenizer.decode(result["token_ids"], skip_special_tokens=True),
        })
    return {
        "backend": args.lm_head_backend,
        "settings": {
            "model": str(model),
            "seed": args.seed,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        },
        "cases": cases,
    }


def compare(bf16, w8a16):
    if bf16["backend"] != "bf16" or normalize_lm_head_backend(w8a16["backend"]) != "w8a16":
        raise ValueError("Pass the BF16 result first and the W8A16 result second")
    if bf16["settings"] != w8a16["settings"]:
        raise ValueError("Model, seed, temperature and generation budget must match")

    results = []
    for p, q in zip(bf16["cases"], w8a16["cases"], strict=True):
        if any(p[key] != q[key] for key in ("id", "prompt", "answer", "seed")):
            raise ValueError(f"Prompt, answer or prompt seed differs for {p['id']}")
        bf16_ids, w8a16_ids = p["token_ids"], q["token_ids"]
        prefix = 0
        for a, b in zip(bf16_ids, w8a16_ids):
            if a != b:
                break
            prefix += 1
        result = {
            "id": p["id"],
            "prompt": p["prompt"],
            "bf16_tokens": len(bf16_ids),
            "w8a16_tokens": len(w8a16_ids),
            "common_prefix_tokens": prefix,
            "first_different_token": None if bf16_ids == w8a16_ids else prefix + 1,
            "bf16_text": p["text"],
            "w8a16_text": q["text"],
        }
        if p["answer"] is not None:
            result.update({
                "answer": p["answer"],
                "bf16_exact": p["text"].strip() == p["answer"],
                "w8a16_exact": q["text"].strip() == q["answer"],
            })
        results.append(result)

    checkable = [result for result in results if "answer" in result]
    long_form = [result for result in results if "answer" not in result]
    return {
        "settings": bf16["settings"],
        "exact_answer_cases": len(checkable),
        "bf16_exact_answers": sum(result["bf16_exact"] for result in checkable),
        "w8a16_exact_answers": sum(result["w8a16_exact"] for result in checkable),
        "long_form_prefix_p50": median(result["common_prefix_tokens"] for result in long_form),
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lm-head-backend", type=normalize_lm_head_backend, choices=LM_HEAD_BACKENDS)
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BF16_JSON", "W8A16_JSON"))
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=192)
    args = parser.parse_args()

    try:
        if args.compare:
            result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in args.compare))
        else:
            if not isfinite(args.temperature) or args.temperature <= 1e-10 or args.max_tokens < 1:
                parser.error("Use a positive sampling temperature and token budget")
            if not torch.cuda.is_available():
                parser.error("CUDA is required for generation")
            result = generate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
