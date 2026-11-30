"""Compare BF16 and INT8 LMHead on the same Qwen3 decode states."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles

import torch
import torch.nn.functional as F
import triton

from nanovllm import LLM, SamplingParams
from nanovllm.layers.int8_lm_head import int8_lm_head, pack_lm_head
from nanovllm.utils.context import get_context


PROMPTS = (
    "用三句话解释为什么同一个文件读第二遍通常更快。",
    "解释一段 Python 程序为什么不应该用可变列表作默认参数，并给出修复示例。",
    "小店上午卖了 36 杯咖啡，下午比上午多卖四分之一。请计算全天销量并写出步骤。",
    "请总结这段通知：图书馆周五下午检修，阅览室关闭，线上借阅可以照常使用。",
    "有人第一次坐高铁出差。请用三条说明告诉他出发前要准备什么。",
    "用一个生活中的例子解释线程和进程的区别。",
    "请把这句话翻译为自然的英语，并给出一个更正式的版本：周三之前我会发给你更新后的计划。",
    "写一个函数合并两个升序整数列表，并解释时间复杂度。",
    "解释为什么水烧开后持续加热，温度通常仍在沸点附近。",
    "比较单线程和多线程下载，分别举一个适合的场景。",
    "一个队列依次加入 A、B、C，然后移除一次、加入 D。请列出剩余元素和顺序。",
    "用两句话说明中位数为什么适合描述含有少数极端值的数据。",
    "为刚参加读书会的人写一封简短的欢迎邮件，提到时间、地点和准备事项。",
    "讲一个三句话的小故事，主角是一只在雨天找到了家的猫。",
    "解释为什么把模型的 batch size 加倍，有时吞吐提高了但单条请求仍然更慢。",
    "请改写这份反馈，让措辞具体而礼貌：文档太乱了，建议先讲清安装步骤。",
    "Explain in two sentences why a metal spoon feels colder than a wooden spoon at room temperature.",
    "A train covers 90 km in 45 minutes. Show how to compute its average speed in km/h.",
    "Write a Python function that returns the first duplicate in a list, and explain the complexity.",
    "Summarize this in one sentence: The team moved the meeting to Thursday because the venue is closed on Wednesday.",
    "Describe two trade-offs between a hash table and a sorted array for repeated lookups.",
    "Give a short example showing why an average alone can hide important information about a dataset.",
    "Translate into Chinese and explain one choice of wording: We can deliver the first draft by Friday.",
    "Draft a polite reply to a colleague who asks you to review a report by tomorrow.",
    "Explain how a cache eviction policy can affect an application that reads the same few items repeatedly.",
    "Give three practical steps for debugging a program that occasionally produces an empty result.",
    "Explain the difference between latency and throughput using a restaurant as an example.",
    "A rectangle is three meters longer than it is wide, and its perimeter is 30 meters. Find both dimensions and show your work.",
    "Write the opening three sentences of a story about a lighthouse keeper on a windy night.",
    "Explain what a unit test for an integer division function should check when one input is zero.",
    "Compare reading a large file line by line with loading its entire contents into memory.",
    "Rewrite this message in a warm professional tone: Send the updated slides before the end of today.",
)

MIN_SAMPLES = 256
MIN_TOP1 = 0.95
MAX_KL_P95 = 0.01


def collect_decode_states(llm, sampling):
    head = llm.model_runner.model.lm_head
    states = []
    prompt_states = []

    def capture(_, inputs):
        if not get_context().is_prefill:
            prompt_states.append(inputs[0].detach().cpu())

    handle = head.register_forward_pre_hook(capture)
    try:
        for prompt_index, prompt in enumerate(PROMPTS, start=1):
            prompt_states.clear()
            rendered = llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            token_ids = llm.tokenizer.encode(rendered)
            if len(token_ids) + sampling.max_tokens > llm.model_runner.config.max_model_len:
                raise ValueError(f"Prompt {prompt_index} and generation budget exceed max_model_len")
            output, = llm.generate([token_ids], sampling, use_tqdm=False)
            expected = len(output["token_ids"]) - 1
            if len(prompt_states) != expected:
                raise RuntimeError(f"Decode state count mismatch for prompt {prompt_index}")
            states.extend((prompt_index, step, state) for step, state in enumerate(prompt_states, start=1))
    finally:
        handle.remove()
    return states


def compare_logits(reference, candidate, temperature):
    reference = reference.float()[0]
    candidate = candidate.float()[0]
    # A stable sort resolves tied scores by token ID.
    ref_top = reference.argsort(descending=True, stable=True)[:5]
    int8_top = candidate.argsort(descending=True, stable=True)[:5]
    log_p = F.log_softmax(reference / temperature, dim=-1)
    log_q = F.log_softmax(candidate / temperature, dim=-1)
    kl = F.kl_div(log_q, log_p, reduction="sum", log_target=True).item()
    return {
        "bf16_top1_id": ref_top[0].item(),
        "int8_top1_id": int8_top[0].item(),
        "top5_shared": torch.isin(ref_top, int8_top).sum().item(),
        "kl_bf16_to_int8": kl,
        "bf16_top1_top2_gap": (reference[ref_top[0]] - reference[ref_top[1]]).item(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decode-steps", type=int, default=12, help="Maximum decode steps per prompt")
    parser.add_argument("--output", type=Path, help="Path for the JSON report")
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 1e-10:
        parser.error("--temperature must be finite and greater than 1e-10")
    if args.decode_steps < 1:
        parser.error("--decode-steps must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    model = args.model.expanduser()
    llm = LLM(
        str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=1,
        max_model_len=1024, max_num_batched_tokens=1024, gpu_memory_utilization=0.8,
        lm_head_backend="bf16",
    )
    head = llm.model_runner.model.lm_head
    if head.weight.dtype != torch.bfloat16:
        parser.error("Expected a BF16 LMHead weight")
    torch.manual_seed(args.seed)
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.decode_steps + 1)
    states = collect_decode_states(llm, sampling)
    if len(states) < 2:
        raise RuntimeError("At least two decode states are required to summarize KL")

    packed, scales = pack_lm_head(head.weight)
    samples = []
    for prompt_index, decode_step, state in states:
        x = state.to(device=head.weight.device)
        reference = F.linear(x, head.weight)
        candidate = int8_lm_head(x, packed, scales)
        samples.append({
            "prompt_index": prompt_index,
            "decode_step": decode_step,
            **compare_logits(reference, candidate, args.temperature),
        })

    kls = [sample["kl_bf16_to_int8"] for sample in samples]
    top1_matches = sum(sample["bf16_top1_id"] == sample["int8_top1_id"] for sample in samples)
    top1 = top1_matches / len(samples)
    kl_p95 = quantiles(kls, n=100, method="inclusive")[94]
    report = {
        "model": model.name,
        "gpu": torch.cuda.get_device_name(head.weight.device),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "seed": args.seed,
        "temperature": args.temperature,
        "chat_template_thinking": False,
        "max_decode_steps_per_prompt": args.decode_steps,
        "prompt_count": len(PROMPTS),
        "sample_count": len(samples),
        "metrics": {
            "top1_matches": top1_matches,
            "top1_agreement": top1,
            "top5_mean_overlap": mean(sample["top5_shared"] for sample in samples) / 5,
            "kl_mean": mean(kls),
            "kl_p50": median(kls),
            "kl_p95": kl_p95,
            "kl_max": max(kls),
        },
        "thresholds": {
            "min_samples": MIN_SAMPLES, "min_top1_agreement": MIN_TOP1, "max_kl_p95": MAX_KL_P95,
        },
        "passes": len(samples) >= MIN_SAMPLES and top1 >= MIN_TOP1 and kl_p95 <= MAX_KL_P95,
        "prompts": PROMPTS,
        "samples": samples,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("sample_count", "metrics", "passes")}, indent=2))
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
