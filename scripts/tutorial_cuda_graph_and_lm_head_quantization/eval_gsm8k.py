"""Score greedy GSM8K generations using BF16 or W8A16 LMHead."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[2] / "results" / "runs" / "lm-head" / "gsm8k"
STRICT_ANSWER = re.compile(r"#### (-?[0-9.,]+)")
FLEXIBLE_ANSWER = re.compile(r"-?[$0-9.,]{2,}|-?[0-9]+")
ANSWER_FILTERS = ("strict-match", "flexible-extract")
STOP_STRINGS = ("Question:", "</s>", "<|im_end|>")


def load_split(path):
    data = path.read_bytes()
    examples = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not examples or any(
        not isinstance(example, dict)
        or not isinstance(example.get("question"), str)
        or not isinstance(example.get("answer"), str)
        for example in examples
    ):
        raise ValueError(f"Expected GSM8K question/answer JSONL in {path}")
    return examples, sha256(data).hexdigest()


def normalize_answer(answer):
    return answer.replace(",", "").replace("$", "").removesuffix(".")


def extract_answers(text):
    strict = STRICT_ANSWER.search(text)
    numbers = FLEXIBLE_ANSWER.findall(text)
    return {
        "strict-match": normalize_answer(strict[1]) if strict else None,
        "flexible-extract": normalize_answer(numbers[-1]) if numbers else None,
    }


def question_prompt(example):
    return f"Question: {example['question']}\nAnswer:"


def evaluate(args):
    train, train_sha256 = load_split(args.data_dir / "train.jsonl")
    test, test_sha256 = load_split(args.data_dir / "test.jsonl")
    test = test[:args.limit]
    shot_indices = Random(args.fewshot_seed).sample(range(len(train)), args.num_fewshot)
    demonstrations = [f"{question_prompt(train[i])} {train[i]['answer']}" for i in shot_indices]
    answers = [extract_answers(example["answer"])["strict-match"] for example in test]
    if any(answer is None for answer in answers):
        raise ValueError("Each test answer must contain a GSM8K final number after '#### '")

    import torch
    from tqdm import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GSM8K generation")

    from nanovllm import LLM, SamplingParams

    class GreedySampler(torch.nn.Module):
        def forward(self, logits, _temperatures):
            return logits.argmax(dim=-1)

    model = args.model.expanduser().resolve()
    llm = LLM(
        str(model),
        enforce_eager=True,
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=0.8,
        lm_head_backend=args.lm_head_backend,
    )
    runner = llm.model_runner
    if args.lm_head_backend == "w8a16" and runner.model.lm_head.w8a16_weight is None:
        raise ValueError("This model cannot enable the W8A16 LMHead")
    # SamplingParams requires a positive temperature. Use argmax for this runner.
    runner.sampler = GreedySampler()
    sampling = SamplingParams(max_tokens=args.max_tokens)

    cases = []
    for index, example in enumerate(tqdm(test, desc=f"{args.lm_head_backend} GSM8K")):
        prompt = "\n\n".join([*demonstrations, question_prompt(example)])
        tokens = llm.tokenizer.encode(prompt)
        if len(tokens) + args.max_tokens > runner.config.max_model_len:
            raise ValueError(
                f"Question {index + 1} exceeds the context budget. "
                "Increase --max-model-len or reduce --num-fewshot"
            )

        result, = llm.generate([tokens], sampling, use_tqdm=False)
        text = result["text"]
        for stop in STOP_STRINGS:
            text = text.partition(stop)[0]
        text = text.strip()
        predictions = extract_answers(text)
        answer = answers[index]
        cases.append({
            "index": index + 1,
            "question": example["question"],
            "answer": answer,
            "text": text,
            "predictions": predictions,
            "exact_match": {name: prediction == answer for name, prediction in predictions.items()},
        })

    counts = {name: sum(case["exact_match"][name] for case in cases) for name in ANSWER_FILTERS}
    return {
        "backend": args.lm_head_backend,
        "settings": {
            "model": str(model),
            "train_sha256": train_sha256,
            "test_sha256": test_sha256,
            "fewshot_seed": args.fewshot_seed,
            "fewshot_indices": shot_indices,
            "decoding": "greedy",
            "max_tokens": args.max_tokens,
            "max_model_len": runner.config.max_model_len,
        },
        "scores": {
            name: {"correct": count, "total": len(cases), "accuracy": count / len(cases)}
            for name, count in counts.items()
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm-head-backend", choices=("bf16", "w8a16"), required=True)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RUN_DIR / "data",
                        help="Directory containing train.jsonl and test.jsonl")
    parser.add_argument("--limit", type=int, default=250, help="Maximum number of test questions")
    parser.add_argument("--num-fewshot", type=int, default=5)
    parser.add_argument("--fewshot-seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--output", type=Path, help="Save the JSON report to this path")
    args = parser.parse_args()
    if args.num_fewshot < 0 or args.limit < 1 or not 0 < args.max_tokens < args.max_model_len:
        parser.error(
            "Use nonnegative --num-fewshot, positive --limit, and 0 < --max-tokens < --max-model-len"
        )
    args.data_dir = args.data_dir.expanduser()

    try:
        report = evaluate(args)
        output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            path = args.output.expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temporary:
                draft = Path(temporary) / path.name
                draft.write_text(output, encoding="utf-8")
                draft.replace(path)
            print(f"Saved {len(report['cases'])} GSM8K results to {path.resolve()}")
        else:
            print(output, end="")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
