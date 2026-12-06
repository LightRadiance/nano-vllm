"""Render paired BF16 and W8A16 GSM8K scores as a PNG table."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import _decode_table as table
    from .eval_gsm8k import ANSWER_FILTERS, DEFAULT_RUN_DIR
else:
    import _decode_table as table
    from eval_gsm8k import ANSWER_FILTERS, DEFAULT_RUN_DIR


def render(input_dir, output):
    reports = []
    for backend in ("bf16", "w8a16"):
        path = input_dir / f"gsm8k-{backend}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["backend"] != backend or not report["cases"]:
            raise ValueError(f"{path} 缺少对应后端的 GSM8K 结果")
        reports.append(report)

    bf16, w8a16 = reports
    if bf16["settings"] != w8a16["settings"]:
        raise ValueError("两份报告需要使用同一模型、数据、few-shot 和生成设置")
    questions = [
        [(case["index"], case["question"], case["answer"]) for case in report["cases"]]
        for report in reports
    ]
    if questions[0] != questions[1]:
        raise ValueError("两份报告需要包含顺序相同的测试题及标准答案")

    total = len(questions[0])
    rows = []
    details = ("提取 #### 后的数字", "提取末尾匹配的数字")
    for name, detail in zip(ANSWER_FILTERS, details):
        scores = [report["scores"][name] for report in reports]
        counts = tuple(score["correct"] for score in scores)
        if any(
            score["total"] != total or type(count) is not int or not 0 <= count <= total
            for score, count in zip(scores, counts)
        ):
            raise ValueError(f"{name} 的准确率计数无效")
        accuracy = tuple(f"{count / total:.2%}" for count in counts)
        correct = tuple(f"{count}/{total}" for count in counts)
        delta = (counts[1] - counts[0]) / total * 100
        rows.append((name, detail, [accuracy, correct], f"{delta:+.2f}"))

    settings = bf16["settings"]
    model = Path(settings["model"]).name
    shots = len(settings["fewshot_indices"])
    table.render_table(
        rows, (("准确率", "BF16 → W8A16", 292), ("答对题数", "匹配数 / 总题数", 268)),
        title="GSM8K 生成准确率对照",
        subtitle=f"{model}  ·  GSM8K test  ·  {total} 题  ·  {shots}-shot  ·  贪心生成",
        notes=[
            "数值顺序为 BF16 → W8A16。准确率差以百分点计，正值表示 W8A16 的匹配数更高。",
            "两种规则分别从生成回答提取数字，再与标准答案精确匹配。",
        ],
        output=output,
        row_heading="答案提取规则",
        speedup_heading=("准确率差", "W8A16 − BF16（pp）"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help="包含 gsm8k-bf16.json 和 gsm8k-w8a16.json 的目录")
    parser.add_argument("--output", type=Path, help="PNG 路径，默认为输入目录下的 gsm8k_summary.png")
    args = parser.parse_args()
    input_dir = args.input_dir.expanduser()
    output = args.output.expanduser() if args.output else input_dir / "gsm8k_summary.png"
    if output.suffix.lower() != ".png":
        parser.error("--output 需要 .png 扩展名")

    try:
        render(input_dir, output)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(f"已生成 {output.resolve()}")


if __name__ == "__main__":
    main()
