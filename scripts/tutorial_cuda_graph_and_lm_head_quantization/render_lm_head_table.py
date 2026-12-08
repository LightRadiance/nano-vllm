"""Render BF16 and W8A16 LMHead comparisons from whole-engine decode reports."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
from textwrap import wrap

if __package__:
    from . import _decode_table as table
else:
    import _decode_table as table


DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "lm-head"
DEFAULT_TITLE = "LMHead W8A16 性能对照"
BACKENDS = ("bf16", "w8a16")
MODE_LABELS = {"eager": "Eager", "graph": "CUDA Graph"}
REPORT_NAME = re.compile(r"(.+)-(bf16|w8a16|int8)-(eager|graph)")
COLUMNS = (*table.METRIC_COLUMNS, ("Prefill 加速比", "按 P50", 200))


def comparison_order(group):
    workload, mode = group
    return table.workload_order(workload), mode


def collect_rows(input_dir):
    files = defaultdict(dict)
    for path in input_dir.glob("*.json"):
        match = REPORT_NAME.fullmatch(path.stem)
        if match:
            workload, backend, mode = match.groups()
            paths = files[workload, mode]
            canonical = table.normalize_report_backend(backend)
            if backend == canonical or canonical not in paths:
                paths[canonical] = path

    rows, skipped = [], {}
    for workload, mode in sorted(files, key=comparison_order):
        mode_label = MODE_LABELS[mode]
        try:
            bf16, w8a16 = reports = table.read_pair(files[workload, mode], BACKENDS)
            for backend, report in zip(BACKENDS, reports):
                if (
                    report["workload"] != workload
                    or table.normalize_report_backend(report["lm_head_backend"]) != backend
                    or report["graph"] is not (mode == "graph")
                ):
                    raise ValueError(f"{backend} JSON 的负载、后端或 Graph 状态与文件名不符")

            detail = f"{mode_label} · {table.batch_details(workload, reports)}"
            if any(entry.get("lm_head_path") == "bf16" for entry in w8a16["decode_by_batch"].values()):
                detail += " · W8A16 含回退"
            values = table.metric_values(reports)
            prefill_speedup = bf16["prefill_total_p50_ms"] / w8a16["prefill_total_p50_ms"]
            values.append(f"{prefill_speedup:.2f}×")
            speedup = f"{bf16['decode_p50_ms'] / w8a16['decode_p50_ms']:.2f}×"
            rows.append((workload, detail, values, speedup, table.run_settings(w8a16)))
        except (OSError, ValueError, TypeError, KeyError) as error:
            skipped[f"{workload} · {mode_label}"] = str(error)
    return rows, skipped


def render(rows, skipped, output, *, title=DEFAULT_TITLE):
    settings = {row[-1] for row in rows}
    if len(settings) == 1:
        gpu, model, profiled, repeats = settings.pop()
        profile_label = "有 profiler" if profiled else "无 profiler"
        subtitle = "  ·  ".join((
            gpu.removeprefix("NVIDIA GeForce "), model, "整模型推理",
            f"每种配置 {repeats} 轮", profile_label,
        ))
    else:
        subtitle = "整模型推理 · 各负载的运行配置见原始 JSON"

    notes = [
        "数值顺序为 BF16 → W8A16。Prefill 和 Decode 加速比均用对应的 BF16 P50 除以 W8A16 P50。",
        "P50 为中位数，P95 为第 95 百分位。总输出吞吐包含 Prefill。",
        "实际 batch 和 Prefill 次数取自报告。",
    ]
    if skipped:
        notes.extend(wrap("缺少完整对照的负载包括 " + "、".join(skipped), width=75))

    table.render_table(
        [row[:4] for row in rows], COLUMNS,
        title=title, subtitle=subtitle, notes=notes, output=output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="包含 BF16 和 W8A16 整模型报告的目录")
    parser.add_argument("--output", type=Path, help="PNG 路径，默认是输入目录下的 lm_head_summary.png")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="表格标题")
    args = parser.parse_args()
    input_dir = args.input_dir.expanduser()
    output = args.output.expanduser() if args.output else input_dir / "lm_head_summary.png"
    if not input_dir.is_dir():
        parser.error(f"结果目录不存在或不可用 {input_dir}")
    if output.suffix.lower() != ".png":
        parser.error("--output 需要 .png 扩展名")

    rows, skipped = collect_rows(input_dir)
    for workload, reason in skipped.items():
        print(f"{workload}  {reason}", file=sys.stderr)
    if not rows:
        parser.error(f"{input_dir} 中没有可配对的 BF16／W8A16 整模型结果")
    try:
        render(rows, skipped, output, title=args.title)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"已生成 {len(rows)} 组对照 · {output.resolve()}")


if __name__ == "__main__":
    main()
