"""Render paired eager and CUDA Graph benchmark reports as a PNG table."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from textwrap import wrap

if __package__:
    from . import _decode_table as table
else:
    import _decode_table as table


DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "cuda_graph"
MODES = ("eager", "graph")


def collect_rows(input_dir):
    files = defaultdict(dict)
    for path in input_dir.glob("*.json"):
        workload, _, mode = path.stem.rpartition("-")
        if workload and mode in MODES:
            files[workload][mode] = path

    rows, skipped = [], {}
    for workload in sorted(files, key=table.workload_order):
        try:
            eager, graph = reports = table.read_pair(files[workload], MODES)
            for mode, report in zip(MODES, reports):
                if report["workload"] != workload or report["graph"] is not (mode == "graph"):
                    raise ValueError(f"{mode} JSON 的负载名或 Graph 状态与文件名不符")
            backend = table.normalize_report_backend(graph["lm_head_backend"])
            if table.normalize_report_backend(eager["lm_head_backend"]) != backend:
                raise ValueError("Eager 与 Graph 的 LMHead 后端不同")
            details = table.batch_details(workload, reports)
            speedup = f"{eager['decode_p50_ms'] / graph['decode_p50_ms']:.2f}×"
            settings = (table.run_settings(graph), backend)
            rows.append((workload, details, table.metric_values(reports), speedup, settings))
        except (OSError, ValueError, TypeError, KeyError) as error:
            skipped[workload] = str(error)
    return rows, skipped


def render(rows, skipped, output):
    settings = {row[-1] for row in rows}
    if len(settings) == 1:
        (gpu, model, profiled, repeats), backend = settings.pop()
        profile_label = "有 profiler" if profiled else "无 profiler"
        subtitle = "  ·  ".join((
            gpu.removeprefix("NVIDIA GeForce "), model, backend.upper(),
            f"每种配置 {repeats} 轮", profile_label,
        ))
    else:
        subtitle = "各负载的运行配置见原始 JSON"

    notes = [
        "数值顺序为 Eager → CUDA Graph。加速比 = Eager Decode P50 ÷ Graph Decode P50。",
        "P50 为中位数，P95 为第 95 百分位。总输出吞吐包含 Prefill。",
        "bN-short 中的 N 表示请求总数。实际 batch 和 Prefill 次数取自报告。",
    ]
    if skipped:
        notes.extend(wrap("缺少完整对照的负载包括 " + "、".join(skipped), width=75))

    table.render_table(
        [row[:4] for row in rows], table.METRIC_COLUMNS,
        title="CUDA Graph 性能对照", subtitle=subtitle, notes=notes, output=output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="包含 *-eager.json 和 *-graph.json 的目录")
    parser.add_argument("--output", type=Path, help="PNG 路径，默认是输入目录下的 cuda_graph_summary.png")
    args = parser.parse_args()
    input_dir = args.input_dir.expanduser()
    output = args.output.expanduser() if args.output else input_dir / "cuda_graph_summary.png"
    if not input_dir.is_dir():
        parser.error(f"结果目录不存在或不可用 {input_dir}")
    if output.suffix.lower() != ".png":
        parser.error("--output 需要 .png 扩展名")

    rows, skipped = collect_rows(input_dir)
    for workload, reason in skipped.items():
        print(f"{workload}  {reason}", file=sys.stderr)
    if not rows:
        parser.error(f"{input_dir} 中没有可配对的结果")
    try:
        render(rows, skipped, output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"已生成 {len(rows)} 组对照 · {output.resolve()}")


if __name__ == "__main__":
    main()
