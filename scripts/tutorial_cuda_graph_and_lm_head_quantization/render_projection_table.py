"""Render the LMHead projection microbenchmark report as a PNG table."""

import argparse
import json
from math import isfinite
from pathlib import Path

if __package__:
    from . import _decode_table as table
else:
    import _decode_table as table


DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "results" / "runs" / "lm-head" / "projection.json"


def render(report, output):
    measurements = report["measurements"]
    if not measurements:
        raise ValueError("报告缺少 LMHead 投影计时")

    rows = []
    window_counts = set()
    for measurement in measurements:
        batch = measurement["batch"]
        if type(batch) is not int or batch < 1:
            raise ValueError("batch 需要正整数")
        bf16 = measurement.get("bf16_us")
        w8a16 = measurement.get("w8a16_us", measurement.get("int8_us"))
        times = [value for value in (bf16, w8a16) if value is not None]
        if not times or any(type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in times):
            raise ValueError(f"Batch {batch} 缺少有效的投影耗时")

        cells = tuple("—" if value is None else f"{value:.2f}" for value in (bf16, w8a16))
        speedup = f"{bf16 / w8a16:.2f}×" if len(times) == 2 else "—"
        rows.append((batch, "", [cells], speedup))
        window_counts.update(len(windows) for windows in measurement.get("windows_us", {}).values() if windows)

    settings = [report["gpu"].removeprefix("NVIDIA GeForce "), report["model"]]
    if len(window_counts) == 1:
        settings.append(f"每种配置 {window_counts.pop()} 个计时窗口")
    notes = [
        "数值顺序为 BF16 → W8A16。加速比 = BF16 耗时 ÷ W8A16 耗时。",
        "先用 CUDA Events 计算每个窗口的单次调用均值，再对各窗口取中位数。",
    ]
    if any(speedup == "—" for _, _, _, speedup in rows):
        notes.append("— 表示该 batch 只记录了一种后端。")
    rows.sort(key=lambda row: row[0])
    table.render_table(
        [(str(batch), detail, values, speedup) for batch, detail, values, speedup in rows],
        (("投影耗时 P50", "µs/次", 420),),
        title="LMHead 单算子性能对照",
        subtitle="  ·  ".join(settings),
        notes=notes,
        output=output,
        row_heading="Batch",
        speedup_heading=("加速比", "按投影 P50"),
    )
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="bench_lm_head 输出的 JSON 文件")
    parser.add_argument("--output", type=Path, help="PNG 路径，默认在输入文件旁生成 *_summary.png")
    args = parser.parse_args()

    source = args.input.expanduser()
    output = args.output.expanduser() if args.output else source.with_name(f"{source.stem}_summary.png")
    if output.suffix.lower() != ".png":
        parser.error("--output 需要 .png 扩展名")
    try:
        row_count = render(json.loads(source.read_text(encoding="utf-8")), output)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(f"已生成 {row_count} 组投影结果 · {output.resolve()}")


if __name__ == "__main__":
    main()
