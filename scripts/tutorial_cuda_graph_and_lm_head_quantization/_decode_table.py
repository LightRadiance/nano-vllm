"""Read paired decode reports and draw their shared table layout."""

from functools import cache
import json
from math import ceil, isfinite
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


METRICS = (
    ("prefill_total_p50_ms", "Prefill 总时长 P50", "ms/轮", 224),
    ("decode_p50_ms", "Decode P50", "ms/step", 196),
    ("decode_p95_ms", "Decode P95", "ms/step", 196),
    ("decode_tok_s", "Decode 吞吐", "token/s", 250),
    ("output_tok_s", "总输出吞吐", "token/s", 236),
)
METRIC_COLUMNS = tuple((title, unit, width) for _, title, unit, width in METRICS)
FIXED_WORKLOAD = re.compile(r"b(\d+)-(short|long)")


def workload_order(workload):
    match = FIXED_WORKLOAD.fullmatch(workload)
    if match:
        return (0, int(match[1]), match[2] == "long")
    return (1, 0, workload)


def run_settings(report):
    return report["gpu"], report["model"], report["profiled"], len(report["trials"])


def normalize_report_backend(backend):
    return "w8a16" if backend == "int8" else backend


def read_pair(paths, labels):
    missing = [label for label in labels if label not in paths]
    if missing:
        raise ValueError(f"缺少 {'、'.join(missing)} JSON")

    contents = [paths[label].read_text(encoding="utf-8") for label in labels]
    empty = [label for label, content in zip(labels, contents) if not content.strip()]
    if empty:
        raise ValueError(f"{'、'.join(empty)} JSON 为空")

    reports = []
    for label, content in zip(labels, contents):
        report = json.loads(content)
        if not report["trials"] or not report["decode_by_batch"]:
            raise ValueError(f"{label} JSON 缺少计时轮次或 Decode batch")
        for key, _, _, _ in METRICS:
            value = report[key]
            if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{label} JSON 的 {key} 需要有效的正数")
        reports.append(report)
    first, second = reports
    if run_settings(first) != run_settings(second):
        raise ValueError("两份报告的 GPU、模型、采集模式或轮数不同")
    return first, second


def metric_values(reports):
    return [tuple(f"{report[key]:.2f}" for report in reports) for key, _, _, _ in METRICS]


def range_text(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def batch_details(workload, reports):
    actual_batches = [tuple(int(batch) for batch in report["decode_by_batch"]) for report in reports]
    batches = [range_text(values) for values in actual_batches]
    batch = batches[0] if batches[0] == batches[1] else " → ".join(batches)
    prefill_steps = [len(trial["prefill_ms"]) for report in reports for trial in report["trials"]]
    detail = f"实际 batch {batch} · Prefill {range_text(prefill_steps)} 次"
    match = FIXED_WORKLOAD.fullmatch(workload)
    if match and int(match[1]) > max(map(max, actual_batches)):
        return f"{match[1]} 请求 · {detail}"
    return detail


def find_font(style):
    try:
        match = subprocess.run(
            ["fc-match", "--format=%{file}\\n%{index}\\n%{lang}",
             f"Noto Sans CJK SC:lang=zh-cn:style={style}"],
            text=True, capture_output=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("需要 Fontconfig 的 fc-match 来查找中文字体") from error
    path, index, languages = match.stdout.split("\n", maxsplit=2)
    if "zh-cn" not in languages.split("|"):
        raise RuntimeError("需要支持简体中文的字体，例如 Noto Sans CJK SC")
    return path, int(index)


def render_table(
    rows, columns, *, title, subtitle, notes, output,
    row_heading="负载", speedup_heading=("Decode 加速比", "按 P50"),
):
    """Draw rows of (label, detail, cells, speedup) with single or paired values."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError("需要 Pillow。可以用本机已安装 Pillow 的 /usr/bin/python3 运行") from error

    scale = 2
    fonts = {False: find_font("Regular"), True: find_font("Bold")}

    @cache
    def font(size, bold=False):
        path, index = fonts[bold]
        return ImageFont.truetype(path, size * scale, index=index)

    def width(value, size, bold=False):
        return font(size, bold).getlength(value) / scale

    def cell_width(value):
        if isinstance(value, str):
            return ceil(width(value, 28, True)) + 32
        first, second = value
        number_width = max(width(first, 26), width(second, 26, True))
        return 2 * ceil(number_width + 23)

    margin, table_top, header_height, row_height = 48, 144, 72, 64
    label_width = max(width(name, 23, True) for name, _, _, _ in rows)
    detail_width = max(width(detail, 17) for _, detail, _, _ in rows)
    widths = [max(224, ceil(max(label_width, detail_width)) + 32)]
    for column, (heading, _, minimum) in enumerate(columns):
        value_width = max(cell_width(values[column]) for _, _, values, _ in rows)
        widths.append(max(minimum, ceil(width(heading, 23, True)) + 28, value_width))
    widths.append(max(200, ceil(max(width(row[3], 28, True) for row in rows)) + 32))

    edges = [margin]
    for column_width in widths:
        edges.append(edges[-1] + column_width)
    centers = [(left + right) // 2 for left, right in zip(edges, edges[1:])]
    right = edges[-1]
    table_bottom = table_top + header_height + row_height * len(rows)
    footer_width = max(width(note, 20) for note in notes)
    canvas_width = max(right - margin, ceil(footer_width), ceil(width(subtitle, 23))) + 2 * margin
    canvas_height = table_bottom + 28 * len(notes) + 28
    img = Image.new("RGB", (canvas_width * scale, canvas_height * scale), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    ink, muted, accent, line = "#142B39", "#4A626F", "#006449", "#D8E3E9"

    def text(x, y, value, size, fill=ink, bold=False, anchor="lm"):
        draw.text((x * scale, y * scale), value, font=font(size, bold), fill=fill, anchor=anchor)

    def rect(left, top, right, bottom, fill):
        draw.rectangle((left * scale, top * scale, right * scale, bottom * scale), fill=fill)

    text(margin, 55, title, 41, bold=True)
    text(margin, 108, subtitle, 23, muted)
    rect(margin, table_top, right, table_top + header_height, "#EDF3F6")
    text(margin + 16, table_top + header_height // 2, row_heading, 25, bold=True)
    headings = [(heading, unit) for heading, unit, _ in columns] + [speedup_heading]
    for x, (heading, unit) in zip(centers[1:], headings):
        text(x, table_top + 25, heading, 23, bold=True, anchor="mm")
        text(x, table_top + 52, unit, 17, muted, anchor="mm")

    for index, (workload, detail, values, speedup) in enumerate(rows):
        y = table_top + header_height + row_height * index
        mid = y + row_height // 2
        rect(margin, y, right, y + row_height, "#FFFFFF" if index % 2 == 0 else "#F7FAFC")
        rect(edges[-2], y, right, y + row_height, "#EAF6F0" if index % 2 == 0 else "#E5F3EC")
        rect(margin, y, right, y, line)
        text(margin + 16, mid - 10 if detail else mid, workload, 23, bold=True)
        if detail:
            text(margin + 16, mid + 16, detail, 17, muted)
        for x, value in zip(centers[1:-1], values):
            if isinstance(value, str):
                text(x, mid, value, 28, accent, bold=True, anchor="mm")
                continue
            first, second = value
            text(x - 17, mid, first, 26, anchor="rm")
            text(x, mid, "→", 19, muted, anchor="mm")
            text(x + 17, mid, second, 26, accent, bold=True)
        text(centers[-1], mid, speedup, 28, accent, bold=True, anchor="mm")

    rect(margin, table_bottom, right, table_bottom, line)
    for index, note in enumerate(notes, start=1):
        text(margin, table_bottom + 28 * index, note, 20, muted)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        draft = Path(temp_dir) / output.name
        img.save(draft, format="PNG", optimize=True)
        draft.replace(output)
