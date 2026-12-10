"""Generate seminar-ready charts from the TriviaQA Cell 7 results CSV."""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


SELECTED_METHOD = "AgentRouter (K selected on val)"
FIXED_K_PATTERN = re.compile(r"AgentRouter \(K=(\d+)\)")
SCORE_COLUMNS = ("F1_mean_pct", "EM_mean_pct")
DEVIATION_COLUMNS = ("F1_std_pct", "EM_std_pct")
METRIC_NAMES = ("F1 (%)", "Exact Match (%)")
METRIC_COLORS = ("#285CA5", "#097568")
INK = "#172C44"
MUTED = "#4C6175"
GRID = "#DDE5ED"
INPUT_COLUMNS = {"Method", "Num_runs", *SCORE_COLUMNS, *DEVIATION_COLUMNS}


@dataclass(frozen=True)
class Result:
    method: str
    means: tuple[float, float]
    deviations: tuple[float, float]
    runs: int


def read_results(path: Path) -> list[Result]:
    results = []
    seen_methods = set()
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = INPUT_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV thiếu cột {', '.join(sorted(missing))}.")
        for row in reader:
            method = (row["Method"] or "").strip()
            if not method or method in seen_methods:
                raise ValueError(f"Tên phương pháp trống hoặc trùng ở dòng {reader.line_num}.")
            try:
                means = tuple(float(row[column]) for column in SCORE_COLUMNS)
                deviations = tuple(float(row[column]) for column in DEVIATION_COLUMNS)
                runs = int(row["Num_runs"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"Giá trị thống kê không hợp lệ cho {method}.") from error
            if (
                not all(0 <= value <= 100 for value in means)
                or not all(math.isfinite(value) and value >= 0 for value in deviations)
                or runs < 1
            ):
                raise ValueError(f"Điểm, độ lệch chuẩn hoặc số lượt chạy ngoài phạm vi cho {method}.")
            results.append(Result(method, means, deviations, runs))
            seen_methods.add(method)
    if not results:
        raise ValueError("CSV chưa có dòng kết quả.")
    return results


def save_chart(fig, output_path: Path, title: str, subtitle: str, note: str) -> None:
    fig.text(0.06, 0.923, title, fontsize=24, fontweight="bold", color=INK)
    fig.text(0.06, 0.866, subtitle, fontsize=12, color=MUTED)
    fig.text(0.06, 0.055, note, fontsize=10, color=MUTED, linespacing=1.45)
    fig.savefig(output_path, dpi=210, facecolor="white")
    plt.close(fig)


def plot_methods(results: list[Result], output_path: Path, source_name: str) -> None:
    methods = [result for result in results if not FIXED_K_PATTERN.fullmatch(result.method)]
    methods.sort(key=lambda result: (result.method == "Oracle", -result.means[0]))
    names = {
        SELECTED_METHOD: "AgentRouter (K chọn trên validation)",
        "Oracle": "Oracle (tham chiếu)",
    }
    labels = [names.get(result.method, result.method) for result in methods]
    positions = list(range(len(methods)))
    upper = max(
        mean + deviation
        for result in methods
        for mean, deviation in zip(result.means, result.deviations)
    )
    axis_max = max(10, math.ceil((upper + 7) / 10) * 10)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.273, right=0.963, top=0.795, bottom=0.17, wspace=0.17)
    for metric, ax in enumerate(axes):
        ax.set_title(METRIC_NAMES[metric], loc="left", fontsize=14, fontweight="bold", pad=9)
        ax.set_xlim(0, axis_max)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(axis="both", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        for position, result in enumerate(methods):
            mean = result.means[metric]
            deviation = result.deviations[metric] if result.runs > 1 else 0.0
            selected = result.method == SELECTED_METHOD
            oracle = result.method == "Oracle"
            bar_color = METRIC_COLORS[metric] if selected else "#AFC0D0"
            ax.barh(
                position, mean, height=0.55, color="white" if oracle else bar_color,
                edgecolor=MUTED if oracle else bar_color, hatch="//" if oracle else None,
                xerr=deviation if result.runs > 1 else None,
                error_kw={"ecolor": INK, "elinewidth": 1.5, "capsize": 4},
            )
            ax.annotate(
                f"{mean:.2f}", (mean + deviation, position), xytext=(6, 0),
                textcoords="offset points", va="center",
                fontweight="bold" if selected else "normal", color=INK,
            )
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", labelleft=False)
    save_chart(
        fig, output_path,
        "Kết quả TriviaQA theo phương pháp",
        "AgentRouter chọn K trên tập validation. F1 và EM đo trên tập test.",
        f"Thanh sai số là ±1 độ lệch chuẩn ở các phương pháp có nhiều lượt chạy.\nNguồn dữ liệu {source_name}",
    )


def plot_top_k(fixed: list[tuple[int, Result]], selected: Result, output_path: Path, source_name: str) -> None:
    ordered = sorted(fixed, key=lambda item: item[0])
    labels = [f"K = {k}" for k, _ in ordered] + ["K chọn trên\nvalidation"]
    results = [result for _, result in ordered] + [selected]
    positions = list(range(len(results)))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.082, right=0.959, top=0.792, bottom=0.22, wspace=0.24)
    for metric, ax in enumerate(axes):
        means = [result.means[metric] for result in results]
        errors = [result.deviations[metric] if result.runs > 1 else 0.0 for result in results]
        color = METRIC_COLORS[metric]
        ax.set_title(METRIC_NAMES[metric], loc="left", fontsize=14, fontweight="bold", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.axvspan(positions[-1] - 0.48, positions[-1] + 0.49, color="#EDF4F9", zorder=0)
        ax.errorbar(
            positions[:-1], means[:-1], yerr=errors[:-1], fmt="o",
            color=color, capsize=4, markersize=7, linewidth=1.5,
        )
        ax.errorbar(
            positions[-1], means[-1], yerr=errors[-1], fmt="D",
            color=color, capsize=4, markersize=8, linewidth=1.6,
        )
        for position, mean, error in zip(positions, means, errors):
            ax.annotate(
                f"{mean:.2f}", (position, mean + error), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=10, color=INK,
                fontweight="bold" if position == positions[-1] else "normal",
            )
        low = min(mean - error for mean, error in zip(means, errors))
        high = max(mean + error for mean, error in zip(means, errors))
        padding = max((high - low) * 0.24, 0.75)
        ax.set_ylim(min(100, max(0, low - padding)), high + padding)
        ax.set_xlim(-0.56, positions[-1] + 0.56)
        ax.set_xticks(positions, labels)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="both", length=0, labelsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    seed_range = {result.runs for result in results}
    run_count = seed_range.pop() if len(seed_range) == 1 else None
    subtitle = "K là số agent được dùng để tổng hợp câu trả lời. Điểm đo trên tập test."
    uncertainty = "Chấm biểu diễn trung bình, thanh sai số biểu diễn ±1 độ lệch chuẩn."
    if run_count and run_count > 1:
        uncertainty = f"Trung bình qua {run_count} seed. Thanh sai số biểu diễn ±1 độ lệch chuẩn."
    save_chart(
        fig, output_path, "F1 và EM của AgentRouter theo K", subtitle,
        f"{uncertainty}\nNguồn dữ liệu {source_name}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ F1 và EM từ CSV kết quả TriviaQA.")
    parser.add_argument("csv_path", type=Path, help="Đường dẫn đến final_results.csv của Cell 7.")
    parser.add_argument("--output-dir", type=Path, default=Path("triviaqa_charts"))
    args = parser.parse_args()
    try:
        results = read_results(args.csv_path)
        selected = next((result for result in results if result.method == SELECTED_METHOD), None)
        fixed = []
        for result in results:
            match = FIXED_K_PATTERN.fullmatch(result.method)
            if match:
                fixed.append((int(match.group(1)), result))
        if selected is None or not fixed:
            raise ValueError("CSV cần có AgentRouter chọn K trên validation và ít nhất một K cố định.")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        args.output_dir / "triviaqa_method_comparison.png",
        args.output_dir / "triviaqa_top_k.png",
    ]
    plot_methods(results, outputs[0], args.csv_path.name)
    plot_top_k(fixed, selected, outputs[1], args.csv_path.name)
    print(f"AgentRouter ({selected.runs} lượt chạy)")
    for metric, mean, deviation in zip(METRIC_NAMES, selected.means, selected.deviations):
        print(f"  {metric} {mean:.2f} ± {deviation:.2f}")
    for path in outputs:
        print(path.resolve())


if __name__ == "__main__":
    main()
