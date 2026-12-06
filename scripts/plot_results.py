import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]


def read_results(filename, implementations=("parallel",)):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    baselines = {int(row["size"]): float(row["median_seconds"])
                 for row in rows if row["implementation"] == "sequential"}
    return [row for row in rows if row["implementation"] in implementations], baselines


def save(fig, ax, filename):
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / filename, dpi=250, facecolor="white")
    plt.close(fig)


def scaling_plots(rows, baselines, comparison=False):
    sizes = sorted({int(row["size"]) for row in rows})
    ticks = sorted({int(row["actual_threads"]) for row in rows})
    metrics = [
        ("median_seconds", "Время сортировки", "Медианное время, мс", 1000, "time.png"),
        ("speedup", "Ускорение сортировки", "Ускорение", 1, "speedup.png"),
        ("efficiency", "Эффективность распараллеливания", "Эффективность", 100,
         "efficiency.png"),
    ]
    for metric, title, ylabel, scale, filename in metrics:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        implementations = [("parallel", "С задачами", "-", "o")]
        if comparison:
            implementations = [("parallel", "Последовательное слияние", "-", "o"),
                               ("pmerge_sort", "P-MERGE-SORT", "--", "s")]
        for index, size in enumerate(sizes):
            for implementation, name, style, marker in implementations:
                series = sorted((row for row in rows if int(row["size"]) == size
                                 and row["implementation"] == implementation),
                                key=lambda row: int(row["actual_threads"]))
                if not series:
                    continue
                x = [int(row["actual_threads"]) for row in series]
                y = [float(row[metric]) * scale for row in series]
                low, high = intervals(series, metric, scale, baselines[size])
                label = f"{size:,}".replace(",", " ")
                if comparison:
                    label = f"{label} · {name}"
                line, = ax.plot(x, y, color=f"C{index}", linestyle=style,
                                marker=marker, label=label)
                ax.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
        if metric == "median_seconds":
            ax.set_yscale("log")
        if metric == "speedup":
            ax.plot(ticks, ticks, "--", color="0.35", label="Идеальное ускорение")
        if metric == "efficiency":
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.axhline(100, linestyle="--", color="0.35", label="100%")
        ax.set(title=title, xlabel="Фактическое число потоков", ylabel=ylabel, xticks=ticks)
        if comparison and metric == "median_seconds":
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        else:
            ax.legend(title="Число элементов")
        save(fig, ax, f"merge_{filename}" if comparison else filename)


def intervals(rows, metric, scale, baseline):
    q1 = [float(row["q1_seconds"]) for row in rows]
    q3 = [float(row["q3_seconds"]) for row in rows]
    if metric == "median_seconds":
        return [value * scale for value in q1], [value * scale for value in q3]
    factors = [baseline * scale / (int(row["actual_threads"]) if metric == "efficiency" else 1)
               for row in rows]
    return ([factor / value for factor, value in zip(factors, q3)],
            [factor / value for factor, value in zip(factors, q1)])


def cutoff_plot(rows, baseline, merge=False):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    cutoff_key = "merge_cutoff" if merge else "cutoff"
    for threads in sorted({int(row["actual_threads"]) for row in rows}):
        series = sorted((row for row in rows if int(row["actual_threads"]) == threads),
                        key=lambda row: int(row[cutoff_key]))
        x = [int(row[cutoff_key]) for row in series]
        y = [float(row["median_seconds"]) * 1000 for row in series]
        low, high = intervals(series, "median_seconds", 1000, baseline)
        line, = ax.plot(x, y, marker="o", label=f"Потоков: {threads}")
        ax.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
    ax.axhline(baseline * 1000, linestyle="--", color="0.35",
               label="Последовательная медиана")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted({int(row[cutoff_key]) for row in rows})))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    ax.tick_params(axis="x", labelrotation=30)
    title = "Влияние порога слияния на P-MERGE-SORT" if merge else "Время сортировки при разных порогах"
    ax.set(title=title, xlabel=f"Порог {cutoff_key}, элементов", ylabel="Медианное время, мс")
    ax.legend()
    save(fig, ax, "merge_cutoff.png" if merge else "cutoff.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Построение графиков из результатов экспериментов")
    parser.add_argument("--merge-only", action="store_true", help="построить только графики P-MERGE")
    merge = parser.parse_args().merge_only
    try:
        if merge:
            scaling, scaling_baselines = read_results("merge_comparison.csv", ("parallel", "pmerge_sort"))
            granularity, granularity_baselines = read_results("merge_granularity.csv", ("pmerge_sort",))
        else:
            scaling, scaling_baselines = read_results("scaling.csv")
            granularity, granularity_baselines = read_results("granularity.csv")
    except FileNotFoundError as error:
        raise SystemExit(f"Не найден файл результатов: {error.filename}") from error
    if not scaling or not granularity:
        raise SystemExit("В CSV отсутствуют результаты параллельной сортировки.")
    (ROOT / "plots").mkdir(exist_ok=True)
    scaling_plots(scaling, scaling_baselines, comparison=merge)
    cutoff_plot(granularity, granularity_baselines[int(granularity[0]["size"])], merge=merge)
