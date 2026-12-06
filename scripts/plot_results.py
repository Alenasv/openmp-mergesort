import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]


def read_results(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    baselines = {int(row["size"]): float(row["median_seconds"])
                 for row in rows if row["implementation"] == "sequential"}
    return [row for row in rows if row["implementation"] == "parallel"], baselines


def save(fig, ax, filename):
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / filename, dpi=250, facecolor="white")
    plt.close(fig)


def scaling_plots(rows, baselines):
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
        for size in sizes:
            series = sorted((row for row in rows if int(row["size"]) == size),
                            key=lambda row: int(row["actual_threads"]))
            x = [int(row["actual_threads"]) for row in series]
            y = [float(row[metric]) * scale for row in series]
            low, high = intervals(series, metric, scale, baselines[size])
            line, = ax.plot(x, y, marker="o", label=f"{size:,}".replace(",", " "))
            ax.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
        if metric == "median_seconds":
            ax.set_yscale("log")
        if metric == "speedup":
            ax.plot(ticks, ticks, "--", color="0.35", label="Идеальное ускорение")
        if metric == "efficiency":
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.axhline(100, linestyle="--", color="0.35", label="100%")
        ax.set(title=title, xlabel="Фактическое число потоков", ylabel=ylabel, xticks=ticks)
        ax.legend(title="Число элементов")
        save(fig, ax, filename)


def intervals(rows, metric, scale, baseline):
    q1 = [float(row["q1_seconds"]) for row in rows]
    q3 = [float(row["q3_seconds"]) for row in rows]
    if metric == "median_seconds":
        return [value * scale for value in q1], [value * scale for value in q3]
    factors = [baseline * scale / (int(row["actual_threads"]) if metric == "efficiency" else 1)
               for row in rows]
    return ([factor / value for factor, value in zip(factors, q3)],
            [factor / value for factor, value in zip(factors, q1)])


def cutoff_plot(rows, baseline):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for threads in sorted({int(row["actual_threads"]) for row in rows}):
        series = sorted((row for row in rows if int(row["actual_threads"]) == threads),
                        key=lambda row: int(row["cutoff"]))
        x = [int(row["cutoff"]) for row in series]
        y = [float(row["median_seconds"]) * 1000 for row in series]
        low, high = intervals(series, "median_seconds", 1000, baseline)
        line, = ax.plot(x, y, marker="o", label=f"Потоков: {threads}")
        ax.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
    ax.axhline(baseline * 1000, linestyle="--", color="0.35",
               label="Последовательная медиана")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted({int(row["cutoff"]) for row in rows})))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    ax.tick_params(axis="x", labelrotation=30)
    ax.set(title="Время сортировки при разных порогах",
           xlabel="Порог cutoff, элементов", ylabel="Медианное время, мс")
    ax.legend()
    save(fig, ax, "cutoff.png")


if __name__ == "__main__":
    scaling, scaling_baselines = read_results("scaling.csv")
    granularity, granularity_baselines = read_results("granularity.csv")
    if not scaling or not granularity:
        raise SystemExit("В CSV отсутствуют результаты параллельной сортировки.")
    (ROOT / "plots").mkdir(exist_ok=True)
    scaling_plots(scaling, scaling_baselines)
    cutoff_plot(granularity, granularity_baselines[int(granularity[0]["size"])])
