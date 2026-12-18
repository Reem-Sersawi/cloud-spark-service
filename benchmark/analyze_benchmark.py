"""
Builds the performance results from benchmark_raw.csv:
  benchmark_results.csv / benchmark_results.md  - table with median time, speedup, efficiency
  chart_execution_time.png, chart_speedup.png   - charts for the report

speedup(N)    = T(1 worker) / T(N workers)
efficiency(N) = speedup(N) / N
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.environ.get("BENCH_DIR") or os.path.dirname(os.path.abspath(__file__))
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def build_table(raw):
    raw = raw.copy()
    # "end_to_end" = whole spark-submit (JVM start, reading data, all tasks)
    e2e = raw.drop_duplicates(["workers", "run"])[["workers", "run", "wall_seconds"]]
    e2e = e2e.rename(columns={"wall_seconds": "seconds"}).assign(task="end_to_end")
    data = pd.concat([raw[["workers", "run", "task", "seconds"]], e2e])

    g = data.groupby(["task", "workers"])["seconds"]
    table = pd.DataFrame({
        "runs": g.count(),
        "run_times_s": g.apply(lambda s: " / ".join(f"{v:.1f}" for v in s)),
        "mean_s": g.mean().round(2),
        "median_s": g.median().round(2),
        "std_s": g.std().round(2),
    }).reset_index()
    base = table[table["workers"] == table["workers"].min()].set_index("task")["median_s"]
    table["speedup"] = (table["task"].map(base) / table["median_s"]).round(2)
    table["efficiency"] = (table["speedup"] / table["workers"]).round(2)
    order = list(raw["task"].drop_duplicates()) + ["end_to_end"]
    table["task"] = pd.Categorical(table["task"], order, ordered=True)
    return table.sort_values(["task", "workers"]).reset_index(drop=True)


def style(ax, title, ylabel, workers):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    ax.set_xlabel("Number of workers (executors, 1 core each)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(workers)
    ax.set_xticklabels([str(w) for w in workers])
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def chart(table, value, title, ylabel, path, ideal=False):
    tasks = [t for t in table["task"].cat.categories if t != "end_to_end"]
    workers = sorted(table["workers"].unique())
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    if ideal:
        ax.plot(workers, workers, linestyle="--", color="#999999", linewidth=1.5,
                label="ideal (linear) speedup")
    for i, task in enumerate(tasks):
        t = table[table["task"] == task]
        ax.plot(t["workers"], t[value], marker="o", markersize=8, linewidth=2,
                color=COLORS[i % len(COLORS)], label=task,
                markeredgecolor="white", markeredgewidth=1.5)
        last = t.iloc[-1]
        ax.annotate(f"{last[value]:.2f}" if ideal else f"{last[value]:.1f}s",
                    (last["workers"], last[value]), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=9, color=INK)
    style(ax, title, ylabel, workers)
    if not ideal:
        ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    raw = pd.read_csv(os.path.join(HERE, "benchmark_raw.csv"))
    table = build_table(raw)
    table.to_csv(os.path.join(HERE, "benchmark_results.csv"), index=False)
    with open(os.path.join(HERE, "benchmark_results.md"), "w") as f:
        f.write(table.to_markdown(index=False))
    chart(table, "median_s", "Execution time by cluster size (median of runs)",
          "Execution time (seconds)", os.path.join(HERE, "chart_execution_time.png"))
    chart(table, "speedup", "Speedup compared with 1 worker", "Speedup  T(1) / T(N)",
          os.path.join(HERE, "chart_speedup.png"), ideal=True)
    print(table.to_string(index=False))
    print("\nSaved benchmark_results.csv, benchmark_results.md and the two charts in", HERE)


if __name__ == "__main__":
    main()
