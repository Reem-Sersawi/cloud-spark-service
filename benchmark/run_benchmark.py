"""
Performance evaluation (section 3 of the project).

Runs the same Spark tasks on the same data with the same parameters using
1, 2, 4 and 8 workers (executors with 1 core each), several times per configuration,
and saves every measurement to benchmark/benchmark_raw.csv.

Run on the cloud (container) after the cluster is started:
  python benchmark/run_benchmark.py --input /data/datasets/<id>/prepared --scale-factor 3

If it stops in the middle, run the same command again: finished runs are skipped.
Then:  python benchmark/analyze_benchmark.py
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "app"))
import settings  # noqa: E402  (reads .env)

# results go to BENCH_DIR (set by the web app to a folder in cloud storage), else next to this file
OUT_DIR = os.environ.get("BENCH_DIR") or HERE
os.makedirs(OUT_DIR, exist_ok=True)
RAW_CSV = os.path.join(OUT_DIR, "benchmark_raw.csv")
FIELDS = ["workers", "run", "task", "seconds", "load_seconds", "wall_seconds",
          "rows_used", "scale_factor", "timestamp"]


def spark_submit():
    found = shutil.which("spark-submit")
    if found:
        return found
    import pyspark
    return os.path.join(os.path.dirname(pyspark.__file__), "bin", "spark-submit")


def done_runs():
    if not os.path.exists(RAW_CSV):
        return set()
    with open(RAW_CSV) as f:
        return {(int(r["workers"]), int(r["run"])) for r in csv.DictReader(f)}


def run_once(args, workers, out_dir):
    cmd = [spark_submit(), "--master", args.master,
           "--name", f"benchmark-{workers}w",
           "--conf", "spark.log.level=WARN",
           "--conf", f"spark.cores.max={workers}",
           "--conf", "spark.executor.cores=1",
           "--conf", f"spark.executor.memory={args.executor_memory}",
           "--conf", f"spark.sql.shuffle.partitions={args.partitions}",
           "--conf", "spark.dynamicAllocation.enabled=false",
           "--driver-memory", args.driver_memory,
           "--py-files", os.path.join(PROJECT, "spark_jobs", "common.py"),
           os.path.join(PROJECT, "spark_jobs", "analytics.py"),
           "--input", args.input, "--results-out", out_dir,
           "--tasks", args.tasks, "--scale-factor", str(args.scale_factor),
           "--partitions", str(args.partitions),
           "--k-min", str(args.k), "--k-max", str(args.k),
           "--min-support", str(args.min_support)]
    env = dict(os.environ, PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable)
    start = time.time()
    with open(os.path.join(out_dir, "spark.log"), "w") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    wall = round(time.time() - start, 2)
    if code != 0:
        raise RuntimeError(f"spark-submit failed, see {out_dir}/spark.log")
    with open(os.path.join(out_dir, "summary.json")) as f:
        return json.load(f), wall


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="prepared data folder or raw file")
    p.add_argument("--master", default=settings.SPARK_MASTER)
    p.add_argument("--tasks", default="timeseries,kmeans,fpgrowth")
    p.add_argument("--workers", default="1,2,4,8")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--scale-factor", type=int, default=3)
    p.add_argument("--partitions", type=int, default=32)
    p.add_argument("--k", type=int, default=4, help="fixed k so every run does the same work")
    p.add_argument("--min-support", type=float, default=0.01)
    p.add_argument("--executor-memory", default="1g")
    p.add_argument("--driver-memory", default="2g")
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()

    workers_list = [int(w) for w in args.workers.split(",")]
    runs_dir = os.path.join(OUT_DIR, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    finished = done_runs()
    new_file = not os.path.exists(RAW_CSV)

    if not args.no_warmup and not finished:
        print("Warm-up run (not recorded) ...", flush=True)
        warm = os.path.join(runs_dir, "warmup")
        os.makedirs(warm, exist_ok=True)
        run_once(args, max(workers_list), warm)

    with open(RAW_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for run in range(1, args.runs + 1):          # rounds, so slow-downs hit every size
            for workers in workers_list:
                if (workers, run) in finished:
                    continue
                out = os.path.join(runs_dir, f"w{workers}_r{run}")
                os.makedirs(out, exist_ok=True)
                print(f"workers={workers} run={run} ...", end=" ", flush=True)
                summary, wall = run_once(args, workers, out)
                t = summary["timings_seconds"]
                for task in args.tasks.split(","):
                    writer.writerow({"workers": workers, "run": run, "task": task,
                                     "seconds": t.get(task), "load_seconds": t.get("load"),
                                     "wall_seconds": wall, "rows_used": summary["rows_used"],
                                     "scale_factor": args.scale_factor,
                                     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
                f.flush()
                print(", ".join(f"{k}={t.get(k)}s" for k in args.tasks.split(",")),
                      f"| total {wall}s", flush=True)
    print(f"\nSaved measurements to {RAW_CSV}")
    print("Next: python benchmark/analyze_benchmark.py")


if __name__ == "__main__":
    main()
