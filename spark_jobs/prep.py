"""
prep.py - Data preparation job (requirement 2.4)

1. reads the uploaded dataset (CSV / JSON / Parquet) from storage
2. computes data measures on the raw data with Spark
3. applies the selected preparation operations
4. computes the same measures again on the prepared data
5. saves the prepared data (Parquet) + the summary to storage

Example:
  spark-submit prep.py --input /data/datasets/ds1/raw/online_retail_II.csv \
      --prepared-out /data/datasets/ds1/prepared \
      --results-out /data/results/job_12 \
      --ops drop_duplicates,drop_missing,retail_clean --dropna-cols "Customer ID"
"""
import argparse
import os

from pyspark.sql import functions as F

from common import (Timer, column_profile, get_spark, normalize_retail,
                    path_size_bytes, read_dataset, retail_sales, save_json,
                    save_table)

OPERATIONS = {
    "drop_duplicates": "Remove duplicate records",
    "drop_missing": "Remove rows with missing values (in the selected columns, or any column)",
    "fill_missing": "Fill missing values (numbers -> median, text -> 'Unknown')",
    "filter": "Keep only rows that match a filter expression",
    "rename": "Rename columns",
    "retail_clean": "Online Retail: standard column names, remove cancelled invoices "
                    "and rows with quantity/price <= 0",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--format", default=None, help="csv, json or parquet (auto if empty)")
    p.add_argument("--prepared-out", required=True)
    p.add_argument("--results-out", required=True)
    p.add_argument("--ops", default="drop_duplicates")
    p.add_argument("--dropna-cols", default="", help="comma separated, empty = all columns")
    p.add_argument("--filter-expr", default="", help="Spark SQL condition, e.g. Quantity > 0")
    p.add_argument("--rename", default="", help="old:new,old2:new2")
    return p.parse_args()


def apply_operations(df, args, ops):
    log = []

    def step(name, new_df, detail=""):
        before = step.rows
        after = new_df.count()
        log.append({"operation": name, "description": OPERATIONS[name], "detail": detail,
                    "rows_before": before, "rows_after": after,
                    "rows_removed": before - after})
        step.rows = after
        return new_df

    step.rows = df.count()

    for op in ops:
        if op == "drop_duplicates":
            df = step(op, df.dropDuplicates())

        elif op == "drop_missing":
            cols = [c.strip() for c in args.dropna_cols.split(",") if c.strip()]
            cols = [c for c in cols if c in df.columns] or None
            df = step(op, df.dropna(subset=cols), f"columns: {cols or 'all'}")

        elif op == "fill_missing":
            num_cols = [c for c, t in df.dtypes if t in ("int", "bigint", "double", "float", "smallint", "decimal")]
            str_cols = [c for c, t in df.dtypes if t == "string"]
            fills = {}
            if num_cols:
                meds = df.select([F.percentile_approx(F.col(f"`{c}`"), 0.5).alias(c)
                                  for c in num_cols]).first().asDict()
                fills.update({c: v for c, v in meds.items() if v is not None})
            fills.update({c: "Unknown" for c in str_cols})
            df = step(op, df.fillna(fills), f"filled {len(fills)} columns")

        elif op == "filter" and args.filter_expr.strip():
            df = step(op, df.filter(args.filter_expr), args.filter_expr)

        elif op == "rename" and args.rename.strip():
            pairs = [p.split(":", 1) for p in args.rename.split(",") if ":" in p]
            for old, new in pairs:
                if old.strip() in df.columns:
                    df = df.withColumnRenamed(old.strip(), new.strip())
            df = step(op, df, ", ".join(f"{o} -> {n}" for o, n in pairs))

        elif op == "retail_clean":
            norm, missing = normalize_retail(df)
            if missing:
                log.append({"operation": op, "description": OPERATIONS[op],
                            "detail": f"skipped - dataset has no columns {missing}",
                            "rows_before": step.rows, "rows_after": step.rows,
                            "rows_removed": 0})
            else:
                df = step(op, retail_sales(norm).drop("revenue"),
                          "renamed columns, removed cancellations and non-positive rows")
    return df, log


def main():
    args = parse_args()
    ops = [o.strip() for o in args.ops.split(",") if o.strip() in OPERATIONS]
    spark = get_spark("prep")
    summary = {"job": "prep", "input": args.input, "operations": ops}

    with Timer() as t_read:
        raw = read_dataset(spark, args.input, args.format)
        raw = raw.cache()
        raw_rows = raw.count()
    print(f"Loaded {raw_rows} rows, {len(raw.columns)} columns")

    with Timer() as t_raw:
        _, raw_profile = column_profile(raw)
        raw_dups = raw_rows - raw.dropDuplicates().count()
    summary["raw"] = {
        "rows": raw_rows,
        "columns": len(raw.columns),
        "size_bytes": path_size_bytes(args.input),
        "size_mb": round(path_size_bytes(args.input) / 1024 / 1024, 2),
        "duplicate_rows": raw_dups,
        "missing_cells": sum(p["missing_count"] for p in raw_profile),
        "partitions": raw.rdd.getNumPartitions(),
        "profile": raw_profile,
    }

    with Timer() as t_ops:
        prepared, op_log = apply_operations(raw, args, ops)
        prepared = prepared.cache()
        prepared_rows = prepared.count()
    summary["operation_log"] = op_log

    with Timer() as t_prep:
        _, prep_profile = column_profile(prepared)
    summary["prepared"] = {
        "rows": prepared_rows,
        "columns": len(prepared.columns),
        "duplicate_rows": prepared_rows - prepared.dropDuplicates().count(),
        "missing_cells": sum(p["missing_count"] for p in prep_profile),
        "profile": prep_profile,
    }

    with Timer() as t_save:
        # parquet does not allow spaces or some symbols in column names
        safe = prepared.toDF(*[c.strip().replace(" ", "_").replace(",", "_")
                               .replace(";", "_").replace("(", "").replace(")", "")
                               for c in prepared.columns])
        safe.write.mode("overwrite").parquet(args.prepared_out)

    import pandas as pd
    save_table(pd.DataFrame(raw_profile), args.results_out, "measures_raw")
    save_table(pd.DataFrame(prep_profile), args.results_out, "measures_prepared")
    save_table(pd.DataFrame(op_log), args.results_out, "operations")
    sample = prepared.limit(100).toPandas()
    save_table(sample.astype(str), args.results_out, "prepared_sample")

    summary["prepared_path"] = args.prepared_out
    summary["timings_seconds"] = {"read": t_read.seconds, "measures_raw": t_raw.seconds,
                                  "operations": t_ops.seconds,
                                  "measures_prepared": t_prep.seconds,
                                  "save": t_save.seconds}
    save_json(os.path.join(args.results_out, "summary.json"), summary)
    print("prep finished:", raw_rows, "->", prepared_rows, "rows")
    spark.stop()


if __name__ == "__main__":
    main()
