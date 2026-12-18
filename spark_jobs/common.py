"""
Shared helpers for the Spark jobs (prep.py and analytics.py).

All paths are plain filesystem paths. On the cloud they point to the
Azure Files share mounted at DATA_ROOT, so everything Spark reads and
writes lives in cloud storage.
"""
import json
import os
import re
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType


def get_spark(app_name):
    spark = SparkSession.builder.appName(app_name).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    # 200 shuffle partitions (the default) is far too many for ~1M rows and makes
    # every groupBy slow; keep it small unless the job was submitted with a value
    if not spark.sparkContext.getConf().contains("spark.sql.shuffle.partitions"):
        spark.conf.set("spark.sql.shuffle.partitions", "16")
    # the job runner reads this line from the log to link the job to the Spark UI
    print(f"SPARK_APP_ID={spark.sparkContext.applicationId}", flush=True)
    return spark


def detect_format(path):
    if os.path.isdir(path):
        # a folder written by Spark (prepared data) is parquet
        return "parquet"
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt"):
        return "csv"
    if ext in (".json", ".jsonl"):
        return "json"
    if ext == ".parquet":
        return "parquet"
    raise ValueError(f"Unsupported file type: {ext} (use CSV, JSON or Parquet)")


def read_dataset(spark, path, fmt=None):
    fmt = fmt or detect_format(path)
    if fmt == "csv":
        df = (spark.read
              .option("header", True)
              .option("inferSchema", True)
              .option("escape", '"')
              .option("multiLine", False)
              .csv(path))
    elif fmt == "json":
        df = spark.read.json(path)
        # a JSON array file ([{...}, {...}]) is read as one corrupt record per line
        if df.columns == ["_corrupt_record"]:
            df = spark.read.option("multiLine", True).json(path)
    else:
        df = spark.read.parquet(path)

    # files saved with utf-8-sig start with a BOM that sticks to the first column name
    clean = [c.replace("\ufeff", "").strip() for c in df.columns]
    if clean != df.columns:
        df = df.toDF(*clean)
    return df


def path_size_bytes(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def is_numeric(df, col):
    return isinstance(df.schema[col].dataType, NumericType)


def column_profile(df):
    """
    Data measures computed by Spark in ONE pass over the data:
    missing count, distinct count, min, max for every column,
    mean / stddev / median for numeric columns.
    """
    total = df.count()
    exprs = []
    numeric_cols = [c for c in df.columns if is_numeric(df, c)]
    for i, c in enumerate(df.columns):
        col = F.col(f"`{c}`")
        missing = col.isNull()
        if dict(df.dtypes)[c] == "string":
            missing = missing | (F.trim(col) == "")
        exprs += [
            F.sum(F.when(missing, 1).otherwise(0)).alias(f"m{i}"),
            F.countDistinct(col).alias(f"d{i}"),
            F.min(col).alias(f"min{i}"),
            F.max(col).alias(f"max{i}"),
        ]
        if c in numeric_cols:
            exprs += [
                F.avg(col).alias(f"avg{i}"),
                F.stddev(col).alias(f"std{i}"),
                F.percentile_approx(col, 0.5, 1000).alias(f"med{i}"),
            ]
    row = df.agg(*exprs).first().asDict() if total else {}

    def num(v, nd=4):
        return None if v is None else round(float(v), nd)

    profile = []
    for i, c in enumerate(df.columns):
        missing = int(row.get(f"m{i}") or 0)
        profile.append({
            "column": c,
            "dtype": dict(df.dtypes)[c],
            "missing_count": missing,
            "missing_pct": round(100.0 * missing / total, 2) if total else 0.0,
            "distinct_count": int(row.get(f"d{i}") or 0),
            "min": None if row.get(f"min{i}") is None else str(row.get(f"min{i}")),
            "max": None if row.get(f"max{i}") is None else str(row.get(f"max{i}")),
            "mean": num(row.get(f"avg{i}")),
            "stddev": num(row.get(f"std{i}")),
            "median": num(row.get(f"med{i}")),
        })
    return total, profile


# ---------------------------------------------------------------------------
# Online Retail specific helpers (used by analytics.py and the retail cleaning op)
# ---------------------------------------------------------------------------
RETAIL_ALIASES = {
    "invoice": "invoice", "invoiceno": "invoice",
    "stockcode": "stock_code", "stock_code": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date", "invoice_date": "invoice_date",
    "price": "price", "unitprice": "price",
    "customerid": "customer_id", "customer_id": "customer_id",
    "country": "country",
}
RETAIL_COLUMNS = ["invoice", "stock_code", "description", "quantity",
                  "invoice_date", "price", "customer_id", "country"]


def _key(name):
    return re.sub(r"[^a-z0-9_]", "", name.lower().replace(" ", ""))


def normalize_retail(df):
    """Rename Online Retail / Online Retail II columns to snake_case and fix types."""
    for c in df.columns:
        new = RETAIL_ALIASES.get(_key(c))
        if new and new != c:
            df = df.withColumnRenamed(c, new)
    missing = [c for c in RETAIL_COLUMNS if c not in df.columns]
    if missing:
        return df, missing

    date_str = F.col("invoice_date").cast("string")
    df = (df
          .withColumn("invoice", F.col("invoice").cast("string"))
          .withColumn("stock_code", F.upper(F.trim(F.col("stock_code").cast("string"))))
          .withColumn("description", F.trim(F.col("description").cast("string")))
          .withColumn("quantity", F.col("quantity").cast("string").try_cast("int"))
          .withColumn("price", F.col("price").cast("string").try_cast("double"))
          .withColumn("customer_id",
                      F.col("customer_id").cast("string").try_cast("double")
                      .cast("long").cast("string"))
          .withColumn("invoice_date", F.coalesce(
              F.col("invoice_date").cast("string").try_cast("timestamp"),
              F.try_to_timestamp(date_str, F.lit("yyyy-MM-dd HH:mm:ss")),
              F.try_to_timestamp(date_str, F.lit("M/d/yyyy H:mm")),
              F.try_to_timestamp(date_str, F.lit("d/M/yyyy H:mm")),
          )))
    return df, []


def retail_sales(df):
    """Valid sales lines only: no cancellations, positive quantity and price."""
    return (df
            .filter(~F.col("invoice").startswith("C"))
            .filter((F.col("quantity") > 0) & (F.col("price") > 0))
            .filter(F.col("invoice_date").isNotNull())
            .withColumn("revenue", F.round(F.col("quantity") * F.col("price"), 2)))


# ---------------------------------------------------------------------------
# saving results
# ---------------------------------------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path, obj):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def save_table(pdf, out_dir, name):
    """Small result tables are saved as CSV so the UI and users can open them directly."""
    ensure_dir(out_dir)
    path = os.path.join(out_dir, f"{name}.csv")
    pdf.to_csv(path, index=False)
    return path


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self.start, 3)
