"""
analytics.py - Spark analytics and machine learning tasks (requirement 2.5)

Tasks (choose with --tasks, comma separated):
  classification  supervised   : predict if a customer buys again in the next N days
                                 (Random Forest vs Logistic Regression, Spark MLlib)
  kmeans          unsupervised : customer segmentation with K-Means on RFM features
  fpgrowth        extra task 1 : association rules between products (market basket)
  timeseries      extra task 2 : time-based aggregation (monthly sales, weekday/hour,
                                 top countries and products)

Every task writes its tables (CSV) to --results-out and its key numbers to summary.json.

Example:
  spark-submit analytics.py --input /data/datasets/ds1/prepared \
      --results-out /data/results/job_13 --tasks classification,kmeans,fpgrowth,timeseries
"""
import argparse
from datetime import timedelta
import os

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (BinaryClassificationEvaluator, ClusteringEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.fpm import FPGrowth
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import (Timer, get_spark, normalize_retail, read_dataset, retail_sales,
                    save_json, save_table)

ALL_TASKS = ["classification", "kmeans", "fpgrowth", "timeseries"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--format", default=None)
    p.add_argument("--results-out", required=True)
    p.add_argument("--tasks", default=",".join(ALL_TASKS))
    p.add_argument("--label-days", type=int, default=90)
    p.add_argument("--k-min", type=int, default=3)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--min-support", type=float, default=0.01)
    p.add_argument("--min-confidence", type=float, default=0.3)
    p.add_argument("--scale-factor", type=int, default=1,
                   help="copy the data N times with new invoice/customer ids (for benchmarks)")
    p.add_argument("--partitions", type=int, default=0,
                   help="repartition the input (0 = keep Spark default)")
    p.add_argument("--save-full", action="store_true",
                   help="also save the full predictions / segments as parquet")
    return p.parse_args()


def scale_up(df, factor):
    """Make the dataset N times bigger. Each copy gets new invoice and customer ids,
    so the copies behave like extra customers and orders, not duplicates."""
    if factor <= 1:
        return df
    copies = df.sparkSession.range(factor).withColumnRenamed("id", "copy")
    return (df.crossJoin(copies)
            .withColumn("invoice", F.concat_ws("-", "invoice", F.col("copy").cast("string")))
            .withColumn("customer_id", F.when(
                F.col("customer_id").isNotNull(),
                F.concat_ws("-", "customer_id", F.col("copy").cast("string"))))
            .drop("copy"))


def customer_rfm(sales, ref_date):
    """Recency / Frequency / Monetary + a few more features per customer."""
    return (sales.filter(F.col("customer_id").isNotNull())
            .groupBy("customer_id")
            .agg(F.datediff(F.lit(ref_date), F.max("invoice_date")).alias("recency_days"),
                 F.datediff(F.lit(ref_date), F.min("invoice_date")).alias("tenure_days"),
                 F.countDistinct("invoice").alias("frequency"),
                 F.round(F.sum("revenue"), 2).alias("monetary"),
                 F.countDistinct("stock_code").alias("distinct_products"),
                 F.sum("quantity").alias("total_items"),
                 F.first("country").alias("country"))
            .withColumn("avg_order_value", F.round(F.col("monetary") / F.col("frequency"), 2))
            .withColumn("items_per_order", F.round(F.col("total_items") / F.col("frequency"), 2))
            .withColumn("is_uk", (F.col("country") == "United Kingdom").cast("double")))


# ---------------------------------------------------------------------------
# Task 1: supervised learning (classification)
# ---------------------------------------------------------------------------
def task_classification(sales, args, out):
    max_date = sales.agg(F.max("invoice_date")).first()[0]
    cutoff = max_date - timedelta(days=args.label_days)

    history = sales.filter(F.col("invoice_date") < F.lit(cutoff))
    future_buyers = (sales.filter(F.col("invoice_date") >= F.lit(cutoff))
                     .filter(F.col("customer_id").isNotNull())
                     .select("customer_id").distinct()
                     .withColumn("label", F.lit(1.0)))

    data = (customer_rfm(history, cutoff)
            .join(future_buyers, "customer_id", "left")
            .fillna({"label": 0.0}))

    features = ["recency_days", "tenure_days", "frequency", "monetary",
                "distinct_products", "avg_order_value", "items_per_order", "is_uk"]
    data = data.dropna(subset=features).cache()
    train, test = data.randomSplit([0.8, 0.2], seed=42)

    assembler = VectorAssembler(inputCols=features, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features")
    models = {
        "Random Forest": RandomForestClassifier(labelCol="label", featuresCol="features",
                                                numTrees=60, maxDepth=6, seed=42),
        "Logistic Regression": LogisticRegression(labelCol="label", featuresCol="features",
                                                  maxIter=50),
    }

    auc_eval = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    metric_rows, fitted = [], {}
    for name, algo in models.items():
        model = Pipeline(stages=[assembler, scaler, algo]).fit(train)
        pred = model.transform(test).cache()
        row = {"model": name, "auc": auc_eval.evaluate(pred)}
        for m in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
            row[m] = MulticlassClassificationEvaluator(labelCol="label", metricName=m).evaluate(pred)
        metric_rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        fitted[name] = (model, pred)

    best = max(metric_rows, key=lambda r: r["auc"])["model"]
    model, pred = fitted[best]

    cm = (pred.groupBy("label", "prediction").count().toPandas()
          .sort_values(["label", "prediction"]))
    rf = fitted["Random Forest"][0].stages[-1]
    importance = (pd.DataFrame({"feature": features,
                                "importance": [round(float(x), 4) for x in rf.featureImportances]})
                  .sort_values("importance", ascending=False))
    sample = (pred.select("customer_id", "recency_days", "frequency", "monetary", "label",
                          "prediction",
                          F.round(vector_to_array("probability")[1], 4).alias("prob_buy_again"))
              .limit(200).toPandas())

    save_table(pd.DataFrame(metric_rows), out, "classification_metrics")
    save_table(importance, out, "classification_feature_importance")
    save_table(cm, out, "classification_confusion_matrix")
    save_table(sample, out, "classification_predictions_sample")
    if args.save_full:
        pred.select("customer_id", "label", "prediction").write.mode("overwrite") \
            .parquet(os.path.join(out, "classification_predictions"))

    positives = data.filter("label = 1").count()
    total = data.count()
    return {
        "title": "Repeat-purchase prediction (supervised classification)",
        "operation": f"Customer features from purchases before {cutoff:%Y-%m-%d}; "
                     f"label = customer buys again in the last {args.label_days} days. "
                     "Random Forest and Logistic Regression (Spark MLlib), 80/20 split.",
        "cutoff_date": str(cutoff.date()),
        "customers": total,
        "positive_share_pct": round(100 * positives / total, 2) if total else 0,
        "train_rows": train.count(),
        "test_rows": test.count(),
        "best_model": best,
        "metrics": metric_rows,
        "top_features": importance.head(3)["feature"].tolist(),
    }


# ---------------------------------------------------------------------------
# Task 2: unsupervised learning (K-Means)
# ---------------------------------------------------------------------------
def task_kmeans(sales, args, out):
    ref_date = sales.agg(F.max("invoice_date")).first()[0] + timedelta(days=1)
    rfm = customer_rfm(sales, ref_date).filter(F.col("monetary") > 0)
    # log scale because spending and frequency are very skewed
    rfm = (rfm.withColumn("log_recency", F.log1p("recency_days"))
              .withColumn("log_frequency", F.log1p("frequency"))
              .withColumn("log_monetary", F.log1p("monetary")))
    assembler = VectorAssembler(inputCols=["log_recency", "log_frequency", "log_monetary"],
                                outputCol="raw_features")
    scaled = Pipeline(stages=[assembler, StandardScaler(inputCol="raw_features",
                                                        outputCol="features",
                                                        withMean=True)]) \
        .fit(rfm).transform(rfm).cache()

    evaluator = ClusteringEvaluator(featuresCol="features")
    k_rows, best = [], None
    for k in range(args.k_min, args.k_max + 1):
        model = KMeans(k=k, seed=42, featuresCol="features").fit(scaled)
        sil = evaluator.evaluate(model.transform(scaled))
        k_rows.append({"k": k, "silhouette": round(sil, 4),
                       "wssse": round(model.summary.trainingCost, 2)})
        if best is None or sil > best[1]:
            best = (k, sil, model)

    k, sil, model = best
    clustered = model.transform(scaled).withColumnRenamed("prediction", "cluster")
    profile = (clustered.groupBy("cluster")
               .agg(F.count("*").alias("customers"),
                    F.round(F.avg("recency_days"), 1).alias("avg_recency_days"),
                    F.round(F.avg("frequency"), 1).alias("avg_frequency"),
                    F.round(F.avg("monetary"), 1).alias("avg_monetary"),
                    F.round(F.sum("monetary"), 0).alias("total_revenue"))
               .orderBy("cluster").toPandas())
    profile["share_pct"] = (100 * profile["customers"] / profile["customers"].sum()).round(2)
    profile["segment"] = name_segments(profile)

    save_table(pd.DataFrame(k_rows), out, "kmeans_k_selection")
    save_table(profile, out, "kmeans_cluster_profile")
    save_table(clustered.select("customer_id", "recency_days", "frequency", "monetary",
                                "cluster").limit(500).toPandas(),
               out, "kmeans_customers_sample")
    if args.save_full:
        clustered.select("customer_id", "recency_days", "frequency", "monetary", "cluster") \
            .write.mode("overwrite").parquet(os.path.join(out, "kmeans_segments"))

    return {
        "title": "Customer segmentation (unsupervised K-Means on RFM)",
        "operation": f"Recency, Frequency, Monetary per customer (log + standard scaled); "
                     f"K-Means tried k={args.k_min}..{args.k_max}, best k chosen by silhouette.",
        "customers": int(profile["customers"].sum()),
        "best_k": k,
        "silhouette": round(sil, 4),
        "segments": profile[["cluster", "segment", "customers", "avg_monetary"]]
        .to_dict("records"),
    }


def name_segments(profile):
    """Give each cluster a readable name from its average RFM values."""
    names = []
    r_med = profile["avg_recency_days"].median()
    f_med = profile["avg_frequency"].median()
    m_med = profile["avg_monetary"].median()
    top_m = profile["avg_monetary"].max()
    for _, r in profile.iterrows():
        recent = r["avg_recency_days"] <= r_med
        frequent = r["avg_frequency"] >= f_med
        if r["avg_monetary"] == top_m and recent:
            names.append("Best customers")
        elif recent and frequent:
            names.append("Loyal customers")
        elif recent:
            names.append("New / recent customers")
        elif r["avg_monetary"] >= m_med:
            names.append("At risk (used to spend)")
        else:
            names.append("Lost / low value")
    return names


# ---------------------------------------------------------------------------
# Task 3: association rules (FP-Growth)
# ---------------------------------------------------------------------------
def task_fpgrowth(sales, args, out):
    baskets = (sales.groupBy("invoice")
               .agg(F.collect_set("stock_code").alias("items"))
               .filter(F.size("items") >= 2)
               .cache())
    n_baskets = baskets.count()

    fp = FPGrowth(itemsCol="items", minSupport=args.min_support,
                  minConfidence=args.min_confidence)
    model = fp.fit(baskets)
    itemsets = model.freqItemsets.cache()
    rules = model.associationRules.cache()
    n_itemsets, n_rules = itemsets.count(), rules.count()

    # stock code -> most frequent description, to make rules readable
    names = (sales.filter(F.col("description").isNotNull())
             .groupBy("stock_code", "description").count()
             .withColumn("rn", F.row_number().over(
                 Window.partitionBy("stock_code").orderBy(F.desc("count"))))
             .filter("rn = 1").select("stock_code", "description").toPandas())
    name_of = dict(zip(names["stock_code"], names["description"]))

    def readable(codes):
        return " + ".join(f"{name_of.get(c, c)} [{c}]" for c in codes)

    top_rules = rules.orderBy(F.desc("lift"), F.desc("confidence")).limit(50).toPandas()
    if len(top_rules):
        top_rules["if_customer_buys"] = top_rules["antecedent"].apply(readable)
        top_rules["they_also_buy"] = top_rules["consequent"].apply(readable)
        top_rules = top_rules[["if_customer_buys", "they_also_buy", "support",
                               "confidence", "lift"]].round(4)
    top_sets = (itemsets.orderBy(F.desc("freq")).limit(30).toPandas())
    if len(top_sets):
        top_sets["itemset"] = top_sets["items"].apply(readable)
        top_sets["support"] = (top_sets["freq"] / n_baskets).round(4)
        top_sets = top_sets[["itemset", "freq", "support"]]

    save_table(top_rules, out, "fpgrowth_rules")
    save_table(top_sets, out, "fpgrowth_itemsets")
    best = top_rules.iloc[0].to_dict() if len(top_rules) else None
    return {
        "title": "Products bought together (FP-Growth association rules)",
        "operation": f"Each invoice is a basket of stock codes; FP-Growth with "
                     f"minSupport={args.min_support}, minConfidence={args.min_confidence}.",
        "baskets": n_baskets,
        "frequent_itemsets": n_itemsets,
        "rules": n_rules,
        "strongest_rule": best,
    }


# ---------------------------------------------------------------------------
# Task 4: time-based aggregation
# ---------------------------------------------------------------------------
def task_timeseries(sales, args, out):
    monthly = (sales.withColumn("month", F.date_format("invoice_date", "yyyy-MM"))
               .groupBy("month")
               .agg(F.round(F.sum("revenue"), 2).alias("revenue"),
                    F.countDistinct("invoice").alias("orders"),
                    F.countDistinct("customer_id").alias("customers"),
                    F.sum("quantity").alias("items_sold")))
    w = Window.orderBy("month")
    monthly = (monthly
               .withColumn("avg_order_value", F.round(F.col("revenue") / F.col("orders"), 2))
               .withColumn("revenue_growth_pct", F.round(
                   100 * (F.col("revenue") - F.lag("revenue").over(w)) / F.lag("revenue").over(w), 2))
               .orderBy("month").toPandas())

    weekday_hour = (sales.withColumn("weekday", F.date_format("invoice_date", "E"))
                    .withColumn("weekday_num", F.dayofweek("invoice_date"))
                    .withColumn("hour", F.hour("invoice_date"))
                    .groupBy("weekday_num", "weekday", "hour")
                    .agg(F.round(F.sum("revenue"), 2).alias("revenue"),
                         F.countDistinct("invoice").alias("orders"))
                    .orderBy("weekday_num", "hour").toPandas())

    countries = (sales.groupBy("country")
                 .agg(F.round(F.sum("revenue"), 2).alias("revenue"),
                      F.countDistinct("invoice").alias("orders"),
                      F.countDistinct("customer_id").alias("customers"))
                 .orderBy(F.desc("revenue")).limit(15).toPandas())

    products = (sales.groupBy("stock_code")
                .agg(F.first("description", ignorenulls=True).alias("description"),
                     F.round(F.sum("revenue"), 2).alias("revenue"),
                     F.sum("quantity").alias("quantity"))
                .orderBy(F.desc("revenue")).limit(20).toPandas())

    save_table(monthly, out, "timeseries_monthly")
    save_table(weekday_hour, out, "timeseries_weekday_hour")
    save_table(countries, out, "timeseries_top_countries")
    save_table(products, out, "timeseries_top_products")

    best_month = monthly.loc[monthly["revenue"].idxmax()]
    busiest = weekday_hour.groupby("hour")["orders"].sum().idxmax()
    return {
        "title": "Sales over time (time-based aggregation)",
        "operation": "Monthly revenue, orders, customers and growth (window lag); "
                     "revenue by weekday and hour; top countries and products.",
        "months": len(monthly),
        "total_revenue": round(float(monthly["revenue"].sum()), 2),
        "best_month": str(best_month["month"]),
        "best_month_revenue": float(best_month["revenue"]),
        "busiest_hour": int(busiest),
        "top_country": str(countries.iloc[0]["country"]) if len(countries) else None,
    }


TASKS = {"classification": task_classification, "kmeans": task_kmeans,
         "fpgrowth": task_fpgrowth, "timeseries": task_timeseries}


def main():
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip() in TASKS]
    spark = get_spark("analytics")
    summary = {"job": "analytics", "input": args.input, "tasks": {}, "timings_seconds": {},
               "scale_factor": args.scale_factor,
               "executor_cores_max": spark.conf.get("spark.cores.max", "n/a"),
               "spark_master": spark.sparkContext.master}

    with Timer() as t_load:
        df = read_dataset(spark, args.input, args.format)
        df, missing = normalize_retail(df)
        if missing:
            # these tasks need transaction data (invoice, product, customer, date ...)
            reason = (f"Dataset is missing the columns {missing}. The four tasks are designed "
                      "for transaction data (Online Retail). Use the data preparation "
                      "page for this dataset instead.")
            for t in tasks:
                summary["tasks"][t] = {"title": t, "skipped": True, "reason": reason}
            save_json(os.path.join(args.results_out, "summary.json"), summary)
            print(reason)
            spark.stop()
            return
        sales = scale_up(retail_sales(df), args.scale_factor)
        if args.partitions:
            sales = sales.repartition(args.partitions)
        sales = sales.cache()
        rows = sales.count()
    summary["rows_used"] = rows
    summary["timings_seconds"]["load"] = t_load.seconds
    print(f"Loaded {rows} sales rows in {t_load.seconds}s")

    for name in tasks:
        print(f"Running task: {name}")
        try:
            with Timer() as t:
                result = TASKS[name](sales, args, args.results_out)
            result["seconds"] = t.seconds
            summary["timings_seconds"][name] = t.seconds
        except Exception as e:  # one failing task should not hide the others
            result = {"title": name, "error": f"{type(e).__name__}: {e}"}
            summary["failed"] = True
            print(f"Task {name} failed: {e}")
        summary["tasks"][name] = result
        save_json(os.path.join(args.results_out, "summary.json"), summary)
        print(f"Task {name} done in {result.get('seconds')}s")

    spark.stop()
    if summary.get("failed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
