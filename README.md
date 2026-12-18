# Cloud-Based Parallel Data Processing Service

SICT 4313 - Cloud and Distributed Systems, Faculty of Information Technology, IUG.

A web service where a user uploads a dataset, prepares it, and runs Apache Spark
(PySpark) analytics and machine-learning jobs on a Spark cluster in the cloud
(Microsoft Azure). Datasets and results are kept in cloud storage (Azure Files).

## Architecture

```
 Browser ──► HTTPS (Caddy) ──► Streamlit app (8501) ┐
                │  1. upload ──► Azure Files share  │  one Azure Container Instance
                │  2. submit job (queued)           │  (Linux, 4 vCPU, 16 GB)
                ▼                                   │
            runner.py ── spark-submit ──► Spark standalone master (7077, UI 8080)
                                               │
                                     executors (1 core each, 1..8)
                                               │ read / write
                                               ▼
                         Azure Files share "sparkdata" (Azure Storage account), mounted at /data
                           datasets/<id>/raw, datasets/<id>/prepared (Parquet)
                           results/<job_id>/ (CSV + summary.json), benchmark/
                ▲
 Browser ◄──────┘ 3. status, results, downloads
```

| Component | Technology |
|---|---|
| Cloud platform | Microsoft Azure (Azure for Students), region Germany West Central |
| Compute | Azure Container Instances: Spark 4.3 standalone cluster (master + worker) and the web app |
| Storage | Azure Storage account, Azure Files share `sparkdata` mounted at `/data` |
| Deployment | ARM template `deploy/azuredeploy.json` (storage + share + container) |
| Processing | PySpark (Spark SQL + Spark MLlib) |
| Interface | Streamlit |
| Job history | SQLite on the container disk |

## How the requirements are covered

| Requirement | Where |
|---|---|
| 2.1 Upload CSV / JSON / Parquet + basic info | `app/app.py` - page *1. Upload dataset* |
| 2.2 Store in cloud storage, Spark reads from storage, outputs saved | `app/app.py`, `app/runner.py`, all jobs read/write `DATA_ROOT` |
| 2.3 Job status (queued / running / completed / failed), times, errors, history | `app/jobs.py`, `app/runner.py`, page *4. Jobs* |
| 2.4 Data measures (rows, columns, types, missing, distinct, min/max, mean/median/stddev, duplicates, size) and operations (remove duplicates, drop/fill missing, filter, rename, retail cleaning) | `spark_jobs/prep.py`, page *2. Prepare data* |
| 2.5 Supervised: repeat-customer classification (Random Forest, Logistic Regression) | `spark_jobs/analytics.py` - `task_classification` |
| 2.5 Unsupervised: K-Means customer segmentation (RFM) | `task_kmeans` |
| 2.5 Extra: FP-Growth association rules | `task_fpgrowth` |
| 2.5 Extra: time-based aggregation | `task_timeseries` |
| 3 Performance evaluation 1/2/4/8 workers, speedup, efficiency, charts | `benchmark/run_benchmark.py`, `benchmark/analyze_benchmark.py` |
| 4 User interface | `app/app.py` |

## Dataset

UCI Online Retail II - transactions of a UK online retailer, 01/12/2009 - 09/12/2011.
The two Excel sheets (2009-2010, 2010-2011) were merged into one CSV
(`online_retail_II.csv`, about 1,067,000 rows, 8 columns: Invoice, StockCode,
Description, Quantity, InvoiceDate, Price, Customer ID, Country).
Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii

The upload page can also import a file from a URL: the cloud server downloads it
(a ZIP with an Excel workbook is converted to one CSV). The default URL is the UCI
zip of this dataset, so the data does not have to be uploaded from a slow connection.

## Analytics tasks

1. **Repeat-purchase prediction (supervised).** Customer features are built from the
   purchases before a cutoff date (90 days before the last date): recency, tenure,
   frequency, monetary value, distinct products, average order value, items per order,
   UK or not. Label = the customer buys again after the cutoff. Random Forest and
   Logistic Regression are trained on 80% and evaluated on 20% (AUC, accuracy,
   precision, recall, F1). The dataset has no ready target column, so the target is
   built this way without data leakage.
2. **Customer segmentation (unsupervised).** RFM per customer, log-transformed and
   scaled, K-Means for k = 3..6, the best k chosen with the silhouette score.
3. **Association rules (FP-Growth).** Every invoice is a basket of products; rules are
   ranked by lift.
4. **Time-based aggregation.** Monthly revenue, orders, customers and growth (window
   function), revenue by weekday and hour, top countries and products.

## Run on Azure

The whole deployment is one ARM template, `deploy/azuredeploy.json`. It creates:

* a Storage account with the Azure Files share `sparkdata` (cloud storage),
* a Container Instance (`spark-service`) that clones this repository, installs Java and
  the Python packages (`deploy/aci_entrypoint.sh`), starts the Spark master and worker
  and runs the web app behind Caddy, which gets a free Let's Encrypt certificate.
  Ports: 443/80 (app over HTTPS), 8501 (app over HTTP), 8080 (Spark master UI),
  4040 (running job UI).

Steps (Azure portal):

1. Create a resource group (e.g. `spark-project`, region Germany West Central).
2. Open *Deploy a custom template* → *Build your own template in the editor* → *Load file*
   → `deploy/azuredeploy.json`, or open
   `https://portal.azure.com/#create/Microsoft.Template/uri/<URL-encoded raw link of azuredeploy.json>`.
3. Fill `repoUrl` with this repository's URL, choose `cpuCores` (4 or 8), *Review + create*.
4. After about 5 minutes the outputs show `appUrl` (`https://<name>.<region>.azurecontainer.io`)
   and `sparkUiUrl`. The container log (portal → container → *Logs*) shows the startup.

To stop paying while not in use: portal → container instance → *Stop*; *Start* later
(it clones and installs again, data on the file share stays).

## Using the application

1. **Upload dataset** - choose a CSV, JSON or Parquet file. It is saved to cloud storage
   and the app shows rows, columns, size, column types and the first rows.
2. **Prepare data** - select operations and submit. Spark computes the measures before
   and after, and saves the prepared data as Parquet.
3. **Analytics & ML** - select tasks and parameters, submit.
4. **Jobs** - follow the status, start/end time, duration, Spark application id, errors
   and the Spark log. The page refreshes automatically.
5. **Results** - tables and charts of every task, and download of every output file or
   a zip of all of them.
6. **Performance** - runs the benchmark below from the browser and shows the table and
   charts.

## Performance evaluation

From the app (page *6. Performance*), or from a terminal:

```bash
python benchmark/run_benchmark.py --input /data/datasets/<dataset id>/prepared --scale-factor 3
python benchmark/analyze_benchmark.py
```

The same tasks (time aggregation, K-Means with fixed k=4, FP-Growth) run on the same
data with the same parameters using 1, 2, 4 and 8 executors (1 core each,
`spark.cores.max`), 3 runs each, with fixed shuffle partitions (32). The data is
copied 3 times with new invoice and customer ids (`--scale-factor 3`) to make the
distributed work larger. Output: `benchmark_results.csv` / `.md` (median, mean, std,
speedup = T1/TN, efficiency = speedup/N) and `chart_execution_time.png`,
`chart_speedup.png`.

## Project structure

```
app/            Streamlit interface, job store, background job runner
spark_jobs/     PySpark jobs: prep.py (2.4), analytics.py (2.5), common.py
benchmark/      performance evaluation scripts and results
deploy/         ARM template, container startup script, Spark start/stop scripts
.streamlit/     app config (upload limit 1 GB)
```

## Run locally (testing only)

```bash
pip install -r requirements.txt
streamlit run app/app.py       # uses local[*] Spark and ./storage when no .env exists
```
