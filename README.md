<div align="center">

# ⚡ Cloud-Based Parallel Data Processing Service

**Upload a dataset, clean it with Spark, run machine learning on a cloud cluster, and download the results, all from the browser.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-4.3-E25A1C?logo=apachespark&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Microsoft Azure](https://img.shields.io/badge/Microsoft%20Azure-Container%20Instances%20%2B%20Files-0078D4?logo=microsoftazure&logoColor=white)

SICT 4313 · Cloud and Distributed Systems · Faculty of Information Technology · Islamic University of Gaza

</div>

---

## Live service

| | Link |
|---|---|
| 🌐 Web application | https://sparkappmf2uxsgczbrfq.germanywestcentral.azurecontainer.io |
| 📊 Spark master UI | http://sparkappmf2uxsgczbrfq.germanywestcentral.azurecontainer.io:8080 |

No account is needed. The links work while the Azure container is running.

## What it does

```
 Upload / import  ──►  Prepare with Spark  ──►  Run Spark ML & analytics  ──►  Monitor jobs  ──►  View & download results
 (CSV · JSON ·         (10+ measures before      (4 tasks in one              (queued · running ·   (tables · charts ·
  Parquet · URL)        and after, 6 ops)          distributed job)              completed · failed)   CSV · ZIP)
```

- **Runs on the cloud:** a Spark standalone cluster on Microsoft Azure, with every dataset and result kept in Azure Files.
- **No code for the user:** a seven-page web interface covers the whole workflow.
- **Every job is tracked:** status, start and finish time, duration, Spark application id, error and log, with a history that survives restarts.
- **Measured, not assumed:** a built-in benchmark runs the same work on 1, 2, 4 and 8 workers and reports speedup and efficiency.
- **One-click deployment:** a single ARM template creates the storage, the file share and the container.

## Results at a glance

Full **UCI Online Retail II** dataset: 1,067,371 transactions, 2009 to 2011.

| Step | Result |
|---|---|
| Data preparation | 1,067,371 → **779,425** rows; 34,335 duplicates and 235,151 rows without a customer removed; 0 missing cells left |
| Supervised: repeat-purchase prediction | Random Forest **AUC 0.823**, accuracy 75.4 %; Logistic Regression AUC 0.819 |
| Unsupervised: customer segmentation | K-Means, best **k = 4** (silhouette 0.532); the best segment is 20 % of customers and brings 73.9 % of revenue |
| Association rules: FP-Growth | 33,897 baskets, **616 rules**; strongest lift 55.3 |
| Time-based aggregation | Revenue 17.37 M over 25 months; best month November 2010; busiest hour 12:00 |

## Architecture

```mermaid
flowchart TB
    U([User's browser]) -->|HTTPS| C[Caddy<br/>Let's Encrypt certificate]
    subgraph ACI["Azure Container Instance · Linux · 4 vCPU · 16 GB"]
        C --> S[Streamlit web app<br/>7 pages]
        S <--> J[(Job store<br/>SQLite)]
        S --> R[Background runner]
        R -->|spark-submit| M[Spark master :7077<br/>UI :8080]
        M --> W[Spark worker · 4 cores<br/>executors with 1 core each]
    end
    subgraph AF["Azure Files share sparkdata · mounted at /data"]
        D[datasets/ · raw + Parquet]
        RS[results/ · CSV + summary.json]
        B[benchmark/]
        ST[state/ · job-store backup]
    end
    S -->|upload / import| D
    W <-->|read / write| D
    W --> RS
    J -.->|copied every minute| ST
```

| Layer | Technology |
|---|---|
| Cloud platform | Microsoft Azure (Azure for Students), Germany West Central |
| Compute | Azure Container Instances: Spark 4.3 standalone master + worker, web app, job runner |
| Storage | Azure Storage account, Azure Files share `sparkdata` (100 GiB) mounted at `/data` |
| Processing | PySpark: Spark SQL and Spark MLlib |
| Interface | Streamlit |
| Job history | SQLite on the container disk, backed up to the file share every minute |
| Deployment | ARM template `deploy/azuredeploy.json` |

## Requirements coverage

| # | Requirement | Implementation |
|---|---|---|
| 2.1 | Upload CSV / JSON / Parquet and show basic information | Page *1. Upload dataset*: rows, columns, size, format, schema, missing values, first rows; import from URL for large files |
| 2.2 | Cloud storage, Spark reads from it, outputs saved | Azure Files at `/data`; every job reads and writes `DATA_ROOT` (`app/runner.py`, `spark_jobs/`) |
| 2.3 | Job status, times, errors and history | `app/jobs.py`, `app/runner.py`, page *4. Jobs* |
| 2.4 | ≥ 5 data measures and ≥ 2 operations | `spark_jobs/prep.py`: more than 10 measures before and after; 6 operations |
| 2.5 | ≥ 4 Spark tasks: supervised, unsupervised and two more | `spark_jobs/analytics.py`: classification, K-Means, FP-Growth, time aggregation |
| 3 | Performance on 1, 2, 4, 8 workers | `benchmark/run_benchmark.py`, `benchmark/analyze_benchmark.py`, page *6. Performance* |
| 4 | User interface | `app/app.py` |
| 5 | Spark on a cloud platform | Spark standalone cluster on Azure Container Instances |

## Data preparation

**Measures** (computed with Spark, before and after): row count, column count, data type, missing values (count and %), distinct values, minimum, maximum, mean, standard deviation, median, duplicate rows, file size and partitions.

**Operations:** remove duplicates · remove rows with missing values in chosen columns · fill missing values · filter with a Spark SQL condition · rename columns · Online Retail cleaning (remove cancelled invoices and rows with quantity or price ≤ 0). The prepared data is saved as Parquet.

## Analytics and machine-learning tasks

1. **Repeat-purchase prediction (supervised).** The dataset has no target column, so one is built without data leakage. Customer features come only from purchases before a cutoff date (2011-09-10): recency, tenure, frequency, monetary value, distinct products, average order value, items per order and UK or not. The label is whether the customer buys again in the next 90 days. Random Forest and Logistic Regression are trained on 80 % and evaluated on 20 % with AUC, accuracy, precision, recall and F1.
2. **Customer segmentation (unsupervised).** Recency, frequency and monetary value per customer are log-transformed and standardised; K-Means runs for k = 3 to 6 and the silhouette score picks the best k.
3. **Association rules.** Every invoice is a basket of products; FP-Growth (minimum support 0.01, minimum confidence 0.3) finds frequent itemsets and rules, ranked by lift.
4. **Time-based aggregation.** Monthly revenue, orders and customers with month-over-month growth (window function), revenue by weekday and hour, top countries and products.

## Performance evaluation

Same tasks (time aggregation, K-Means with fixed k = 4, FP-Growth), same data (doubled to 1,558,850 rows), same parameters, on 1, 2, 4 and 8 executors with one core each. Three runs per configuration; the median is used.

| Executors | Time (s) | Speedup | Efficiency |
|:---:|:---:|:---:|:---:|
| 1 | 404.11 | 1.00 | 1.00 |
| 2 | **275.37** | **1.47** | **0.74** |
| 4 | 418.21 | 0.97 | 0.24 |
| 8 (runs as 4) | 317.83 | 1.27 | 0.16 |

- Two executors give the best result. FP-Growth, the heaviest task, scales best (speedup 1.50).
- Beyond two executors the four vCPUs are shared by the executors, the driver, the Spark daemons and the web app, so the gain stops. The worker offers four cores, so eight executors run as four.
- On a cluster of several machines the same code would give every executor its own cores; the Azure for Students quota allowed one 4-core container.

Run it from page *6. Performance*, or from a terminal:

```bash
python benchmark/run_benchmark.py --input /data/datasets/<dataset id>/prepared --workers 1,2,4,8 --runs 3 --scale-factor 2
python benchmark/analyze_benchmark.py
```

Outputs: `benchmark_results.csv` / `.md` (mean, median, std, speedup = T1 / Tn, efficiency = speedup / n), `chart_execution_time.png`, `chart_speedup.png`.

## Deploy on Azure

`deploy/azuredeploy.json` creates a Storage account with the file share `sparkdata` and a Container Instance `spark-service`. At start-up the container clones this repository and runs `deploy/aci_entrypoint.sh`, which installs Java 17 and the Python packages, restores the job store, starts the Spark master and worker, starts Caddy for HTTPS and runs the web app.

1. Create a resource group, for example `spark-project` in Germany West Central.
2. Open **Deploy a custom template** → **Build your own template in the editor** → **Load file** → `deploy/azuredeploy.json` → **Save**.
3. Set `repoUrl` to this repository (ending in `.git`), `cpuCores` to 4 and `memoryGb` to 16, then **Review + create**.
4. After about five minutes, **Outputs** shows `appUrl` and `sparkUiUrl`. The start-up is visible under the container's **Logs**.

| Port | Use |
|---|---|
| 443 / 80 | Web app over HTTPS |
| 8501 | Web app over HTTP |
| 8080 | Spark master UI |
| 4040 | UI of the running Spark job |

To save credit, use **Stop** on the container instance and **Start** later. The data on the file share stays.

## Using the application

1. **Upload dataset:** upload a CSV, JSON or Parquet file (up to 200 MB), or paste a link under *Import a dataset from a URL*. For Online Retail II: `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`.
2. **Prepare data:** choose the operations and submit the preparation job.
3. **Jobs:** follow the job until it shows *completed*. The page refreshes itself.
4. **Analytics & ML:** keep the four tasks selected and submit the analytics job.
5. **Results:** read the tables and charts, then download one CSV or all results as a ZIP.
6. **Performance:** run the benchmark and see the speedup table and charts.

## Project structure

```
app/          Streamlit interface (app.py), job store (jobs.py), background runner (runner.py), settings
spark_jobs/   PySpark jobs: prep.py (measures + operations), analytics.py (4 tasks), common.py
benchmark/    run_benchmark.py, analyze_benchmark.py
deploy/       ARM template, container start-up script, Spark start / stop scripts
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/app.py      # uses local[*] Spark and ./storage when no .env exists
```

## Dataset

D. Chen, *Online Retail II*, UCI Machine Learning Repository, 2019. https://doi.org/10.24432/C5CG6D

## Author

Reem Saeed Alsersawi

Instructor: Dr. Rebhi S. Baraka
