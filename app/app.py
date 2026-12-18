"""
Cloud-Based Parallel Data Processing Service - web interface (Streamlit)

Run:  streamlit run app/app.py
"""
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import streamlit as st

import jobs
import settings

st.set_page_config(page_title="Spark Data Processing Service", page_icon="⚡", layout="wide")

PAGES = ["Home", "1. Upload dataset", "2. Prepare data", "3. Analytics & ML",
         "4. Jobs", "5. Results", "6. Performance"]
STATUS_ICON = {"queued": "🕓 queued", "running": "⏳ running",
               "completed": "✅ completed", "failed": "❌ failed"}

PREP_OPS = {
    "drop_duplicates": "Remove duplicate records",
    "drop_missing": "Remove rows with missing values",
    "fill_missing": "Fill missing values (median / 'Unknown')",
    "filter": "Filter records (condition)",
    "rename": "Rename columns",
    "retail_clean": "Online Retail cleaning (cancellations, quantity/price <= 0)",
}
TASKS = {
    "classification": "Supervised - predict repeat customers (Random Forest / Logistic Regression)",
    "kmeans": "Unsupervised - customer segmentation (K-Means on RFM)",
    "fpgrowth": "Association rules - products bought together (FP-Growth)",
    "timeseries": "Time-based aggregation - monthly sales, weekday/hour, top countries/products",
}


def go(page):
    st.session_state["page"] = page


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def quick_info(path, fmt, mtime):
    """Basic information shown right after upload (read with pandas, only a sample)."""
    info = {"size_mb": round(os.path.getsize(path) / 1024 / 1024, 2)}
    if fmt == "parquet":
        import pyarrow.parquet as pq
        meta = pq.ParquetFile(path)
        info["rows"] = meta.metadata.num_rows
        sample = meta.read_row_group(0).to_pandas().head(1000)
    elif fmt == "json":
        try:
            sample = pd.read_json(path, lines=True, nrows=1000)
        except ValueError:
            sample = pd.read_json(path).head(1000)
        with open(path, "rb") as f:
            info["rows"] = sum(1 for _ in f)
    else:
        sample = pd.read_csv(path, nrows=1000, encoding_errors="replace")
        sample.columns = [c.replace("\ufeff", "") for c in sample.columns]
        with open(path, "rb") as f:
            info["rows"] = sum(1 for _ in f) - 1
    info["columns"] = len(sample.columns)
    info["schema"] = pd.DataFrame({
        "column": sample.columns,
        "type (sample)": [str(t) for t in sample.dtypes],
        "missing in first 1000 rows": sample.isna().sum().values,
    })
    info["sample"] = sample.head(20)
    return info


def cluster_status():
    if not settings.SPARK_MASTER_JSON:
        return None
    try:
        with urlopen(settings.SPARK_MASTER_JSON, timeout=2) as r:
            return json.loads(r.read())
    except Exception:
        return None


def dataset_picker(label="Dataset", key=None):
    datasets = jobs.list_datasets()
    if not datasets:
        st.info("No datasets yet. Upload one first.")
        st.button("Go to upload", on_click=go, args=("1. Upload dataset",))
        return None
    options = {d["id"]: f"{d['name']}  ({d['id']})" for d in datasets}
    default = st.session_state.get("dataset_id")
    index = list(options).index(default) if default in options else 0
    ds_id = st.selectbox(label, list(options), index=index,
                         format_func=lambda x: options[x], key=key)
    st.session_state["dataset_id"] = ds_id
    return jobs.get_dataset(ds_id)


def show_table(path, **kw):
    if os.path.exists(path):
        df = pd.read_csv(path)
        st.dataframe(df, width="stretch", hide_index=True, **kw)
        return df
    return None


def zip_folder(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, folder))
    return buf.getvalue()


# ------------------------------------------------------------------ pages
def page_home():
    st.title("⚡ Cloud-Based Parallel Data Processing Service")
    st.write("Upload a dataset, prepare it and run Apache Spark analytics and machine "
             "learning jobs on the cloud cluster. Results are saved in cloud storage.")

    all_jobs = jobs.list_jobs()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Datasets", len(jobs.list_datasets()))
    c2.metric("Jobs submitted", len(all_jobs))
    c3.metric("Completed", sum(j["status"] == "completed" for j in all_jobs))
    c4.metric("Running / queued", sum(j["status"] in ("running", "queued") for j in all_jobs))

    st.subheader("Cloud environment")
    st.write(f"**Platform:** {settings.CLOUD_NAME}")
    st.write(f"**Spark master:** `{settings.SPARK_MASTER}`")
    st.write(f"**Cloud storage:** `{settings.DATA_ROOT}`")
    if settings.SPARK_UI_URL:
        st.write(f"**Spark cluster UI:** [{settings.SPARK_UI_URL}]({settings.SPARK_UI_URL})")

    status = cluster_status()
    if status:
        workers = [w for w in status.get("workers", []) if w.get("state") == "ALIVE"]
        a, b, c = st.columns(3)
        a.metric("Alive workers", len(workers))
        b.metric("Total cores", status.get("cores", "-"))
        c.metric("Running Spark apps", len(status.get("activeapps", [])))
        if workers:
            st.dataframe(pd.DataFrame([{"worker": w["host"], "cores": w["cores"],
                                        "memory MB": w["memory"], "state": w["state"]}
                                       for w in workers]), hide_index=True)

    st.subheader("How to use")
    st.markdown("1. **Upload** a CSV, JSON or Parquet file\n"
                "2. **Prepare** it: Spark computes data measures and cleans it\n"
                "3. **Analytics & ML**: choose the Spark tasks to run\n"
                "4. **Jobs**: follow the job status (queued, running, completed, failed)\n"
                "5. **Results**: view the outputs and download them")


SUPPORTED = {"csv": "csv", "json": "json", "jsonl": "json", "parquet": "parquet"}
SAMPLE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def register_dataset(tmp_id, file_name):
    """Register a file saved in DATASETS_DIR/<tmp_id>/raw/ and rename its folder to the dataset id."""
    fmt = SUPPORTED[file_name.rsplit(".", 1)[-1].lower()]
    target = settings.DATASETS_DIR / tmp_id / "raw" / file_name
    ds_id = jobs.add_dataset(file_name, fmt, target, target.stat().st_size)
    final_dir = jobs.dataset_dir(ds_id)
    os.rename(settings.DATASETS_DIR / tmp_id, final_dir)
    with jobs.connect() as con:
        con.execute("UPDATE datasets SET raw_path=? WHERE id=?",
                    (str(final_dir / "raw" / file_name), ds_id))
    return ds_id


def excel_to_csv(xlsx_path, csv_path):
    """Convert every sheet of an Excel workbook into one CSV file."""
    sheets = pd.read_excel(xlsx_path, sheet_name=None, engine="calamine")
    pd.concat(sheets.values(), ignore_index=True).to_csv(csv_path, index=False)


def import_from_url(url):
    """The cloud server downloads the file itself (no upload from the user's computer)."""
    from urllib.parse import unquote, urlparse
    from urllib.request import Request
    tmp_id = jobs.new_id("tmp")
    raw_dir = settings.DATASETS_DIR / tmp_id / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    name = unquote(os.path.basename(urlparse(url).path)) or "download"
    name = name.replace(" ", "_").replace("+", "_")
    downloaded = raw_dir / name
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 spark-data-service"})
    with urlopen(req, timeout=120) as r, open(downloaded, "wb") as out:
        while chunk := r.read(8 * 1024 * 1024):
            out.write(chunk)

    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(downloaded) as z:
            members = [m for m in z.namelist() if not m.endswith("/")]
            data = [m for m in members if m.rsplit(".", 1)[-1].lower() in SUPPORTED]
            excel = [m for m in members if m.lower().endswith((".xlsx", ".xls"))]
            if not data and not excel:
                raise ValueError("The ZIP has no CSV, JSON, Parquet or Excel file")
            member = (data or excel)[0]
            z.extract(member, raw_dir)
        downloaded.unlink()
        downloaded = raw_dir / member
        if os.path.dirname(member):
            flat = raw_dir / os.path.basename(member)
            os.rename(downloaded, flat)
            downloaded = flat
        name = downloaded.name

    if name.lower().endswith((".xlsx", ".xls")):
        csv_name = name.rsplit(".", 1)[0].replace(" ", "_") + ".csv"
        excel_to_csv(downloaded, raw_dir / csv_name)
        downloaded.unlink()
        name = csv_name

    if name.rsplit(".", 1)[-1].lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {name}")
    return register_dataset(tmp_id, name)


def page_upload():
    st.header("1. Upload dataset")
    file = st.file_uploader("CSV, JSON or Parquet file", type=["csv", "json", "jsonl", "parquet"])
    if file is not None and st.session_state.get("last_upload") != (file.name, file.size):
        with st.spinner("Saving the file to cloud storage..."):
            tmp_id = jobs.new_id("tmp")
            target_dir = settings.DATASETS_DIR / tmp_id / "raw"
            target_dir.mkdir(parents=True, exist_ok=True)
            with open(target_dir / file.name, "wb") as out:
                while chunk := file.read(8 * 1024 * 1024):
                    out.write(chunk)
            ds_id = register_dataset(tmp_id, file.name)
        st.session_state["last_upload"] = (file.name, file.size)
        st.session_state["dataset_id"] = ds_id
        st.success(f"Saved to cloud storage as dataset **{ds_id}**")

    with st.expander("Or import a dataset from a URL (the cloud server downloads it directly)"):
        url = st.text_input("File URL: CSV, JSON, Parquet, or a ZIP with one of them or an Excel file",
                            value=SAMPLE_URL)
        if st.button("Import from URL"):
            try:
                with st.spinner("Downloading to cloud storage (large files take a few minutes)..."):
                    ds_id = import_from_url(url.strip())
                st.session_state["dataset_id"] = ds_id
                st.success(f"Saved to cloud storage as dataset **{ds_id}**")
            except Exception as e:
                st.error(f"Import failed: {e}")

    ds = dataset_picker("Uploaded datasets")
    if not ds:
        return
    try:
        info = quick_info(ds["raw_path"], ds["format"], os.path.getmtime(ds["raw_path"]))
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        return
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{info['rows']:,}")
    b.metric("Columns", info["columns"])
    c.metric("Size", f"{info['size_mb']} MB")
    d.metric("Format", ds["format"].upper())
    st.caption(f"Stored at `{ds['raw_path']}` - uploaded {ds['uploaded_at']}")
    st.subheader("Columns")
    st.dataframe(info["schema"], hide_index=True, width="stretch")
    st.subheader("First rows")
    st.dataframe(info["sample"], hide_index=True, width="stretch")
    st.button("Next: prepare this dataset ➜", on_click=go, args=("2. Prepare data",),
              type="primary")


def page_prepare():
    st.header("2. Prepare data")
    st.write("Spark computes data measures (rows, columns, types, missing values, distinct "
             "values, min/max, mean/median, duplicates, size) before and after the selected "
             "operations, and saves the prepared data as Parquet in cloud storage.")
    ds = dataset_picker()
    if not ds:
        return
    info = quick_info(ds["raw_path"], ds["format"], os.path.getmtime(ds["raw_path"]))
    columns = list(info["schema"]["column"])

    ops = st.multiselect("Operations (applied in this order)", list(PREP_OPS),
                         default=["drop_duplicates", "drop_missing", "retail_clean"],
                         format_func=lambda o: PREP_OPS[o])
    params = {"input": ds["raw_path"], "format": ds["format"],
              "prepared_out": str(jobs.dataset_dir(ds["id"]) / "prepared"),
              "ops": ",".join(ops)}
    if "drop_missing" in ops:
        default = [c for c in columns if c.lower().replace(" ", "") == "customerid"]
        cols = st.multiselect("Drop rows with missing values in (empty = any column)",
                              columns, default=default)
        params["dropna_cols"] = ",".join(cols)
    if "filter" in ops:
        params["filter_expr"] = st.text_input("Filter condition (Spark SQL)",
                                              "Quantity > 0 AND Price > 0")
    if "rename" in ops:
        params["rename"] = st.text_input("Rename columns (old:new, comma separated)",
                                         "Customer ID:customer_id")

    if st.button("Submit preparation job", type="primary", disabled=not ops):
        job_id = jobs.submit_job(ds["id"], "prep", params)
        st.session_state["job_id"] = job_id
        st.success(f"Job **{job_id}** submitted to the Spark cluster.")
        st.button("Monitor the job ➜", on_click=go, args=("4. Jobs",))

    if ds.get("prepared_path"):
        st.info(f"This dataset already has prepared data (last run {ds['prepared_at']}). "
                "See it in Results.")


def page_analytics():
    st.header("3. Analytics & machine learning")
    ds = dataset_picker()
    if not ds:
        return
    if ds.get("prepared_path"):
        source = ds["prepared_path"]
        st.success(f"Using the prepared data (prepared {ds['prepared_at']}).")
    else:
        source = ds["raw_path"]
        st.warning("This dataset has not been prepared yet - the raw file will be used. "
                   "The tasks still remove cancelled invoices and invalid rows.")

    tasks = st.multiselect("Spark tasks", list(TASKS), default=list(TASKS),
                           format_func=lambda t: TASKS[t])
    with st.expander("Task parameters"):
        c1, c2 = st.columns(2)
        label_days = c1.number_input("Classification: prediction window (days)", 30, 180, 90)
        k_min, k_max = c2.slider("K-Means: try k from .. to", 2, 10, (3, 6))
        min_support = c1.number_input("FP-Growth: min support", 0.001, 0.5, 0.01, step=0.005,
                                      format="%.3f")
        min_conf = c2.number_input("FP-Growth: min confidence", 0.05, 1.0, 0.3, step=0.05)
    with st.expander("Cluster resources (advanced)"):
        cores = st.selectbox("Executors to use (1 core each, 0 = all available)",
                             [0, 1, 2, 4, 8], index=0)
        scale = st.number_input("Scale factor (copy the data N times)", 1, 20, 1)

    params = {"input": source, "tasks": ",".join(tasks), "label_days": label_days,
              "k_min": k_min, "k_max": k_max, "min_support": min_support,
              "min_confidence": min_conf, "scale_factor": scale}
    if cores:
        params["spark_args"] = (f"--conf spark.cores.max={cores} "
                                f"--conf spark.executor.cores=1")
    if st.button("Submit analytics job", type="primary", disabled=not tasks):
        job_id = jobs.submit_job(ds["id"], "analytics", params)
        st.session_state["job_id"] = job_id
        st.success(f"Job **{job_id}** submitted to the Spark cluster.")
        st.button("Monitor the job ➜", on_click=go, args=("4. Jobs",))


def page_jobs():
    st.header("4. Jobs - status and history")
    auto = st.toggle("Auto refresh every 3 seconds", value=True)

    @st.fragment(run_every=3 if auto else None)
    def job_table():
        jobs.cleanup_stale()
        rows = jobs.list_jobs()
        if not rows:
            st.info("No jobs submitted yet.")
            return
        df = pd.DataFrame(rows)
        df["status"] = df["status"].map(STATUS_ICON).fillna(df["status"])
        df["error"] = df["error"].fillna("").str.split("\n").str[0].str[:80]
        st.dataframe(df[["id", "dataset_name", "job_type", "status", "submitted_at",
                         "started_at", "finished_at", "duration_s", "spark_app_id", "error"]],
                     hide_index=True, width="stretch",
                     column_config={"duration_s": st.column_config.NumberColumn(
                         "duration (s)", format="%.1f")})

    job_table()

    rows = jobs.list_jobs()
    if not rows:
        return
    ids = [r["id"] for r in rows]
    default = st.session_state.get("job_id")
    job_id = st.selectbox("Job details", ids, index=ids.index(default) if default in ids else 0)
    st.session_state["job_id"] = job_id
    job = jobs.get_job(job_id)
    a, b, c, d = st.columns(4)
    a.metric("Status", STATUS_ICON.get(job["status"], job["status"]))
    b.metric("Started", (job["started_at"] or "-")[-8:])
    c.metric("Finished", (job["finished_at"] or "-")[-8:])
    d.metric("Duration", f"{job['duration_s']} s" if job["duration_s"] else "-")
    st.write(f"**Spark application:** `{job['spark_app_id'] or '-'}`"
             + (f" - [open Spark UI]({settings.SPARK_UI_URL})" if settings.SPARK_UI_URL else ""))
    with st.expander("Parameters"):
        st.json(json.loads(job["params"]))
    if job["error"]:
        st.error(job["error"])
    with st.expander("Spark log (last lines)", expanded=job["status"] == "failed"):
        st.code(jobs.tail(job["log_path"], 80) or "(empty)", language="text")
    if job["status"] in ("completed", "failed") and jobs.read_summary(job):
        st.button("Open results ➜", on_click=go, args=("5. Results",), type="primary")


def render_prep(summary, out):
    raw, prep = summary["raw"], summary["prepared"]
    st.subheader("Dataset measures (computed with Spark)")
    m = pd.DataFrame({
        "measure": ["rows", "columns", "duplicate rows", "missing cells", "size (MB)"],
        "before": [raw["rows"], raw["columns"], raw["duplicate_rows"], raw["missing_cells"],
                   raw["size_mb"]],
        "after": [prep["rows"], prep["columns"], prep["duplicate_rows"], prep["missing_cells"],
                  "-"],
    }).astype(str)
    st.dataframe(m, hide_index=True)
    st.subheader("Operations")
    show_table(os.path.join(out, "operations.csv"))
    tab1, tab2, tab3 = st.tabs(["Column measures - before", "Column measures - after",
                                "Prepared data sample"])
    with tab1:
        show_table(os.path.join(out, "measures_raw.csv"))
    with tab2:
        prof = show_table(os.path.join(out, "measures_prepared.csv"))
        if prof is not None:
            st.bar_chart(prof.set_index("column")["missing_pct"], y_label="missing %")
    with tab3:
        show_table(os.path.join(out, "prepared_sample.csv"))
    st.caption(f"Prepared data saved as Parquet: `{summary.get('prepared_path')}`")


def render_analytics(summary, out):
    t = summary.get("timings_seconds", {})
    rows = summary.get("rows_used")
    st.caption(f"Rows used: {f'{rows:,}' if rows else '-'} | load {t.get('load')} s | "
               f"master `{summary.get('spark_master')}`")
    for name, res in summary["tasks"].items():
        st.subheader(res.get("title", name))
        if res.get("skipped"):
            st.warning(res["reason"])
            continue
        if res.get("error"):
            st.error(res["error"])
            continue
        st.write(f"**Operation:** {res['operation']}")
        st.caption(f"Run time: {res.get('seconds')} s")

        if name == "classification":
            a, b, c = st.columns(3)
            best = [m for m in res["metrics"] if m["model"] == res["best_model"]][0]
            a.metric("Best model", res["best_model"])
            b.metric("AUC", best["auc"])
            c.metric("Accuracy", best["accuracy"])
            show_table(os.path.join(out, "classification_metrics.csv"))
            col1, col2 = st.columns(2)
            imp = pd.read_csv(os.path.join(out, "classification_feature_importance.csv"))
            col1.write("Feature importance (Random Forest)")
            col1.bar_chart(imp.set_index("feature")["importance"], horizontal=True)
            col2.write("Confusion matrix (test set)")
            cm = pd.read_csv(os.path.join(out, "classification_confusion_matrix.csv"))
            col2.dataframe(cm.pivot(index="label", columns="prediction", values="count")
                           .fillna(0).astype(int))
            st.caption(f"{res['customers']} customers, {res['positive_share_pct']}% bought "
                       f"again after {res['cutoff_date']}. Train {res['train_rows']} / "
                       f"test {res['test_rows']}.")

        elif name == "kmeans":
            a, b, c = st.columns(3)
            a.metric("Customers", f"{res['customers']:,}")
            b.metric("Best k", res["best_k"])
            c.metric("Silhouette", res["silhouette"])
            prof = show_table(os.path.join(out, "kmeans_cluster_profile.csv"))
            col1, col2 = st.columns(2)
            if prof is not None:
                col1.write("Customers per segment")
                col1.bar_chart(prof.set_index("segment")["customers"])
            ks = pd.read_csv(os.path.join(out, "kmeans_k_selection.csv"))
            col2.write("Silhouette score by k")
            col2.line_chart(ks.set_index("k")["silhouette"])

        elif name == "fpgrowth":
            a, b, c = st.columns(3)
            a.metric("Baskets (invoices)", f"{res['baskets']:,}")
            b.metric("Frequent itemsets", res["frequent_itemsets"])
            c.metric("Rules", res["rules"])
            st.write("Top rules by lift")
            show_table(os.path.join(out, "fpgrowth_rules.csv"))
            with st.expander("Most frequent itemsets"):
                show_table(os.path.join(out, "fpgrowth_itemsets.csv"))

        elif name == "timeseries":
            a, b, c, d = st.columns(4)
            a.metric("Total revenue", f"{res['total_revenue']:,.0f}")
            b.metric("Best month", res["best_month"])
            c.metric("Busiest hour", f"{res['busiest_hour']}:00")
            d.metric("Top country", res["top_country"])
            monthly = pd.read_csv(os.path.join(out, "timeseries_monthly.csv"))
            st.write("Monthly revenue")
            st.line_chart(monthly.set_index("month")["revenue"])
            col1, col2 = st.columns(2)
            countries = pd.read_csv(os.path.join(out, "timeseries_top_countries.csv"))
            col1.write("Top countries by revenue")
            col1.bar_chart(countries.set_index("country")["revenue"].head(10))
            wh = pd.read_csv(os.path.join(out, "timeseries_weekday_hour.csv"))
            col2.write("Orders by weekday and hour")
            pivot = wh.pivot_table(index="weekday", columns="hour", values="orders",
                                   aggfunc="sum").fillna(0).astype(int)
            col2.dataframe(pivot.style.background_gradient(cmap="Blues", axis=None))
            with st.expander("Monthly table / top products"):
                st.dataframe(monthly, hide_index=True)
                show_table(os.path.join(out, "timeseries_top_products.csv"))


def page_results():
    st.header("5. Results")
    done = [j for j in jobs.list_jobs() if jobs.read_summary(j)]
    if not done:
        st.info("No results yet. Results appear here when a job finishes.")
        return
    ids = [j["id"] for j in done]
    labels = {j["id"]: f"{j['id']} - {j['job_type']} - {j['dataset_name']} - {j['status']}"
              for j in done}
    default = st.session_state.get("job_id")
    job_id = st.selectbox("Job", ids, index=ids.index(default) if default in ids else 0,
                          format_func=lambda x: labels[x])
    st.session_state["job_id"] = job_id
    job = jobs.get_job(job_id)
    summary = jobs.read_summary(job)
    out = job["output_dir"]
    st.caption(f"Results stored in cloud storage: `{out}`")

    if summary["job"] == "prep":
        render_prep(summary, out)
    else:
        render_analytics(summary, out)

    st.subheader("Download outputs")
    st.download_button("⬇ Download all results (zip)", zip_folder(out),
                       file_name=f"{job_id}_results.zip", mime="application/zip",
                       type="primary")
    files = sorted(Path(out).glob("*.csv")) + [Path(out) / "summary.json"]
    cols = st.columns(3)
    for i, f in enumerate(files):
        if f.exists():
            cols[i % 3].download_button(f.name, f.read_bytes(), file_name=f.name,
                                        key=f"dl_{job_id}_{f.name}")


# ------------------------------------------------------------------ performance
BENCH_DIR = settings.DATA_ROOT / "benchmark"
BENCH_LOG = BENCH_DIR / "benchmark.log"
BENCH_PID = BENCH_DIR / "benchmark.pid"


def bench_running():
    if not BENCH_PID.exists():
        return False
    try:
        os.kill(int(BENCH_PID.read_text().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def start_benchmark(source, workers, runs, scale):
    import subprocess
    import sys
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    project = settings.PROJECT_DIR
    run = (f'"{sys.executable}" benchmark/run_benchmark.py --input "{source}" '
           f"--workers {workers} --runs {runs} --scale-factor {scale}")
    analyze = f'"{sys.executable}" benchmark/analyze_benchmark.py'
    env = dict(os.environ, BENCH_DIR=str(BENCH_DIR))
    with open(BENCH_LOG, "a") as log:
        log.write(f"\n=== benchmark started {pd.Timestamp.now():%Y-%m-%d %H:%M:%S} ===\n")
        proc = subprocess.Popen(["bash", "-c", f"{run} && {analyze}"], cwd=project, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    BENCH_PID.write_text(str(proc.pid))


def page_performance():
    st.header("6. Performance evaluation")
    st.write("Runs the same Spark tasks (time-based aggregation, K-Means, FP-Growth) on the "
             "same data with 1, 2, 4 and 8 workers (executors with 1 core each), several "
             "times each, then computes speedup and efficiency.")
    status = cluster_status()
    if status:
        st.caption(f"Cluster: {status.get('cores', '?')} cores available on "
                   f"{len(status.get('workers', []))} worker process(es).")
    running = bench_running()
    ds = dataset_picker()
    if ds:
        source = ds.get("prepared_path") or ds["raw_path"]
        if not ds.get("prepared_path"):
            st.warning("This dataset is not prepared yet - prepare it first for cleaner results.")
        c1, c2, c3 = st.columns(3)
        workers = c1.text_input("Workers to test", "1,2,4,8")
        runs = c2.number_input("Runs per configuration", 1, 5, 2)
        scale = c3.number_input("Scale factor (copy the data N times)", 1, 10, 2)
        st.caption("Tip: do not submit other jobs while the benchmark is running, so the "
                   "measurements are fair. If it stops, start it again: finished runs are kept.")
        if st.button("Start benchmark", type="primary", disabled=running):
            start_benchmark(source, workers, runs, scale)
            st.rerun()
    if running:
        st.info("⏳ Benchmark running...")
    if st.button("Delete old measurements", disabled=running):
        import shutil
        shutil.rmtree(BENCH_DIR, ignore_errors=True)
        st.rerun()

    @st.fragment(run_every=5 if running else None)
    def bench_log():
        if running and not bench_running():   # finished: reload the page to show results
            st.rerun(scope="app")
        st.code(jobs.tail(str(BENCH_LOG), 30) or "(no benchmark yet)", language="text")
    with st.expander("Benchmark log", expanded=running):
        bench_log()

    table = BENCH_DIR / "benchmark_results.csv"
    if table.exists() and not running:
        st.subheader("Results")
        show_table(str(table))
        cols = st.columns(2)
        for col, name in zip(cols, ["chart_execution_time.png", "chart_speedup.png"]):
            img = BENCH_DIR / name
            if img.exists():
                col.image(str(img))
        files = [table, BENCH_DIR / "benchmark_raw.csv", BENCH_DIR / "benchmark_results.md",
                 BENCH_DIR / "chart_execution_time.png", BENCH_DIR / "chart_speedup.png"]
        dl = st.columns(len(files))
        for c, f in zip(dl, files):
            if f.exists():
                c.download_button(f.name, f.read_bytes(), file_name=f.name, key=f"b_{f.name}")


# ------------------------------------------------------------------ layout
if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]
with st.sidebar:
    st.markdown("### ⚡ Spark Service")
    st.radio("Menu", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Platform: {settings.CLOUD_NAME}")
    st.caption(f"Master: {settings.SPARK_MASTER}")

{"Home": page_home, "1. Upload dataset": page_upload, "2. Prepare data": page_prepare,
 "3. Analytics & ML": page_analytics, "4. Jobs": page_jobs,
 "5. Results": page_results, "6. Performance": page_performance}[st.session_state["page"]]()
