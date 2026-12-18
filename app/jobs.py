"""
Job history (SQLite) and job submission.

A job goes through: queued -> running -> completed / failed.
submit_job() only saves the job as 'queued' and starts runner.py in the background.
runner.py waits until no other job is running, then calls spark-submit.
"""
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime

import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT,
    format TEXT,
    raw_path TEXT,
    size_bytes INTEGER,
    uploaded_at TEXT,
    prepared_path TEXT,
    prepared_at TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    dataset_id TEXT,
    job_type TEXT,
    params TEXT,
    status TEXT,
    submitted_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    duration_s REAL,
    error TEXT,
    spark_app_id TEXT,
    log_path TEXT,
    output_dir TEXT,
    pid INTEGER
);
"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def connect():
    con = sqlite3.connect(settings.DB_PATH, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def new_id(prefix):
    return f"{prefix}_{datetime.now():%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"


# ---------------------------------------------------------------- datasets
def add_dataset(name, fmt, raw_path, size_bytes):
    ds_id = new_id("ds")
    with connect() as con:
        con.execute("INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?)",
                    (ds_id, name, fmt, str(raw_path), size_bytes, now(), None, None))
    return ds_id


def dataset_dir(ds_id):
    return settings.DATASETS_DIR / ds_id


def list_datasets():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM datasets ORDER BY uploaded_at DESC")]


def get_dataset(ds_id):
    with connect() as con:
        r = con.execute("SELECT * FROM datasets WHERE id=?", (ds_id,)).fetchone()
    return dict(r) if r else None


def set_prepared(ds_id, path):
    with connect() as con:
        con.execute("UPDATE datasets SET prepared_path=?, prepared_at=? WHERE id=?",
                    (str(path), now(), ds_id))


# ---------------------------------------------------------------- jobs
def submit_job(ds_id, job_type, params):
    """job_type: 'prep' or 'analytics'. params: dict of script arguments."""
    job_id = new_id("job")
    out_dir = settings.RESULTS_DIR / job_id
    log_path = settings.LOGS_DIR / f"{job_id}.log"
    with connect() as con:
        con.execute("INSERT INTO jobs (id, dataset_id, job_type, params, status, submitted_at, "
                    "log_path, output_dir) VALUES (?,?,?,?,?,?,?,?)",
                    (job_id, ds_id, job_type, json.dumps(params), "queued", now(),
                     str(log_path), str(out_dir)))

    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner.py")
    kwargs = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  cwd=os.path.dirname(runner))
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # keeps running if the page reloads
    subprocess.Popen([sys.executable, runner, job_id], **kwargs)
    return job_id


def list_jobs(limit=200):
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT j.*, d.name AS dataset_name FROM jobs j LEFT JOIN datasets d "
            "ON d.id = j.dataset_id ORDER BY j.submitted_at DESC LIMIT ?", (limit,))]


def get_job(job_id):
    with connect() as con:
        r = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(r) if r else None


def update_job(job_id, **fields):
    keys = ", ".join(f"{k}=?" for k in fields)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {keys} WHERE id=?", (*fields.values(), job_id))


def _alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def cleanup_stale():
    """A job left 'running' by a runner that died (container restart, killed process) is marked failed."""
    with connect() as con:
        for r in con.execute("SELECT id, pid FROM jobs WHERE status='running'").fetchall():
            if not _alive(r["pid"]):
                con.execute("UPDATE jobs SET status='failed', finished_at=?, error=? WHERE id=?",
                            (now(), "Runner process stopped unexpectedly (server restart?)",
                             r["id"]))


def claim_if_free(job_id):
    """Atomically mark the job as running if no other job is running (simple FIFO queue)."""
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        running = con.execute("SELECT COUNT(*) FROM jobs WHERE status='running'").fetchone()[0]
        first = con.execute("SELECT id FROM jobs WHERE status='queued' "
                            "ORDER BY submitted_at LIMIT 1").fetchone()
        if running == 0 and first and first[0] == job_id:
            con.execute("UPDATE jobs SET status='running', started_at=?, pid=? WHERE id=?",
                        (now(), os.getpid(), job_id))
            con.execute("COMMIT")
            return True
        con.execute("COMMIT")
        return False
    finally:
        con.close()


def read_summary(job):
    path = os.path.join(job["output_dir"], "summary.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def tail(path, n=60):
    if not path or not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])
