"""
Runs one job in the background:  python runner.py <job_id>

1. waits in the queue until no other job is running
2. calls spark-submit on the cluster (SPARK_MASTER) with the job's script and arguments
3. saves status, start/end time, Spark application id and error message in the job history
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime

import jobs
import settings


def spark_submit_path():
    found = shutil.which("spark-submit")
    if found:
        return found
    import pyspark
    name = "spark-submit.cmd" if os.name == "nt" else "spark-submit"
    return os.path.join(os.path.dirname(pyspark.__file__), "bin", name)


def build_command(job):
    params = json.loads(job["params"])
    script = "prep.py" if job["job_type"] == "prep" else "analytics.py"
    cmd = [spark_submit_path(),
           "--master", settings.SPARK_MASTER,
           "--name", f"{job['job_type']}-{job['id']}",
           "--conf", "spark.log.level=WARN",
           "--py-files", str(settings.JOBS_DIR / "common.py")]
    cmd += shlex.split(settings.SPARK_SUBMIT_ARGS)
    cmd += shlex.split(params.pop("spark_args", ""))
    cmd.append(str(settings.JOBS_DIR / script))
    for key, value in params.items():
        if value is None or value == "" or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        cmd += [flag] if value is True else [flag, str(value)]
    cmd += ["--results-out", job["output_dir"]]
    return cmd


def find_error(log_text):
    """Return the most useful lines of a failed Spark log."""
    lines = [l.rstrip() for l in log_text.splitlines() if l.strip()]
    keys = ("Error", "Exception", "Traceback", "failed")
    hits = [l for l in lines if any(k in l for k in keys) and "WARN" not in l]
    picked = hits[-8:] if hits else lines[-8:]
    return "\n".join(picked)[-2000:]


def main(job_id):
    job = jobs.get_job(job_id)
    # wait in the queue (status stays 'queued')
    while not jobs.claim_if_free(job_id):
        jobs.cleanup_stale()
        time.sleep(2)

    job = jobs.get_job(job_id)
    os.makedirs(job["output_dir"], exist_ok=True)
    cmd = build_command(job)
    env = dict(os.environ, PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable)

    start = time.time()
    with open(job["log_path"], "w", encoding="utf-8") as log:
        log.write(f"[{datetime.now():%H:%M:%S}] command: {' '.join(cmd)}\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                cwd=str(settings.JOBS_DIR))
        # pick up the Spark application id as soon as the driver prints it
        app_id = None
        while proc.poll() is None:
            time.sleep(2)
            if not app_id:
                m = re.search(r"SPARK_APP_ID=(\S+)", jobs.tail(job["log_path"], 400))
                if m:
                    app_id = m.group(1)
                    jobs.update_job(job_id, spark_app_id=app_id)
    duration = round(time.time() - start, 1)

    log_text = jobs.tail(job["log_path"], 4000)
    if not app_id:
        m = re.search(r"SPARK_APP_ID=(\S+)", log_text)
        app_id = m.group(1) if m else None
    summary_ok = os.path.exists(os.path.join(job["output_dir"], "summary.json"))

    if proc.returncode == 0 and summary_ok:
        jobs.update_job(job_id, status="completed", finished_at=jobs.now(),
                        duration_s=duration, spark_app_id=app_id)
        if job["job_type"] == "prep":
            params = json.loads(job["params"])
            jobs.set_prepared(job["dataset_id"], params["prepared_out"])
    else:
        jobs.update_job(job_id, status="failed", finished_at=jobs.now(), duration_s=duration,
                        spark_app_id=app_id,
                        error=find_error(log_text) or f"spark-submit exit code {proc.returncode}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:  # never leave a job stuck in 'running'
        jobs.update_job(sys.argv[1], status="failed", finished_at=jobs.now(),
                        error=f"Runner error: {type(e).__name__}: {e}")
        raise
