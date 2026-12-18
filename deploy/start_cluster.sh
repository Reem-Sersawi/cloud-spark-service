#!/usr/bin/env bash
# Starts a Spark standalone cluster in this machine (container): 1 master + 1 worker process.
# The worker offers WORKER_CORES cores; each job decides how many executors it uses
# (spark.cores.max with 1 core per executor), which is how we test 1, 2, 4 and 8 workers.
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export SPARK_HOME="$(python -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')"
export SPARK_LOG_DIR="${SPARK_LOG_DIR:-$HOME/spark-logs}"
export SPARK_PID_DIR="$SPARK_LOG_DIR"
mkdir -p "$SPARK_LOG_DIR"

HOST="${SPARK_HOST:-$(hostname)}"
WORKER_CORES="${WORKER_CORES:-8}"
WORKER_MEMORY="${WORKER_MEMORY:-10g}"

"$SPARK_HOME/sbin/spark-daemon.sh" start org.apache.spark.deploy.master.Master 1 \
    --host "$HOST" --port 7077 --webui-port 8080
sleep 3
"$SPARK_HOME/sbin/spark-daemon.sh" start org.apache.spark.deploy.worker.Worker 1 \
    --cores "$WORKER_CORES" --memory "$WORKER_MEMORY" --webui-port 8081 \
    "spark://$HOST:7077"
sleep 3
echo "Spark master: spark://$HOST:7077   UI: http://<public-ip>:8080"
