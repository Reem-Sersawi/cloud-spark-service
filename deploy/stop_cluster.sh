#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source .venv/bin/activate
export SPARK_HOME="$(python -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')"
export SPARK_LOG_DIR="${SPARK_LOG_DIR:-$HOME/spark-logs}"
export SPARK_PID_DIR="$SPARK_LOG_DIR"
"$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.worker.Worker 1
"$SPARK_HOME/sbin/spark-daemon.sh" stop org.apache.spark.deploy.master.Master 1
