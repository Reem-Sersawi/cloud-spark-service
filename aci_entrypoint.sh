#!/usr/bin/env bash
# Startup script for Azure Container Instances (ACI).
# The container clones the GitHub repo and runs this script. It:
#   1. installs Java (needed by Spark) and the Python packages
#   2. starts the Spark standalone cluster (1 master + 1 worker)
#   3. starts an HTTPS proxy (Caddy) and runs the Streamlit web app on port 8501
# Datasets and results are written to the Azure Files share mounted at DATA_ROOT (/data).
set -e
cd "$(dirname "$0")/.."
export DEBIAN_FRONTEND=noninteractive

echo "== installing Java"
if ! command -v java >/dev/null 2>&1; then
    apt-get update
    apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
        || apt-get install -y --no-install-recommends openjdk-21-jre-headless procps
fi
java -version

echo "== installing Python packages"
python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

DATA_ROOT="${DATA_ROOT:-/data}"
APP_STATE_DIR="${APP_STATE_DIR:-/opt/state}"
mkdir -p "$DATA_ROOT" "$APP_STATE_DIR"
HOST="$(hostname)"

cat > .env <<EOF
CLOUD_NAME=${CLOUD_NAME:-Microsoft Azure (Container Instances + Azure Files)}
DATA_ROOT=$DATA_ROOT
APP_STATE_DIR=$APP_STATE_DIR
SPARK_MASTER=spark://$HOST:7077
SPARK_SUBMIT_ARGS=${SPARK_SUBMIT_ARGS:---driver-memory 2g --executor-memory 1g}
SPARK_UI_URL=${SPARK_UI_URL:-}
SPARK_MASTER_JSON=http://localhost:8080/json/
EOF

# Job history (SQLite) runs on the local disk and is copied to the file share every
# minute, so datasets, jobs and results are still listed after a container restart.
BACKUP_DIR="$DATA_ROOT/state"
mkdir -p "$BACKUP_DIR"
if [ -f "$BACKUP_DIR/jobs.db" ]; then
    echo "== restoring job history from $BACKUP_DIR"
    cp "$BACKUP_DIR/jobs.db" "$APP_STATE_DIR/jobs.db"
    cp -r "$BACKUP_DIR/logs" "$APP_STATE_DIR/" 2>/dev/null || true
fi
(
    while true; do
        sleep 60
        [ -f "$APP_STATE_DIR/jobs.db" ] || continue
        .venv/bin/python - "$APP_STATE_DIR/jobs.db" "$BACKUP_DIR/jobs.db.tmp" <<'PY' \
            && mv -f "$BACKUP_DIR/jobs.db.tmp" "$BACKUP_DIR/jobs.db"
import sqlite3, sys
src, dst = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
src.backup(dst)
dst.close(); src.close()
PY
        cp -r "$APP_STATE_DIR/logs" "$BACKUP_DIR/" 2>/dev/null || true
    done
) &

echo "== starting Spark cluster ($WORKER_CORES cores)"
export SPARK_LOG_DIR="$APP_STATE_DIR/spark-logs"
bash deploy/start_cluster.sh

# HTTPS: Caddy gets a free Let's Encrypt certificate for the public address and
# forwards https://<PUBLIC_HOST> to the web app. The app also stays on port 8501.
if [ -n "${PUBLIC_HOST:-}" ]; then
    echo "== starting HTTPS proxy for $PUBLIC_HOST"
    CADDY_VERSION=2.8.4
    if curl -fsSL "https://github.com/caddyserver/caddy/releases/download/v${CADDY_VERSION}/caddy_${CADDY_VERSION}_linux_amd64.tar.gz" \
        | tar -xz -C /usr/local/bin caddy; then
        caddy reverse-proxy --from "$PUBLIC_HOST" --to localhost:8501 &
    else
        echo "Caddy download failed - the app is still available on port 8501"
    fi
fi

echo "== starting web app on port 8501"
exec .venv/bin/streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0 \
    --server.headless true
