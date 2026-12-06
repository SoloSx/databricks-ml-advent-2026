# Databricks notebook source
# ジョブadvent2026-ops-replayのタスク。運用DBのパスワードはシークレットスコープadvent2026から読む

# COMMAND ----------

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

# replay.pyはtaxi_demand.ops_dbのconnectをimportするので、ワークスペースには8日目の版のops_db.pyを置く
from taxi_demand.replay import insert_window, load_month

SCOPE = "advent2026"
TLC_DIR = Path("/Volumes/advent2026/raw/landing/tlc/yellow")  # 19日目でTLCの月次Parquetを置いた場所
REPLAY_END = datetime(2025, 7, 1)  # 2025-06の外は再生しない

dbutils.widgets.text("pg_host", "")
dbutils.widgets.text("pg_user", "replay_writer")
dbutils.widgets.text("hours", "1")
pg_host = dbutils.widgets.get("pg_host")
pg_user = dbutils.widgets.get("pg_user")
hours = int(dbutils.widgets.get("hours"))

# COMMAND ----------

password = dbutils.secrets.get(scope=SCOPE, key="ops-db-writer-password")

with psycopg.connect(
    host=pg_host, port=5432, dbname="taxi_ops", user=pg_user, password=password,
    sslmode="require", autocommit=True, application_name="advent2026-ops-replay",
) as conn:
    latest = conn.execute("SELECT max(pickup_datetime) FROM public.trips_live").fetchone()[0]
    start = latest.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1) if latest else datetime(2025, 6, 1)
    end = min(start + timedelta(hours=hours), REPLAY_END)
    inserted = insert_window(conn, load_month(TLC_DIR), start, end) if start < end else 0

result = (
    f"{start:%Y-%m-%d %H:%M}..{end:%Y-%m-%d %H:%M} inserted={inserted} "
    f"finished_at={datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
)
print(result)
dbutils.notebook.exit(result)
