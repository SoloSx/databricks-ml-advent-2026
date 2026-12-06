# Databricks notebook source
import json
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
for name, default in {"source_commit_ts": "", "rows_changed": "0",
                      "online_wait_minutes": "45", "fail_task": ""}.items():
    dbutils.widgets.text(name, default)
arg = dbutils.widgets.get

# COMMAND ----------

import time
from datetime import datetime, timezone

import pandas as pd
from databricks.sdk import WorkspaceClient

from taxi_demand.features import CATALOG, FEATURE_NAMES, SCHEMA
from taxi_demand.retrain import maybe_fail

maybe_fail("publish_online", arg("fail_task"))
w = WorkspaceClient()
commit_ts = datetime.fromisoformat(arg("source_commit_ts")) if arg("source_commit_ts").strip() else None
must_wait = commit_ts is not None and int(arg("rows_changed")) > 0  # ソースが変わっていなければ待たない
wait_seconds = int(arg("online_wait_minutes")) * 60


def to_utc(ts) -> datetime | None:
    """SDKが返すprotobufのTimestampを、UTCのdatetimeにする"""
    return datetime.fromtimestamp(ts.seconds + ts.nanos / 1e9, tz=timezone.utc) if ts else None


def online_status() -> pd.DataFrame:
    rows = []
    for name in FEATURE_NAMES:
        full_name = f"{CATALOG}.{SCHEMA}.{name}"
        for mf in w.feature_engineering.list_materialized_features(feature_name=full_name):
            if mf.is_online:
                # オンラインのテーブルはLakebaseの同期テーブルなので、最後の同期の開始と終了の時刻を読む
                last = w.postgres.get_synced_table(name=f"synced_tables/{mf.table_name}").status.last_sync
                rows.append({"feature_name": full_name, "table_name": mf.table_name, "job_id": mf.job_id,
                             "last_materialization_time": mf.last_materialization_time,  # 比べずに表示だけする
                             "sync_start": to_utc(last.sync_start_time) if last else None,
                             "sync_end": to_utc(last.sync_end_time) if last else None})
    return pd.DataFrame(rows)


started = time.monotonic()
while True:
    status = online_status()
    if status.empty:
        raise RuntimeError("オンラインに実体化された特徴量が見つからない(11日目の実体化を確認する)")
    # MERGEのコミットより後に始まった同期が、すべてのオンラインのテーブルで終わるまで待つ
    start, end = status["sync_start"], status["sync_end"]
    if not must_wait or (start.notna().all() and end.notna().all() and (start >= commit_ts).all()):
        break
    if time.monotonic() - started > wait_seconds:
        display(status)
        raise TimeoutError(f"{wait_seconds}秒待っても、オンラインの特徴量が{commit_ts}より後に更新されなかった")
    time.sleep(60)

display(status)
latest = status["sync_end"].max()
values = {
    "online_synced_at": latest.isoformat() if pd.notna(latest) else "",
    "online_lag_seconds": (latest - commit_ts).total_seconds() if must_wait else None,
    "waited_seconds": round(time.monotonic() - started, 1),
}
for key, value in values.items():
    dbutils.jobs.taskValues.set(key=key, value=value)
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
