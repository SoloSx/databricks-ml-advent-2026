# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.3"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
import time

# リポジトリを置いたワークスペースのパス。Git Foldersを扱う後日の記事で移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

# 1日目と同じく、TLCの現地時刻をそのまま扱うため、セッションのタイムゾーンをUTCにする
spark.conf.set("spark.sql.session.timeZone", "UTC")
timings = {}

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from taxi_demand.online import ensure_online_store

fe = FeatureEngineeringClient()
store, timings["store_available"] = ensure_online_store(fe)
print(store.name, store.state, store.capacity, timings["store_available"])

# COMMAND ----------

from taxi_demand.data import DEMAND_TABLE

display(spark.sql(f"SHOW TBLPROPERTIES {DEMAND_TABLE} ('delta.enableChangeDataFeed')"))
display(spark.sql(f"""
  SELECT COUNT(*) AS n_rows, COUNT(DISTINCT zone_id) AS n_zones,
         MIN(pickup_hour) AS min_hour, MAX(pickup_hour) AS max_hour
  FROM {DEMAND_TABLE}
"""))
display(spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 5").select("version", "timestamp", "operation"))

# COMMAND ----------

from taxi_demand.features import get_registered_features
from taxi_demand.online import materialize_demand_features

features = get_registered_features(fe)
# tagsとbudget_policy_idはPrivate Preview。使えないワークスペースでは COST_KWARGS = {} にする
COST_KWARGS = {
    "tags": {"project": "advent2026", "day": "11"},
    "budget_policy_id": "<advent2026-day11のポリシーID>",
}

t0 = time.perf_counter()
materialized = materialize_demand_features(fe, features, COST_KWARGS)
timings["materialize_call"] = time.perf_counter() - t0
print(f"materialize_features: {timings['materialize_call']:.1f}秒")
for mf in materialized:
    print(mf.feature_name, mf.is_online, mf.table_name, mf.job_id)

# COMMAND ----------

import pandas as pd
from databricks.sdk import WorkspaceClient
from taxi_demand.online import (
    OFFLINE_PREFIX, ONLINE_PREFIX, find_tables, materialization_timeline, tables_have_all_zones, wait_until,
)

wait_until(lambda: tables_have_all_zones(spark, OFFLINE_PREFIX), timeout_s=3600, interval_s=30)
wait_until(lambda: tables_have_all_zones(spark, ONLINE_PREFIX), timeout_s=3600, interval_s=30)

w = WorkspaceClient()
offline_tables, online_tables = find_tables(spark, OFFLINE_PREFIX), find_tables(spark, ONLINE_PREFIX)
for table in offline_tables + online_tables:
    print(table, spark.table(table).count())
    spark.table(table).printSchema()
# 秒数は、テーブルごとのマテリアライズのジョブの最初の実行の開始から
display(pd.DataFrame(materialization_timeline(w, fe, features)))

# COMMAND ----------

from pyspark.sql import functions as F
from taxi_demand.features import FEATURE_NAMES
from taxi_demand.online import ENTITY_COL, as_of, feature_columns, source_offline_table

for table in online_tables:
    df = spark.table(table)
    cols = feature_columns(df, FEATURE_NAMES)
    offline_table = source_offline_table(w, table)
    print(table, df.columns, offline_table, as_of(spark, offline_table))
    display(df.agg(
        F.count("*").alias("n_rows"),
        F.countDistinct(ENTITY_COL).alias("n_zones"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in cols],
        *[F.sum(c).alias(f"sum_{c}") for c in cols],
    ))
    display(df.where(F.col(ENTITY_COL).isin(161, 236, 237)).orderBy(ENTITY_COL))

# COMMAND ----------

from datetime import datetime

from taxi_demand.data import LABEL_COL
from taxi_demand.online import TIMESERIES_COL, compare_values, training_values_at

EXPECTED_AT = datetime(2025, 6, 1)  # 最後の行(2025-05-31 23:00)までを使った特徴量の時刻
results = []
for online_table in online_tables:
    online_df = spark.table(online_table)
    cols = feature_columns(online_df, FEATURE_NAMES)
    offline_table = source_offline_table(w, online_table)
    ts = as_of(spark, offline_table)
    offline_at = spark.table(offline_table).where(F.col(TIMESERIES_COL) == F.lit(ts))
    results.append({"compare": f"offline {ts}", "online": online_table,
                    **compare_values(online_df, offline_at, cols)})
    target = [f for f in features if f.full_name.split(".")[-1] in cols]
    for at in sorted({ts, EXPECTED_AT}):
        trained = training_values_at(fe, target, online_df, LABEL_COL, at)
        results.append({"compare": f"create_training_set {at}", "online": online_table,
                        **compare_values(online_df, trained, cols)})
display(pd.DataFrame(results))

# COMMAND ----------

from datetime import timedelta

from taxi_demand.data import DEMAND_TABLE

# pickups_same_hour_1wのオフラインのテーブルの行が、どの時刻の乗車数かを確かめる
same_hour = [f for f in features if f.full_name.endswith("pickups_same_hour_1w")]
same_hour_table = next(t for t in offline_tables if "pickups_same_hour_1w" in spark.table(t).columns)


def value_at(table: str, column: str, zone: int, at: datetime):
    row = spark.table(table).where((F.col(ENTITY_COL) == zone) & (F.col(TIMESERIES_COL) == F.lit(at))).first()
    return row[column] if row else None


checks = []
for zone, at in [(237, datetime(2025, 3, 3, 8)), (161, EXPECTED_AT)]:
    keys = spark.createDataFrame([(zone,)], f"{ENTITY_COL} int")
    checks.append({
        "zone_id": zone, "at": at,
        "create_training_set": training_values_at(fe, same_hour, keys, LABEL_COL, at).first()["pickups_same_hour_1w"],
        "offline_row_at": value_at(same_hour_table, "pickups_same_hour_1w", zone, at),
        "source_168h_before": value_at(DEMAND_TABLE, "pickup_count", zone, at - timedelta(hours=168)),
        "source_1h_before": value_at(DEMAND_TABLE, "pickup_count", zone, at - timedelta(hours=1)),
    })
display(pd.DataFrame(checks))

# COMMAND ----------

from datetime import timezone

from taxi_demand.data import DEMAND_TABLE, append_zone_hours
from taxi_demand.features import FEATURE_NAMES
from taxi_demand.online import (
    as_of, latest_version, snapshot, synced_last_sync_time, table_fingerprint, watch_changes,
)

probes = {}
for t in offline_tables:
    probes[f"offline:{t}"] = lambda t=t: (latest_version(spark, t), as_of(spark, t))
for t in online_tables:
    probes[f"online:{t}"] = lambda t=t: table_fingerprint(spark, t, FEATURE_NAMES)
    probes[f"sync:{t}"] = lambda t=t: synced_last_sync_time(w, t)


def run_round(start: str, end: str) -> list[dict]:
    before = snapshot(probes)
    append_zone_hours(spark, start, end)
    commit = spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 1").first()
    # タイムゾーンなしで返るコミットの時刻を、検知した時刻と同じUTCのdatetimeにそろえる
    committed_at = commit["timestamp"].astimezone(timezone.utc)
    changed = watch_changes(probes, before)
    rows = [{"probe": "commit", "at": committed_at, "seconds": 0.0,
             "before": None, "after": f'{commit["version"]} {commit["operation"]}'}]
    for name in probes:
        if name in changed:
            at, b, a = changed[name]
            rows.append({"probe": name, "at": at, "seconds": (at - committed_at).total_seconds(),
                         "before": str(b), "after": str(a)})
        else:
            rows.append({"probe": name, "at": None, "seconds": None, "before": str(before[name]), "after": "変化なし"})
    return rows

# COMMAND ----------

# 追加の前後で、ゾーン161のオフラインの2025-06-01 01:00の行(書き込み済みの行)が変わるかも見る
watch_at = datetime(2025, 6, 1, 1)
before_rows = {t: spark.table(t).where((F.col(ENTITY_COL) == 161) & (F.col(TIMESERIES_COL) == F.lit(watch_at))).first()
               for t in offline_tables}
round1 = run_round("2025-06-01 00:00:00", "2025-06-01 01:00:00")
display(pd.DataFrame(round1))
for t in offline_tables:
    print(t, before_rows[t], spark.table(t).where((F.col(ENTITY_COL) == 161) & (F.col(TIMESERIES_COL) == F.lit(watch_at))).first())

# COMMAND ----------

from taxi_demand.online import watch_timeline


def commit_hour(start: str, end: str) -> dict:
    append_zone_hours(spark, start, end)
    commit = spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 1").first()
    return {"probe": "commit", "at": commit["timestamp"].astimezone(timezone.utc),
            "before": None, "after": f'{commit["version"]} {commit["operation"]} {start}'}


# 2回目は01:00を追加し、3回目はその60秒後(2回目で動いたマテリアライズの実行中)に02:00を追加する
commits = [commit_hour("2025-06-01 01:00:00", "2025-06-01 02:00:00")]
time.sleep(60)
commits.append(commit_hour("2025-06-01 02:00:00", "2025-06-01 03:00:00"))
timeline = commits + watch_timeline(probes, duration_s=1500)
display(pd.DataFrame(timeline).sort_values("at"))

# COMMAND ----------

from taxi_demand.online import run_history

# マテリアライズのジョブの実行と、オンラインのテーブルの同期の更新の記録
display(pd.DataFrame(run_history(w, fe, features)))
for t in offline_tables:
    display(spark.sql(f"DESCRIBE HISTORY {t} LIMIT 10").select("version", "timestamp", "operation"))

# COMMAND ----------

# ストアを消すときだけTrueにする。Falseのままなら、ノートブックをまとめて実行しても消さない
DELETE_ONLINE_STORE = False

if DELETE_ONLINE_STORE:
    from taxi_demand.features import FEATURE_NAMES

    for name in FEATURE_NAMES:
        mfs = fe.list_materialized_features(feature_name=f"advent2026.features.{name}")
        for mf in [mf for mf in mfs if not mf.is_online]:
            fe.delete_materialized_feature(materialized_feature=mf)
    fe.delete_online_store(name="advent2026-online")
