# Databricks notebook source
import json
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")
for name, default in {"as_of": "", "replay_start": "2025-06-01 00:00:00",
                      "job_run_id": "", "fail_task": ""}.items():
    dbutils.widgets.text(name, default)
arg = dbutils.widgets.get

# COMMAND ----------

from datetime import timedelta

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

from taxi_demand.retrain import (
    MODEL_NAME, PREDICTIONS_TABLE, fmt_hour, hourly_keys, maybe_fail, parse_hour, score_version,
)

maybe_fail("batch_predict", arg("fail_task"))
as_of = parse_hour(arg("as_of"), "as_of")
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
      zone_id INT NOT NULL, pickup_hour TIMESTAMP NOT NULL, prediction DOUBLE,
      model_version INT, scored_at TIMESTAMP, job_run_id BIGINT
    ) COMMENT 'ゾーン別、1時間ごとの乗車数のバッチ推論の結果'
""")
spark.sql(f"ALTER TABLE {PREDICTIONS_TABLE} SET TAGS ('project' = 'advent2026', 'day' = '14')")

mlflow.set_registry_uri("databricks-uc")
champion_version = int(MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version)
# collectしたTIMESTAMPはPythonのプロセスのタイムゾーンに変換されるので、セッションのタイムゾーン(UTC)の文字列で受け取る
last_hour = spark.sql(
    f"SELECT date_format(max(pickup_hour), 'yyyy-MM-dd HH:mm:ss') AS h FROM {PREDICTIONS_TABLE}"
).first().h
first_hour = (parse_hour(arg("replay_start"), "replay_start") if last_hour is None
              else parse_hour(last_hour, "last_hour") + timedelta(hours=1))
values = {"model_version": champion_version, "first_hour": fmt_hour(first_hour),
          "last_hour": fmt_hour(as_of), "rows_inserted": 0}

# COMMAND ----------

if first_hour <= as_of:
    (
        score_version(FeatureEngineeringClient(), champion_version, hourly_keys(spark, first_hour, as_of))
        .select(
            F.col("zone_id").cast("int").alias("zone_id"),
            F.col("pickup_hour").cast("timestamp").alias("pickup_hour"),
            F.col("prediction").cast("double").alias("prediction"),
            F.lit(champion_version).cast("int").alias("model_version"),
            F.current_timestamp().alias("scored_at"),
            F.lit(arg("job_run_id") or None).cast("bigint").alias("job_run_id"),
        )
        .createOrReplaceTempView("new_predictions")
    )
    version_before = spark.sql(f"DESCRIBE HISTORY {PREDICTIONS_TABLE} LIMIT 1").first().version
    spark.sql(f"""
        MERGE INTO {PREDICTIONS_TABLE} AS t
        USING new_predictions AS s
        ON t.zone_id = s.zone_id AND t.pickup_hour = s.pickup_hour
        WHEN NOT MATCHED THEN INSERT *
    """)
    merge_commit = (
        spark.sql(f"DESCRIBE HISTORY {PREDICTIONS_TABLE} LIMIT 10")
        .where(f"version > {version_before} AND operation = 'MERGE'")
        .first()
    )
    if merge_commit is not None:
        values["rows_inserted"] = int((merge_commit.operationMetrics or {}).get("numTargetRowsInserted", "0"))

for key, value in values.items():
    dbutils.jobs.taskValues.set(key=key, value=value)
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
