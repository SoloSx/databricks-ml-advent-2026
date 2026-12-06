# Databricks notebook source
# MAGIC %pip install "databricks-sdk>=0.68.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

# リポジトリを置いたワークスペースのパス。Git Foldersを扱う後日の記事で移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

spark.conf.set("spark.sql.session.timeZone", "UTC")
mlflow.set_registry_uri("databricks-uc")

fe = FeatureEngineeringClient()
client = MlflowClient()
w = WorkspaceClient()
timings = {}

for pkg in ["databricks-sdk", "databricks-feature-engineering", "mlflow", "xgboost"]:
    print(pkg, mlflow.__version__ if pkg == "mlflow" else pkg_version(pkg))  # サーバーレスのMLflowはmlflow-skinnyのパッケージ

# COMMAND ----------

from taxi_demand.data import append_zone_hours

FEATURE_SOURCE = "advent2026.features.zone_hourly_demand"
# 14日目のジョブがソースに足したのは2025-06-05 12:00まで。残りの2025-06を、11日目と同じく
# raw.yellow_tripsから1時間ごとに集計して足す(すでにある行は変えない)
append_zone_hours(spark, "2025-06-01 00:00:00", "2025-07-01 00:00:00")

display(spark.sql(f"""
  SELECT date_trunc('DAY', pickup_hour) AS day, count(*) AS n_rows
  FROM {FEATURE_SOURCE}
  WHERE pickup_hour >= TIMESTAMP '2025-06-01 00:00:00'
  GROUP BY ALL
  ORDER BY day
"""))

# COMMAND ----------

from taxi_demand.features import get_registered_features
from taxi_demand.inference_log import (
    BASELINE_TABLE,
    INFERENCE_LOG,
    append_new_rows,
    build_baseline,
    create_log_table,
)
from taxi_demand.train import PERIODS

features = get_registered_features(fe)

create_log_table(spark, INFERENCE_LOG)
t0 = time.perf_counter()
n_initial = append_new_rows(fe, spark, features, w)
timings["append_initial"] = time.perf_counter() - t0

t0 = time.perf_counter()
build_baseline(fe, client, spark, features, *PERIODS["valid"])
timings["baseline"] = time.perf_counter() - t0

TAGS = "('project' = 'advent2026', 'day' = '15')"
for table in [INFERENCE_LOG, BASELINE_TABLE]:
    spark.sql(f"ALTER TABLE {table} SET TAGS {TAGS}")

LOG_SUMMARY = """
  SELECT '{name}' AS tbl, source, model_version,
         count(*) AS n_rows, count(label) AS n_labeled,
         min(request_time) AS first_request, max(request_time) AS last_request,
         min(pickup_hour) AS first_hour, max(pickup_hour) AS last_hour
  FROM {table}
  GROUP BY ALL
"""
display(spark.sql(
    LOG_SUMMARY.format(name="inference_log", table=INFERENCE_LOG)
    + " UNION ALL "
    + LOG_SUMMARY.format(name="baseline", table=BASELINE_TABLE)
))
print(n_initial, timings)

# COMMAND ----------

from databricks.sdk.service.dataquality import (
    AggregationGranularity,
    DataProfilingConfig,
    DataProfilingCustomMetric,
    DataProfilingCustomMetricType,
    DataProfilingStatus,
    InferenceLogConfig,
    InferenceProblemType,
    Monitor,
    Refresh,
    RefreshState,
)
from pyspark.sql import types as T

DOUBLE_OUTPUT = T.StructField("output", T.DoubleType()).json()

CUSTOM_METRICS = [
    DataProfilingCustomMetric(
        type=DataProfilingCustomMetricType.DATA_PROFILING_CUSTOM_METRIC_TYPE_AGGREGATE,
        name="abs_error_sum",
        input_columns=[":table"],
        definition=(
            "sum(CASE WHEN {{prediction_col}} IS NOT NULL AND {{label_col}} IS NOT NULL "
            "THEN abs({{prediction_col}} - {{label_col}}) END)"
        ),
        output_data_type=DOUBLE_OUTPUT,
    ),
    DataProfilingCustomMetric(
        type=DataProfilingCustomMetricType.DATA_PROFILING_CUSTOM_METRIC_TYPE_AGGREGATE,
        name="label_sum",
        input_columns=[":table"],
        definition=(
            "sum(CASE WHEN {{prediction_col}} IS NOT NULL AND {{label_col}} IS NOT NULL "
            "THEN {{label_col}} END)"
        ),
        output_data_type=DOUBLE_OUTPUT,
    ),
    DataProfilingCustomMetric(
        type=DataProfilingCustomMetricType.DATA_PROFILING_CUSTOM_METRIC_TYPE_DERIVED,
        name="wape",
        input_columns=[":table"],
        definition="try_divide(abs_error_sum, label_sum)",
        output_data_type=DOUBLE_OUTPUT,
    ),
    DataProfilingCustomMetric(
        type=DataProfilingCustomMetricType.DATA_PROFILING_CUSTOM_METRIC_TYPE_DRIFT,
        name="wape_delta",
        input_columns=[":table"],
        definition="{{current_df}}.wape - {{base_df}}.wape",
        output_data_type=DOUBLE_OUTPUT,
    ),
]

# COMMAND ----------

OBJECT_TYPE = "table"  # Data Profilingではいつもtable
schema_id = w.schemas.get(full_name="advent2026.ml").schema_id
table_id = w.tables.get(full_name=INFERENCE_LOG).table_id
warehouse_id = next(wh.id for wh in w.warehouses.list() if wh.name == "advent2026-wh")

ASSETS_DIR = "/Workspace/Shared/advent2026/data_profiling"
w.workspace.mkdirs(ASSETS_DIR)

config = DataProfilingConfig(
    output_schema_id=schema_id,
    assets_dir=ASSETS_DIR,
    warehouse_id=warehouse_id,
    baseline_table_name=BASELINE_TABLE,
    inference_log=InferenceLogConfig(
        problem_type=InferenceProblemType.INFERENCE_PROBLEM_TYPE_REGRESSION,
        timestamp_column="request_time",
        granularities=[
            AggregationGranularity.AGGREGATION_GRANULARITY_5_MINUTES,
            AggregationGranularity.AGGREGATION_GRANULARITY_1_DAY,
        ],
        prediction_column="prediction",
        label_column="label",
        model_id_column="model_version",
    ),
    slicing_exprs=["source", "zone_id IN (1, 132, 138)"],
    custom_metrics=CUSTOM_METRICS,
)

t0 = time.perf_counter()
info = w.data_quality.create_monitor(
    monitor=Monitor(object_type=OBJECT_TYPE, object_id=table_id, data_profiling_config=config)
)
while info.data_profiling_config.status == DataProfilingStatus.DATA_PROFILING_STATUS_PENDING:
    time.sleep(10)
    info = w.data_quality.get_monitor(object_type=OBJECT_TYPE, object_id=table_id)
timings["create_to_active"] = time.perf_counter() - t0

dp = info.data_profiling_config
print(dp.status, dp.latest_monitor_failure_message)
print(dp.profile_metrics_table_name, dp.drift_metrics_table_name, dp.dashboard_id, dp.monitor_version)

# COMMAND ----------

RUNNING = (RefreshState.MONITOR_REFRESH_STATE_PENDING, RefreshState.MONITOR_REFRESH_STATE_RUNNING)


def wait_refresh(refresh_id: int):
    while True:
        r = w.data_quality.get_refresh(object_type=OBJECT_TYPE, object_id=table_id, refresh_id=refresh_id)
        if r.state not in RUNNING:
            return r
        time.sleep(30)


def run_refresh():
    r = w.data_quality.create_refresh(
        object_type=OBJECT_TYPE,
        object_id=table_id,
        refresh=Refresh(object_type=OBJECT_TYPE, object_id=table_id),
    )
    return wait_refresh(r.refresh_id)


def describe(r) -> dict:
    return {
        "refresh_id": r.refresh_id,
        "state": r.state.value,
        "trigger": r.trigger.value if r.trigger else None,
        "seconds": (r.end_time_ms - r.start_time_ms) / 1000 if r.end_time_ms and r.start_time_ms else None,
        "message": r.message,
    }


refreshes = {}
existing = list(w.data_quality.list_refresh(object_type=OBJECT_TYPE, object_id=table_id))
if existing:
    first = max(existing, key=lambda r: r.refresh_id)
    refreshes["initial"] = describe(wait_refresh(first.refresh_id))
else:
    refreshes["initial"] = describe(run_refresh())

PROFILE_TABLE, DRIFT_TABLE = dp.profile_metrics_table_name, dp.drift_metrics_table_name
for table in [PROFILE_TABLE, DRIFT_TABLE]:
    spark.sql(f"ALTER TABLE {table} SET TAGS {TAGS}")
print(refreshes)

# COMMAND ----------

from taxi_demand.inference_log import (
    PREDICTIONS_TABLE,
    actual_counts,
    append_to_predictions_batch,
    score_keys,
)

print("1回分の目安(秒)", timings["baseline"] / 6)

WINDOW_SECONDS = 300  # Step.5のAGGREGATION_GRANULARITY_5_MINUTESに合わせる
WINDOW_DURATION = f"{WINDOW_SECONDS} seconds"
REPLAY_CHUNKS = [
    ("2025-06-01 00:00:00", "2025-06-06 00:00:00"),
    ("2025-06-06 00:00:00", "2025-06-11 00:00:00"),
    ("2025-06-11 00:00:00", "2025-06-16 00:00:00"),
    ("2025-06-16 00:00:00", "2025-06-21 00:00:00"),
    ("2025-06-21 00:00:00", "2025-06-26 00:00:00"),
    ("2025-06-26 00:00:00", "2025-07-01 00:00:00"),
]


def sleep_until_next_window(margin_seconds: int = 5) -> datetime:
    """次の5分の区切りまで待ち、その時刻(UTC)を返す。"""
    now = time.time()
    start = (int(now) // WINDOW_SECONDS + 1) * WINDOW_SECONDS
    time.sleep(start - now + margin_seconds)
    return datetime.fromtimestamp(start, tz=timezone.utc)


replay_log = []
for start, end in REPLAY_CHUNKS:
    window_start = sleep_until_next_window()
    t0 = time.perf_counter()
    keys = actual_counts(spark, start, end).select("zone_id", "pickup_hour")
    append_to_predictions_batch(spark, score_keys(fe, client, keys))
    replay_log.append({
        "period": f"{start[:10]}〜{end[:10]}",
        "window_start": window_start,
        "seconds": round(time.perf_counter() - t0, 1),
    })

REPLAY_FROM = replay_log[0]["window_start"].strftime("%Y-%m-%d %H:%M:%S")  # UTC
display(spark.createDataFrame(replay_log))

replay_windows = spark.sql(f"""
  SELECT scored_at, window(scored_at, '{WINDOW_DURATION}').start AS window_start,
         min(pickup_hour) AS first_hour, max(pickup_hour) AS last_hour, count(*) AS n_rows
  FROM {PREDICTIONS_TABLE}
  WHERE scored_at >= TIMESTAMP '{REPLAY_FROM}'
  GROUP BY ALL
  ORDER BY scored_at
""").collect()
display(spark.createDataFrame(replay_windows))

# 期待値は6つのウィンドウで、隣どうしの間隔がすべてWINDOW_SECONDS
starts = [r["window_start"] for r in replay_windows]
gaps = [(b - a).total_seconds() for a, b in zip(starts, starts[1:])]
print(len(starts), gaps)

# COMMAND ----------

t0 = time.perf_counter()
n_replay = append_new_rows(fe, spark, features, w)
timings["append_replay"] = time.perf_counter() - t0

refreshes["after_replay"] = describe(run_refresh())
refreshes["no_new_data"] = describe(run_refresh())
print(n_replay, timings)
# messageなどがすべてNoneの列があると、spark.createDataFrameは型を推論できずに失敗することがあるので、pandasのDataFrameで表示する
import pandas as pd
display(pd.DataFrame([{"name": k, **v} for k, v in refreshes.items()]))

# COMMAND ----------

display(spark.sql(
    LOG_SUMMARY.format(name="inference_log", table=INFERENCE_LOG)
    + " UNION ALL "
    + LOG_SUMMARY.format(name="baseline", table=BASELINE_TABLE)
))
# 14日目のジョブの行と再生の行を、再生を始めた時刻で分ける
display(spark.sql(f"""
  SELECT request_time >= TIMESTAMP '{REPLAY_FROM}' AS is_replay, model_version,
         count(*) AS n_rows, count(label) AS n_labeled
  FROM {INFERENCE_LOG}
  WHERE source = 'batch'
  GROUP BY ALL
  ORDER BY ALL
"""))

# COMMAND ----------

profile_cols = spark.table(PROFILE_TABLE).columns
# ドキュメントのスキーマの表と例のクエリで書き方が違うので、候補から実際の列名を選ぶ
MODEL_ID_OUT = next(c for c in ["model_id", "model_id_col", "model_version"] if c in profile_cols)
print(MODEL_ID_OUT, profile_cols)

display(spark.sql(f"""
  SELECT log_type, granularity, slice_key, count(*) AS n_rows,
         count(DISTINCT window) AS n_windows, count(DISTINCT column_name) AS n_columns
  FROM {PROFILE_TABLE}
  GROUP BY ALL
  ORDER BY ALL
"""))
display(spark.sql(f"""
  SELECT drift_type, granularity, slice_key, count(*) AS n_rows, count(DISTINCT window) AS n_windows
  FROM {DRIFT_TABLE}
  GROUP BY ALL
  ORDER BY ALL
"""))

# COMMAND ----------

GRAN_5MIN = "5 minutes"  # granularity列の値(検証3の出力)
GRAN_1DAY = "1 day"
CHAMPION = client.get_model_version_by_alias("advent2026.ml.demand_xgb", "champion").version
FEATURE_COLUMNS = "'pickups_1h', 'pickups_avg_24h', 'pickups_avg_168h', 'pickups_same_hour_1w'"

# COMMAND ----------

display(spark.sql(f"""
  SELECT 'profile' AS calc, mean_absolute_error AS mae, root_mean_squared_error AS rmse, wape
  FROM {PROFILE_TABLE}
  WHERE column_name = ':table' AND log_type = 'BASELINE' AND slice_key IS NULL
    AND {MODEL_ID_OUT} = '{CHAMPION}'
  UNION ALL
  SELECT 'own', avg(abs(prediction - label)), sqrt(avg(pow(prediction - label, 2))),
         sum(abs(prediction - label)) / sum(label)
  FROM {BASELINE_TABLE}
  WHERE model_version = '{CHAMPION}'
"""))

# COMMAND ----------

profile_quality = spark.sql(f"""
  SELECT window.start AS window_start, mean_absolute_error, root_mean_squared_error,
         r2_score, mean_absolute_percentage_error, wape AS wape_profile
  FROM {PROFILE_TABLE}
  WHERE column_name = ':table' AND log_type = 'INPUT' AND granularity = '{GRAN_5MIN}'
    AND slice_key IS NULL AND {MODEL_ID_OUT} = '{CHAMPION}'
""")
own_quality = spark.sql(f"""
  SELECT window(request_time, '{WINDOW_DURATION}').start AS window_start,
         count(*) AS n_rows, min(pickup_hour) AS first_hour, max(pickup_hour) AS last_hour,
         avg(abs(prediction - label)) AS mae,
         sqrt(avg(pow(prediction - label, 2))) AS rmse,
         sum(abs(prediction - label)) / sum(label) AS wape
  FROM {INFERENCE_LOG}
  WHERE model_version = '{CHAMPION}' AND request_time >= TIMESTAMP '{REPLAY_FROM}'
  GROUP BY ALL
""")
display(
    own_quality.join(profile_quality, "window_start", "left")
    .withColumn("mae_diff", F.abs(F.col("mae") - F.col("mean_absolute_error")))
    .withColumn("rmse_diff", F.abs(F.col("rmse") - F.col("root_mean_squared_error")))
    .withColumn("wape_diff", F.abs(F.col("wape") - F.col("wape_profile")))
    .orderBy("window_start")
)

# COMMAND ----------

display(spark.sql(f"""
  SELECT window.start AS window_start, slice_value, mean_absolute_error, wape
  FROM {PROFILE_TABLE}
  WHERE column_name = ':table' AND log_type = 'INPUT' AND granularity = '{GRAN_5MIN}'
    AND slice_key = 'zone_id IN (1, 132, 138)' AND {MODEL_ID_OUT} = '{CHAMPION}'
  ORDER BY window_start, slice_value
"""))

# COMMAND ----------

display(spark.sql(f"""
  SELECT window.start AS window_start, column_name,
         population_stability_index AS psi,
         CASE
           WHEN population_stability_index >= 0.2 THEN 'large'
           WHEN population_stability_index >= 0.1 THEN 'moderate'
           ELSE 'small'
         END AS psi_level,
         ks_test.statistic AS ks_statistic, ks_test.pvalue AS ks_pvalue,
         wasserstein_distance, avg_delta
  FROM {DRIFT_TABLE}
  WHERE drift_type = 'BASELINE' AND granularity = '{GRAN_1DAY}' AND slice_key IS NULL
    AND {MODEL_ID_OUT} = '{CHAMPION}'
    AND window.start <= TIMESTAMP '{REPLAY_FROM}' AND TIMESTAMP '{REPLAY_FROM}' < window.end
    AND column_name IN ('zone_id', 'pickup_hour', 'prediction', 'label', {FEATURE_COLUMNS})
  ORDER BY psi DESC
"""))

# COMMAND ----------

display(spark.sql(f"""
  SELECT window.start AS window_start, window_cmp.start AS compared_with, column_name,
         wape_delta, avg_delta, ks_test.statistic AS ks_statistic, population_stability_index AS psi
  FROM {DRIFT_TABLE}
  WHERE drift_type = 'CONSECUTIVE' AND granularity = '{GRAN_5MIN}' AND slice_key IS NULL
    AND {MODEL_ID_OUT} = '{CHAMPION}' AND window.start >= TIMESTAMP '{REPLAY_FROM}'
    AND column_name IN (':table', 'prediction', 'label', 'pickups_avg_168h')
  ORDER BY window_start, column_name
"""))

# COMMAND ----------

# 連載を終えて消すときだけ実行する
monitor = w.data_quality.get_monitor(object_type=OBJECT_TYPE, object_id=table_id)
dashboard_id = monitor.data_profiling_config.dashboard_id
w.data_quality.delete_monitor(object_type=OBJECT_TYPE, object_id=table_id)
if dashboard_id:
    w.lakeview.trash(dashboard_id=dashboard_id)
for table in [PROFILE_TABLE, DRIFT_TABLE, BASELINE_TABLE, INFERENCE_LOG]:
    spark.sql(f"DROP TABLE IF EXISTS {table}")
