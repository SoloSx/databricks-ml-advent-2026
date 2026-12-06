# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.3" databricks-sdk==0.171.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import pipelines as p
from pyspark.sql import functions as F

# リポジトリを置いたワークスペースのパス(1日目と同じ)
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

# TLCの現地時刻をそのまま扱うため、1日目と同じくUTCにする
spark.conf.set("spark.sql.session.timeZone", "UTC")

w = WorkspaceClient()
PIPELINE_NAME = "advent2026-demand-sdp"
INGEST_PIPELINE_NAME = "advent2026-ops-ingest"
USAGE_POLICY_ID = "<usage-policy-id>"  # advent2026-day09のID
TAGS = {"project": "advent2026", "day": "09"}

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS advent2026.sdp COMMENT 'Lakeflow pipelinesの出力'")
spark.sql("ALTER SCHEMA advent2026.sdp SET TAGS ('project' = 'advent2026', 'day' = '09')")

for table in ["advent2026.raw.yellow_trips", "advent2026.raw.taxi_zones"]:
    spark.sql(f"""
        ALTER TABLE {table} SET TBLPROPERTIES (
          'delta.enableRowTracking' = 'true',
          'delta.enableDeletionVectors' = 'true'
        )
    """)

# COMMAND ----------

KEYS = ["delta.enableRowTracking", "delta.enableDeletionVectors"]
for table in ["advent2026.raw.yellow_trips", "advent2026.raw.taxi_zones", "advent2026.raw.trips_live"]:
    props = {r.key: r.value for r in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
    print(table, {k: props.get(k) for k in KEYS})

display(spark.sql("DESCRIBE TABLE advent2026.raw.trips_live"))

# COMMAND ----------

# サーバーレスのノートブックでも、EXPLAIN CREATE MATERIALIZED VIEWを実行できる
display(spark.sql("""
EXPLAIN CREATE MATERIALIZED VIEW advent2026.sdp.trips_silver_explain AS
SELECT 'tlc_history' AS source, CAST(NULL AS BIGINT) AS trip_id, source_month,
       tpep_pickup_datetime AS pickup_datetime, tpep_dropoff_datetime AS dropoff_datetime,
       CAST(PULocationID AS INT) AS pu_location_id, CAST(DOLocationID AS INT) AS do_location_id,
       CAST(passenger_count AS DOUBLE) AS passenger_count, CAST(trip_distance AS DOUBLE) AS trip_distance,
       CAST(fare_amount AS DOUBLE) AS fare_amount, CAST(total_amount AS DOUBLE) AS total_amount,
       date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour
FROM advent2026.raw.yellow_trips
WHERE source_month < '2025-06'
UNION ALL
SELECT 'ops_live', CAST(trip_id AS BIGINT), date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM'),
       CAST(pickup_datetime AS TIMESTAMP), CAST(dropoff_datetime AS TIMESTAMP),
       CAST(pu_location_id AS INT), CAST(do_location_id AS INT),
       CAST(passenger_count AS DOUBLE), CAST(trip_distance AS DOUBLE),
       CAST(fare_amount AS DOUBLE), CAST(total_amount AS DOUBLE),
       date_trunc('HOUR', CAST(pickup_datetime AS TIMESTAMP))
FROM advent2026.raw.trips_live
WHERE date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM') IS NULL
   OR date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM') >= '2025-06'
"""))

# COMMAND ----------

PIPELINE_SETTINGS = {
    "name": PIPELINE_NAME,
    "catalog": "advent2026",
    "schema": "sdp",
    "serverless": True,
    "edition": "ADVANCED",
    "channel": "CURRENT",
    "libraries": [p.PipelineLibrary(glob=p.PathPattern(include=f"{REPO_ROOT}/pipelines/demand_sdp.py"))],
    "root_path": f"{REPO_ROOT}/pipelines",
    "configuration": {
        # サーバーレスのパイプラインでも設定できた
        "spark.sql.session.timeZone": "UTC",
        "advent2026.repo_root": REPO_ROOT,
        "advent2026.history_table": "advent2026.raw.yellow_trips",
        "advent2026.live_table": "advent2026.raw.trips_live",
        "advent2026.zones_table": "advent2026.raw.taxi_zones",
        "advent2026.live_start_month": "2025-06",
    },
    "budget_policy_id": USAGE_POLICY_ID,  # effective_budget_policy_idにも反映された
    "tags": TAGS,
}


def find_pipeline_id(name: str) -> str | None:
    for info in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
        if info.name == name:
            return info.pipeline_id
    return None


def upsert_pipeline() -> str:
    """同じ名前のパイプラインがなければ作り、あれば設定を置き換える。"""
    pipeline_id = find_pipeline_id(PIPELINE_NAME)
    if pipeline_id is None:
        return w.pipelines.create(**PIPELINE_SETTINGS).pipeline_id
    w.pipelines.update(pipeline_id=pipeline_id, **PIPELINE_SETTINGS)
    return pipeline_id


pipeline_id = upsert_pipeline()
print(pipeline_id)

# COMMAND ----------

TERMINAL_STATES = {p.UpdateInfoState.COMPLETED, p.UpdateInfoState.FAILED, p.UpdateInfoState.CANCELED}
runs = []  # (回, 内容, run_updateの戻り値)


def run_update(pipeline_id: str, *, full_refresh: bool = False, validate_only: bool = False) -> dict:
    """更新を1回実行し、終わるまで10秒ごとに状態を確かめる。"""
    started = time.monotonic()
    update_id = w.pipelines.start_update(
        pipeline_id=pipeline_id, full_refresh=full_refresh, validate_only=validate_only
    ).update_id
    while True:
        update = w.pipelines.get_update(pipeline_id=pipeline_id, update_id=update_id).update
        if update.state in TERMINAL_STATES:
            break
        time.sleep(10)
    return {
        "update_id": update_id,
        "state": update.state.value,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }


print("validate_only", run_update(pipeline_id, validate_only=True))

# COMMAND ----------

runs.append(("1回目", "作成", run_update(pipeline_id)))
print(runs[-1])

# COMMAND ----------


def update_durations(pipeline_id: str):
    return spark.sql(f"""
        WITH ev AS (SELECT * FROM event_log('{pipeline_id}'))
        SELECT update_id, created_at, finished_at, final_state,
               timestampdiff(SECOND, created_at, finished_at) AS seconds
        FROM (
          SELECT origin.update_id AS update_id,
                 min(timestamp) FILTER (WHERE event_type = 'create_update') AS created_at,
                 max(timestamp) FILTER (
                   WHERE event_type = 'update_progress'
                     AND details:update_progress.state IN ('COMPLETED', 'FAILED', 'CANCELED')
                 ) AS finished_at,
                 max_by(details:update_progress.state, timestamp)
                   FILTER (WHERE event_type = 'update_progress') AS final_state
          FROM ev
          WHERE origin.update_id IS NOT NULL
          GROUP BY origin.update_id
        )
        ORDER BY created_at
    """)


def flow_metrics(pipeline_id: str):
    return spark.sql(f"""
        SELECT origin.update_id AS update_id, origin.flow_name AS flow_name,
               min(timestamp) AS first_event, max(timestamp) AS last_event,
               timestampdiff(SECOND, min(timestamp), max(timestamp)) AS seconds,
               max_by(details:flow_progress.status, timestamp) AS final_status,
               sum(coalesce(try_cast(details:flow_progress.metrics.num_output_rows AS BIGINT), 0)) AS num_output_rows,
               max(try_cast(details:flow_progress.data_quality.dropped_records AS BIGINT)) AS dropped_records
        FROM event_log('{pipeline_id}')
        WHERE event_type = 'flow_progress' AND origin.flow_name IS NOT NULL
        GROUP BY ALL
        ORDER BY first_event
    """)


def expectation_metrics(pipeline_id: str):
    return spark.sql(f"""
        SELECT update_id, e.dataset AS dataset, e.name AS expectation,
               sum(e.passed_records) AS passed_records, sum(e.failed_records) AS failed_records
        FROM (
          SELECT origin.update_id AS update_id,
                 explode(from_json(
                   details:flow_progress.data_quality.expectations,
                   'array<struct<name: string, dataset: string, passed_records: bigint, failed_records: bigint>>'
                 )) AS e
          FROM event_log('{pipeline_id}')
          WHERE event_type = 'flow_progress'
        )
        GROUP BY ALL
        ORDER BY update_id, expectation
    """)


def planning(pipeline_id: str):
    return spark.sql(f"""
        WITH parsed AS (
          SELECT origin.update_id AS update_id, origin.flow_name AS flow_name, timestamp, message,
                 from_json(details:planning_information, 'struct<technique_information: array<struct<
                   maintenance_type: string, is_chosen: boolean, is_applicable: boolean, cost: double,
                   incrementalization_issues: array<struct<
                     issue_type: string, cost_model_rejection_subtype: string,
                     prevent_incrementalization: boolean, operator_name: string>>>>>') AS info
          FROM event_log('{pipeline_id}')
          WHERE event_type = 'planning_information'
        )
        SELECT update_id, flow_name, timestamp, message,
               try_element_at(filter(info.technique_information, t -> t.is_chosen), 1).maintenance_type AS chosen,
               filter(info.technique_information, t -> NOT t.is_chosen) AS not_chosen
        FROM parsed
        ORDER BY timestamp
    """)

# COMMAND ----------

from taxi_demand.quality import DROP_RULES, WARN_RULES

SOURCES_SQL = """
  SELECT 'tlc_history' AS source, source_month,
         tpep_pickup_datetime AS pickup_datetime, tpep_dropoff_datetime AS dropoff_datetime,
         CAST(PULocationID AS INT) AS pu_location_id, CAST(trip_distance AS DOUBLE) AS trip_distance
  FROM advent2026.raw.yellow_trips
  WHERE source_month < '2025-06'
  UNION ALL
  SELECT 'ops_live', date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM'),
         CAST(pickup_datetime AS TIMESTAMP), CAST(dropoff_datetime AS TIMESTAMP),
         CAST(pu_location_id AS INT), CAST(trip_distance AS DOUBLE)
  FROM advent2026.raw.trips_live
  WHERE date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM') IS NULL
     OR date_format(CAST(pickup_datetime AS TIMESTAMP), 'yyyy-MM') >= '2025-06'
"""
fail_columns = ",\n".join(
    f"count_if(NOT ({rule})) AS fail_{name}" for name, rule in {**DROP_RULES, **WARN_RULES}.items()
)
keep_condition = " AND ".join(f"({rule})" for rule in DROP_RULES.values())

expected_quality = spark.sql(f"""
    SELECT source, count(*) AS n_input,
           {fail_columns},
           count_if(NOT ({keep_condition})) AS dropped,
           count_if({keep_condition}) AS kept
    FROM ({SOURCES_SQL})
    GROUP BY source
    ORDER BY source
""")
display(expected_quality)
display(expectation_metrics(pipeline_id))
display(flow_metrics(pipeline_id))
display(spark.sql("SELECT source, count(*) AS n_rows FROM advent2026.sdp.trips_silver GROUP BY source"))

# COMMAND ----------

display(spark.sql("""
    WITH old AS (
      SELECT zone_id, pickup_hour, pickup_count FROM advent2026.features.zone_hourly_demand
    ),
    new AS (
      SELECT zone_id, pickup_hour, pickup_count FROM advent2026.sdp.zone_hourly_demand
      WHERE pickup_hour < TIMESTAMP '2025-06-01 00:00:00'
    )
    SELECT
      count(o.zone_id) AS rows_1201,
      count(n.zone_id) AS rows_sdp,
      count(DISTINCT o.zone_id) AS zones_1201,
      count(DISTINCT n.zone_id) AS zones_sdp,
      count(DISTINCT o.pickup_hour) AS hours_1201,
      count(DISTINCT n.pickup_hour) AS hours_sdp,
      sum(o.pickup_count) AS pickups_1201,
      sum(n.pickup_count) AS pickups_sdp,
      count_if(n.zone_id IS NULL) AS only_in_1201,
      count_if(o.zone_id IS NULL) AS only_in_sdp,
      count_if(o.pickup_count <> n.pickup_count) AS count_mismatch
    FROM old o FULL OUTER JOIN new n
      ON o.zone_id = n.zone_id AND o.pickup_hour = n.pickup_hour
"""))

# COMMAND ----------

display(spark.sql(f"""
    SELECT
      (SELECT count_if({keep_condition} AND pu_location_id BETWEEN 1 AND 263)
         FROM ({SOURCES_SQL}) WHERE source = 'ops_live') AS expected_june_pickups,
      (SELECT sum(pickup_count) FROM advent2026.sdp.zone_hourly_demand
         WHERE pickup_hour >= TIMESTAMP '2025-06-01 00:00:00') AS sdp_june_pickups,
      (SELECT count(DISTINCT pickup_hour) FROM advent2026.sdp.zone_hourly_demand
         WHERE pickup_hour >= TIMESTAMP '2025-06-01 00:00:00') AS sdp_june_hours
"""))

# COMMAND ----------

display(spark.sql("""
    SELECT max(CAST(pickup_datetime AS TIMESTAMP)) AS max_pickup,
           date_trunc('HOUR', max(CAST(pickup_datetime AS TIMESTAMP))) + INTERVAL 1 HOUR AS next_start
    FROM advent2026.raw.trips_live
"""))

# COMMAND ----------

ingest_id = find_pipeline_id(INGEST_PIPELINE_NAME)
print("ingest", run_update(ingest_id))

runs.append(("2回目", "1時間分を追加", run_update(pipeline_id)))
print(runs[-1])

# COMMAND ----------

runs.append(("3回目", "変更なし", run_update(pipeline_id)))
print(runs[-1])

# COMMAND ----------

runs.append(("4回目", "完全更新", run_update(pipeline_id, full_refresh=True)))
print(runs[-1])

# COMMAND ----------

for run in runs:
    print(run)
display(planning(pipeline_id))
display(update_durations(pipeline_id))
display(flow_metrics(pipeline_id))

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from taxi_demand.data import LABEL_COL, build_labeled_df
from taxi_demand.features import FEATURE_NAMES, build_features_on, build_sdp_source, get_registered_features

fe = FeatureEngineeringClient()
sdp_features = build_features_on(build_sdp_source(pipeline_id))

# Unity Catalogに登録していないSdpSourceの特徴量も、refresh_sdp_sourceとcreate_training_setに渡せる
sdp_updates = fe.refresh_sdp_source(features=sdp_features, wait=True)  # パイプラインのID → 更新のID
runs.append(("5回目", "refresh_sdp_source", {"update_id": sdp_updates.get(pipeline_id)}))
print(runs[-1])

# COMMAND ----------

labeled = build_labeled_df(spark, "2025-04-01 00:00:00", "2025-05-01 00:00:00")


def feature_values(features, suffix: str):
    df = fe.create_training_set(df=labeled, features=features, label=LABEL_COL).load_df()
    return df.select("zone_id", "pickup_hour", *[F.col(n).alias(f"{n}__{suffix}") for n in FEATURE_NAMES])


def mismatch(name: str):
    a, b = F.col(f"{name}__uc"), F.col(f"{name}__sdp")
    same = F.coalesce((a.isNull() & b.isNull()) | (F.abs(a - b) <= 1e-9), F.lit(False))
    return F.sum((~same).cast("int")).alias(f"diff_{name}")


joined = feature_values(get_registered_features(fe), "uc").join(
    feature_values(sdp_features, "sdp"), ["zone_id", "pickup_hour"], "full"
)
display(joined.agg(F.count(F.lit(1)).alias("n_rows"), *[mismatch(n) for n in FEATURE_NAMES]))
display(planning(pipeline_id))
