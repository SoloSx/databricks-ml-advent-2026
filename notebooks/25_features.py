# Databricks notebook source
import json
from datetime import timedelta, timezone

spark.conf.set("spark.sql.session.timeZone", "UTC")
dbutils.widgets.text("job_run_id", "manual")
dbutils.widgets.text("replay_month", "2025-06")
RUN_ID = dbutils.widgets.get("job_run_id")
REPLAY_MONTH = dbutils.widgets.get("replay_month")
LANDING_TABLE = "advent2026.raw.trips_landing"
DEMAND_TABLE = "advent2026.features.zone_hourly_demand"
ZONE_MIN, ZONE_MAX = 1, 263

# COMMAND ----------

new = spark.sql(f"""
  SELECT source_file, source_hour, count(*) AS n_rows
  FROM {LANDING_TABLE}
  WHERE job_run_id = '{RUN_ID}'
  GROUP BY ALL
  ORDER BY source_hour
""").collect()
if any(r.source_hour is None for r in new):
    raise ValueError(f"ファイル名から時刻を読めないファイルがある: {[r.source_file for r in new if r.source_hour is None]}")

values = {
    "new_files": [r.source_file for r in new],
    "hours": [r.source_hour.strftime("%Y-%m-%dT%H:%M:%S") for r in new],
    "source_commit_ts": "",
    "rows_changed": 0,
}

# COMMAND ----------

if new:
    version_before = spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 1").first().version
    # TLCの時刻がTIMESTAMP_NTZとして読まれても比べられるよう、TIMESTAMPにそろえる
    # TODO(確認): Auto LoaderがTLCのParquetの時刻をどの型で推論するか
    spark.sql(f"""
      MERGE INTO {DEMAND_TABLE} AS t
      USING (
        WITH zones AS (SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id),
        hours AS (
          SELECT DISTINCT source_hour AS pickup_hour FROM {LANDING_TABLE} WHERE job_run_id = '{RUN_ID}'
        ),
        trips AS (
          SELECT CAST(PULocationID AS INT) AS zone_id, source_hour AS pickup_hour, COUNT(*) AS pickup_count
          FROM {LANDING_TABLE}
          WHERE source_hour IN (SELECT pickup_hour FROM hours)
            AND date_trunc('HOUR', CAST(tpep_pickup_datetime AS TIMESTAMP)) = source_hour
            AND date_format(CAST(tpep_pickup_datetime AS TIMESTAMP), 'yyyy-MM') = '{REPLAY_MONTH}'
            AND trip_distance >= 0
            AND CAST(tpep_pickup_datetime AS TIMESTAMP) <= CAST(tpep_dropoff_datetime AS TIMESTAMP)
            AND PULocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}
          GROUP BY ALL
        )
        SELECT z.zone_id, h.pickup_hour, CAST(coalesce(t.pickup_count, 0) AS INT) AS pickup_count
        FROM zones AS z
        CROSS JOIN hours AS h
        LEFT JOIN trips AS t ON t.zone_id = z.zone_id AND t.pickup_hour = h.pickup_hour
      ) AS s
      ON t.zone_id = s.zone_id AND t.pickup_hour = s.pickup_hour
      WHEN MATCHED AND t.pickup_count <> s.pickup_count THEN UPDATE SET pickup_count = s.pickup_count
      WHEN NOT MATCHED THEN
        INSERT (zone_id, pickup_hour, pickup_count) VALUES (s.zone_id, s.pickup_hour, s.pickup_count)
    """)
    commit = (
        spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 10")
        .where(f"version > {version_before} AND operation = 'MERGE'")
        .orderBy("version")
        .first()
    )
    if commit is not None:
        m = commit.operationMetrics or {}  # TODO(確認): MERGEのoperationMetricsのキー名(14日目と同じ)
        values["source_commit_ts"] = commit.timestamp.replace(tzinfo=timezone.utc).isoformat()
        values["rows_changed"] = int(m.get("numTargetRowsInserted", "0")) + int(m.get("numTargetRowsUpdated", "0"))

latest = spark.sql(f"SELECT max(pickup_hour) AS h FROM {DEMAND_TABLE}").first().h
values["as_of"] = (latest + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")  # 次に予測する1時間

# COMMAND ----------

for key in ("as_of", "source_commit_ts", "rows_changed"):
    dbutils.jobs.taskValues.set(key=key, value=values[key])
print(values)
dbutils.notebook.exit(json.dumps(values))
