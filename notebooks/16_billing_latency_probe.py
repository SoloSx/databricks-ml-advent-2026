# Databricks notebook source
# MAGIC %md
# MAGIC # system.billing.usageへの反映の遅れを測る
# MAGIC 16_system_tables_cost.pyの接続を切った時刻(marker_end)の1、3、6、12、24時間後に実行する

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from databricks.sdk import WorkspaceClient

dbutils.widgets.text("marker_end", "", "接続を切った時刻(例: 2026-12-16T15:00:00+09:00)")
MARKER_END = dbutils.widgets.get("marker_end")
assert MARKER_END, "marker_endを入れてください"
WORKSPACE_ID = str(WorkspaceClient().get_workspace_id())

# COMMAND ----------

display(spark.sql("""
SELECT
  current_timestamp() AS checked_at,
  COUNT(*) AS records,
  SUM(usage_quantity) FILTER (WHERE usage_unit = 'DBU') AS dbu,
  MIN(usage_start_time) AS first_usage_start,
  MAX(usage_end_time) AS last_usage_end,
  MAX(ingestion_date) AS last_ingestion_date
FROM system.billing.usage
WHERE workspace_id = :workspace_id
  AND usage_date >= date_sub(CAST(CAST(:marker_end AS TIMESTAMP) AS DATE), 1)
  AND usage_metadata.notebook_path LIKE '%/notebooks/16_system_tables_cost%'
  AND usage_start_time < CAST(:marker_end AS TIMESTAMP)
""", args={"workspace_id": WORKSPACE_ID, "marker_end": MARKER_END}))

# COMMAND ----------

display(spark.sql("""
SELECT
  source, item, latest_time,
  current_timestamp() AS checked_at,
  timestampdiff(MINUTE, latest_time, current_timestamp()) AS lag_minutes
FROM (
  SELECT 'system.billing.usage' AS source, billing_origin_product AS item,
         MAX(usage_end_time) AS latest_time
  FROM system.billing.usage
  WHERE workspace_id = :workspace_id
    AND usage_date >= date_sub(current_date(), 3)
  GROUP BY billing_origin_product
  UNION ALL
  SELECT 'system.lakeflow.job_run_timeline', CAST(job_id AS STRING), MAX(period_end_time)
  FROM system.lakeflow.job_run_timeline
  WHERE workspace_id = :workspace_id
    AND period_end_time >= date_sub(current_date(), 3)
  GROUP BY job_id
)
ORDER BY source, item
""", args={"workspace_id": WORKSPACE_ID}))
