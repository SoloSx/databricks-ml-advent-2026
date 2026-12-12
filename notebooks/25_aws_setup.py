# Databricks notebook source
dbutils.widgets.text("bucket", "<prefix>-advent2026-landing")
BUCKET = dbutils.widgets.get("bucket")
LOCATION = "advent2026_landing"
CREDENTIAL = "advent2026_landing_cred"

spark.sql(f"""
  CREATE EXTERNAL LOCATION IF NOT EXISTS `{LOCATION}`
  URL 's3://{BUCKET}/'
  WITH (STORAGE CREDENTIAL `{CREDENTIAL}`)
  COMMENT 'advent2026 25日目: landing bucket'
""")
display(spark.sql(f"DESCRIBE EXTERNAL LOCATION `{LOCATION}`"))

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
loc = w.external_locations.get(LOCATION)
# SQLではファイルイベントを指定していない。既定で有効になったかはeffective_enable_file_eventsで見る
print("enable_file_events:", loc.enable_file_events)
print("effective_enable_file_events:", loc.effective_enable_file_events)
print("effective_file_event_queue:", loc.effective_file_event_queue)

# COMMAND ----------

# 外部ロケーションを通して読めるか(空のバケットなら空の一覧)
display(dbutils.fs.ls(f"s3://{BUCKET}/"))

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "UTC")
display(spark.sql("""
  SELECT max(pickup_hour) AS latest_hour,
         max(pickup_hour) + INTERVAL 1 HOUR AS replay_start
  FROM advent2026.features.zone_hourly_demand
"""))
