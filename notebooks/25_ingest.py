# Databricks notebook source
import json

from pyspark.sql import functions as F

spark.conf.set("spark.sql.session.timeZone", "UTC")
dbutils.widgets.text("landing_url", "s3://<prefix>-advent2026-landing/trips/")
dbutils.widgets.text("job_run_id", "manual")
# ジョブからは{{job.trigger.file_arrival.location}}が渡る。検証ではトリガーのURLと同じ形(s3://で始まり、末尾が/)だった
LANDING_URL = dbutils.widgets.get("landing_url")
RUN_ID = dbutils.widgets.get("job_run_id")
CHECKPOINT = "/Volumes/advent2026/raw/landing/_checkpoints/trips_landing"  # 見張る場所の外に置く
TARGET = "advent2026.raw.trips_landing"
FILE_HOUR_RE = r"yellow_tripdata_(\d{4}-\d{2}-\d{2}T\d{2})\.parquet$"

# COMMAND ----------

stream = (
    spark.readStream.format("cloudFiles")
    .option("cloudFiles.format", "parquet")
    .option("cloudFiles.schemaLocation", CHECKPOINT)
    .option("cloudFiles.useManagedFileEvents", "true")
    .load(LANDING_URL)
    .select(
        "*",
        F.col("_metadata.file_path").alias("source_file"),
        F.col("_metadata.file_modification_time").alias("source_modified_at"),
        F.to_timestamp(F.regexp_extract(F.col("_metadata.file_name"), FILE_HOUR_RE, 1), "yyyy-MM-dd'T'HH")
        .alias("source_hour"),
        F.lit(RUN_ID).alias("job_run_id"),
        F.current_timestamp().alias("ingested_at"),
    )
)
query = (
    stream.writeStream.option("checkpointLocation", CHECKPOINT)
    .trigger(availableNow=True)
    .toTable(TARGET)
)
query.awaitTermination()

# COMMAND ----------

files = (
    spark.table(TARGET).where(F.col("job_run_id") == RUN_ID)
    .groupBy("source_file", "source_hour", "source_modified_at").count()
    .orderBy("source_hour").collect()
)
result = {"files": len(files), "rows": sum(r["count"] for r in files)}
print(result)
for r in files:
    print(r.source_hour, r["count"], r.source_file)
dbutils.notebook.exit(json.dumps(result))
