# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from pyspark.sql import functions as F

SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
SNAPSHOT_TABLE = "advent2026.features.training_set_snapshot"
FEATURE_NAMES = ["pickups_1h", "pickups_avg_24h", "pickups_avg_168h", "pickups_same_hour_1w"]

fe = FeatureEngineeringClient()
features = [fe.get_feature(full_name=f"advent2026.features.{name}") for name in FEATURE_NAMES]

source_version = spark.sql(f"DESCRIBE HISTORY {SOURCE_TABLE} LIMIT 1").first()["version"]

# 学習(2025-01〜03)、検証(04)、テスト(05)の期間をまとめてラベルにする
label_df = (
    spark.table(SOURCE_TABLE)
    .where((F.col("pickup_hour") >= "2025-01-01") & (F.col("pickup_hour") < "2025-06-01"))
    .select("zone_id", "pickup_hour", F.col("pickup_count").alias("label"))
)

training_set = fe.create_training_set(df=label_df, features=features, label="label")
snapshot = (
    training_set.load_df()
    .withColumn("source_version", F.lit(source_version))
    .withColumn("snapshot_at", F.current_timestamp())
)
snapshot.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SNAPSHOT_TABLE)

display(spark.table(SNAPSHOT_TABLE).groupBy("source_version").count())
