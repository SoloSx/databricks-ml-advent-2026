# Databricks notebook source
# MAGIC %md
# MAGIC ゾーン別の需要の先頭の行(ノートブックの形式の比較用)

# COMMAND ----------

display(spark.table("advent2026.features.zone_hourly_demand").limit(5))
