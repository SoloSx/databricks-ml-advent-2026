# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
import time

# リポジトリを置いたワークスペースのパス。21日目でGit Foldersに移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

# 既定もEtc/UTC。TLCの現地時刻をそのまま扱うため明示する
spark.conf.set("spark.sql.session.timeZone", "UTC")
timings = {}

# COMMAND ----------

# メタストアに管理ストレージがない場合は、カタログ名のあとにMANAGED LOCATION '<s3-path>'を付ける
spark.sql("CREATE CATALOG IF NOT EXISTS advent2026 COMMENT '需要予測の連載のデータとモデル'")
for schema in ["raw", "features", "ml"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS advent2026.{schema}")

# COMMAND ----------

from taxi_demand.data import load_taxi_zones, load_yellow_trips

t0 = time.perf_counter()
load_yellow_trips(spark, [f"2025-{m:02d}" for m in range(1, 7)])
load_taxi_zones(spark)
timings["ingest"] = time.perf_counter() - t0

display(spark.sql("""
  SELECT source_month, COUNT(*) AS n_trips
  FROM advent2026.raw.yellow_trips
  GROUP BY ALL
  ORDER BY source_month
"""))

# COMMAND ----------

from taxi_demand.data import build_zone_hourly_demand

t0 = time.perf_counter()
build_zone_hourly_demand(spark, "2025-01-01 00:00:00", "2025-06-01 00:00:00")
timings["demand"] = time.perf_counter() - t0

display(spark.sql("""
  SELECT
    COUNT(*) AS n_rows,
    COUNT(DISTINCT zone_id) AS n_zones,
    COUNT(DISTINCT pickup_hour) AS n_hours,
    COUNT(*) - COUNT(DISTINCT zone_id, pickup_hour) AS n_duplicate_keys,
    SUM(pickup_count) AS total_pickups
  FROM advent2026.features.zone_hourly_demand
"""))

TAGS = "('project' = 'advent2026', 'day' = '01')"
spark.sql(f"ALTER CATALOG advent2026 SET TAGS {TAGS}")
for schema in ["raw", "features", "ml"]:
    spark.sql(f"ALTER SCHEMA advent2026.{schema} SET TAGS {TAGS}")
for table in ["raw.yellow_trips", "raw.taxi_zones", "features.zone_hourly_demand"]:
    spark.sql(f"ALTER TABLE advent2026.{table} SET TAGS {TAGS}")

# COMMAND ----------

from datetime import datetime

from databricks.feature_engineering import FeatureEngineeringClient
from taxi_demand.data import LABEL_COL
from taxi_demand.features import build_features

fe = FeatureEngineeringClient()
local_features = build_features()

probe = spark.createDataFrame(
    [(161, datetime(2025, 3, 3, h), 0) for h in (7, 8, 9)],
    f"zone_id INT, pickup_hour TIMESTAMP, {LABEL_COL} INT",
)
display(fe.create_training_set(df=probe, features=local_features, label=LABEL_COL).load_df())

# COMMAND ----------

from taxi_demand.features import register_features

features = register_features(fe, local_features)
print([f.full_name for f in features])

# COMMAND ----------

from taxi_demand.features import FEATURE_NAMES
from taxi_demand.train import make_training_set

training_sets, frames = {}, {}
for period in ["train", "valid"]:
    t0 = time.perf_counter()
    training_sets[period] = make_training_set(fe, spark, features, period)
    frames[period] = training_sets[period].load_df().toPandas()
    timings[f"training_set_{period}"] = time.perf_counter() - t0

train_pdf, valid_pdf = frames["train"], frames["valid"]
print({period: len(pdf) for period, pdf in frames.items()})
print(train_pdf.dtypes)
print(train_pdf[FEATURE_NAMES].isna().sum(), valid_pdf[FEATURE_NAMES].isna().sum())

# COMMAND ----------

import pandas as pd

from taxi_demand.evaluate import evaluate
from taxi_demand.model import DemandModel

t0 = time.perf_counter()
model = DemandModel().fit(train_pdf, label_col=LABEL_COL)
timings["fit"] = time.perf_counter() - t0

results = pd.DataFrame([
    {"model": "baseline", **evaluate(valid_pdf[LABEL_COL], valid_pdf["pickups_same_hour_1w"])},
    {"model": "DemandModel", **evaluate(valid_pdf[LABEL_COL], model.predict(None, valid_pdf))},
])
display(results)
print(timings)

# COMMAND ----------

from pyspark.sql import functions as F

from taxi_demand.features import build_reference_features

ref = build_reference_features(spark)
fv = training_sets["train"].load_df().unionByName(training_sets["valid"].load_df())
cmp = fv.join(ref, ["zone_id", "pickup_hour"], "left")


def n_mismatch(name: str):
    a, b = F.col(name), F.col(f"ref_{name}")
    same = (a.isNull() & b.isNull()) | (F.abs(a - b) <= 1e-9)
    return F.sum(F.when(F.coalesce(same, F.lit(False)), 0).otherwise(1)).alias(f"{name}_mismatch")


t0 = time.perf_counter()
display(cmp.agg(
    F.count("*").alias("n_rows"),
    *[n_mismatch(n) for n in FEATURE_NAMES],
    *[F.sum(F.col(n).isNull().cast("int")).alias(f"{n}_null") for n in FEATURE_NAMES],
))
timings["compare"] = time.perf_counter() - t0

# 乗車数の多い3ゾーンについて、平日の朝、土曜の夜、検証期間の夕方の値を並べる
top_zones = [
    r.zone_id
    for r in spark.table("advent2026.features.zone_hourly_demand")
    .groupBy("zone_id").agg(F.sum("pickup_count").alias("n"))
    .orderBy(F.desc("n")).limit(3).collect()
]
spot_hours = [datetime(2025, 3, 3, 8), datetime(2025, 3, 8, 23), datetime(2025, 4, 15, 17)]
display(
    cmp.where(F.col("zone_id").isin(top_zones) & F.col("pickup_hour").isin(spot_hours))
    .select("zone_id", "pickup_hour", *[c for n in FEATURE_NAMES for c in (n, f"ref_{n}")])
    .orderBy("zone_id", "pickup_hour")
)

# COMMAND ----------

from datetime import timedelta

zone, t = top_zones[0], datetime(2025, 3, 3, 8)
rows = (
    spark.table("advent2026.features.zone_hourly_demand")
    .where(
        (F.col("zone_id") == zone)
        & (F.col("pickup_hour") >= F.lit(t - timedelta(hours=168)))
        & (F.col("pickup_hour") < F.lit(t))
    )
    .orderBy("pickup_hour")
    .toPandas()
)
manual = {
    "n_rows": len(rows),
    "pickups_1h": rows.loc[rows.pickup_hour == t - timedelta(hours=1), "pickup_count"].sum(),
    "pickups_avg_24h": rows.loc[rows.pickup_hour >= t - timedelta(hours=24), "pickup_count"].mean(),
    "pickups_avg_168h": rows["pickup_count"].mean(),
    "pickups_same_hour_1w": rows.loc[rows.pickup_hour == t - timedelta(hours=168), "pickup_count"].sum(),
}
print(manual)
display(cmp.where((F.col("zone_id") == zone) & (F.col("pickup_hour") == t)).select(*FEATURE_NAMES))
