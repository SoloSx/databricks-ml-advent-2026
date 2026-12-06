"""乗車記録の検査からゾーン別の時間集計までのパイプライン(advent2026-demand-sdp)。

既定のカタログとスキーマはadvent2026.sdp。設定値はパイプラインのconfigurationから読む。
"""

import sys

from pyspark import pipelines as dp
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# 検査のルールをsrc/taxi_demand/quality.pyから読む
sys.path.append(f"{spark.conf.get('advent2026.repo_root')}/src")
from taxi_demand.quality import DROP_RULES, WARN_RULES, ZONE_MAX, ZONE_MIN  # noqa: E402

HISTORY_TABLE = spark.conf.get("advent2026.history_table")  # advent2026.raw.yellow_trips
LIVE_TABLE = spark.conf.get("advent2026.live_table")  # advent2026.raw.trips_live
ZONES_TABLE = spark.conf.get("advent2026.zones_table")  # advent2026.raw.taxi_zones
LIVE_START_MONTH = spark.conf.get("advent2026.live_start_month")  # 2025-06


def _history() -> DataFrame:
    """1日目で取り込んだTLCの乗車記録のうち、運用DBから取り込む月より前の分。"""
    return (
        spark.read.table(HISTORY_TABLE)
        .where(F.col("source_month") < LIVE_START_MONTH)
        .select(
            F.lit("tlc_history").alias("source"),
            F.lit(None).cast("bigint").alias("trip_id"),
            F.col("source_month"),
            F.col("tpep_pickup_datetime").alias("pickup_datetime"),
            F.col("tpep_dropoff_datetime").alias("dropoff_datetime"),
            F.col("PULocationID").cast("int").alias("pu_location_id"),
            F.col("DOLocationID").cast("int").alias("do_location_id"),
            F.col("passenger_count").cast("double").alias("passenger_count"),
            F.col("trip_distance").cast("double").alias("trip_distance"),
            F.col("fare_amount").cast("double").alias("fare_amount"),
            F.col("total_amount").cast("double").alias("total_amount"),
        )
    )


def _live() -> DataFrame:
    """8日目で運用DBから取り込んだ乗車記録のうち、境目の月以降の分。乗車時刻がNULLの行は検査に回す。"""
    # 8日目のDESCRIBE TABLEでは、pickup_datetimeとdropoff_datetimeはtimestamp。念のためCASTしておく
    pickup = F.col("pickup_datetime").cast("timestamp")
    month = F.date_format(pickup, "yyyy-MM")
    return (
        spark.read.table(LIVE_TABLE)
        .where(month.isNull() | (month >= LIVE_START_MONTH))
        .select(
            F.lit("ops_live").alias("source"),
            F.col("trip_id").cast("bigint").alias("trip_id"),
            month.alias("source_month"),
            pickup.alias("pickup_datetime"),
            F.col("dropoff_datetime").cast("timestamp").alias("dropoff_datetime"),
            F.col("pu_location_id").cast("int").alias("pu_location_id"),
            F.col("do_location_id").cast("int").alias("do_location_id"),
            F.col("passenger_count").cast("double").alias("passenger_count"),
            F.col("trip_distance").cast("double").alias("trip_distance"),
            F.col("fare_amount").cast("double").alias("fare_amount"),
            F.col("total_amount").cast("double").alias("total_amount"),
        )
    )


@dp.materialized_view(
    name="trips_silver",
    comment="検査済みの乗車記録。TLCの2025-01〜05と、運用DBから取り込んだ2025-06以降",
)
@dp.expect_all_or_drop(DROP_RULES)
@dp.expect_all(WARN_RULES)
def trips_silver() -> DataFrame:
    return (
        _history()
        .unionByName(_live())
        .withColumn("pickup_hour", F.date_trunc("hour", F.col("pickup_datetime")))
    )


@dp.materialized_view(
    name="pickup_hours",
    private=True,
    comment="乗車が1件以上ある1時間の一覧。zone_hourly_demandの時刻の軸",
)
def pickup_hours() -> DataFrame:
    return (
        spark.read.table("trips_silver")
        .where(F.col("pu_location_id").between(ZONE_MIN, ZONE_MAX))
        .groupBy("pickup_hour")
        .agg(F.count(F.lit(1)).alias("n_trips"))
    )


@dp.materialized_view(
    name="zone_hourly_demand",
    comment="ゾーン×1時間の乗車数。乗車がない時間は0。列は1日目のfeatures.zone_hourly_demandと同じ",
)
def zone_hourly_demand() -> DataFrame:
    zones = (
        spark.read.table(ZONES_TABLE)
        .where(F.col("LocationID").between(ZONE_MIN, ZONE_MAX))
        .select(F.col("LocationID").cast("int").alias("zone_id"))
    )
    hours = spark.read.table("pickup_hours").select("pickup_hour")
    trips = spark.read.table("trips_silver").select(
        F.col("pu_location_id").alias("zone_id"),
        F.col("pickup_hour"),
        F.lit(1).alias("trip"),
    )
    # ゾーンと時刻の組み合わせに乗車記録を左外部結合し、最後に数える。乗車がない組み合わせは0になる
    return (
        zones.crossJoin(hours)
        .join(trips, ["zone_id", "pickup_hour"], "left")
        .groupBy("zone_id", "pickup_hour")
        .agg(F.count("trip").cast("int").alias("pickup_count"))
    )
