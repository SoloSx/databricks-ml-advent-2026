"""zone_hour_gridの単体テスト。入力は小さなDataFrameで、計算はサーバーレスのコンピュートで動く(22日目)。"""
import pytest
from pyspark.sql import functions as F

from taxi_demand.data import zone_hour_grid

pytestmark = pytest.mark.remote

TRIP_DDL = (
    "tpep_pickup_datetime STRING, tpep_dropoff_datetime STRING, "
    "PULocationID INT, trip_distance DOUBLE, source_month STRING"
)


def trips_df(spark, rows):
    return spark.createDataFrame(rows, TRIP_DDL).select(
        F.to_timestamp("tpep_pickup_datetime").alias("tpep_pickup_datetime"),
        F.to_timestamp("tpep_dropoff_datetime").alias("tpep_dropoff_datetime"),
        "PULocationID",
        "trip_distance",
        "source_month",
    )


def counts(grid):
    rows = grid.select(
        "zone_id", F.date_format("pickup_hour", "yyyy-MM-dd HH:mm").alias("hour"), "pickup_count"
    ).collect()
    return {(r.zone_id, r.hour): r.pickup_count for r in rows}


def test_zero_fill(spark):
    trips = trips_df(spark, [
        ("2025-03-01 00:10:00", "2025-03-01 00:20:00", 1, 1.0, "2025-03"),
        ("2025-03-01 00:50:00", "2025-03-01 01:10:00", 1, 2.0, "2025-03"),
        ("2025-03-01 01:05:00", "2025-03-01 01:30:00", 2, 3.0, "2025-03"),
    ])
    got = counts(zone_hour_grid(spark, trips, "2025-03-01 00:00:00", "2025-03-01 03:00:00", zone_min=1, zone_max=3))
    assert len(got) == 3 * 3
    assert got[(1, "2025-03-01 00:00")] == 2
    assert got[(2, "2025-03-01 01:00")] == 1
    assert sum(got.values()) == 3


def test_excluded_trips(spark):
    trips = trips_df(spark, [
        ("2025-03-01 05:00:00", "2025-03-01 05:30:00", 1, 1.0, "2025-03"),  # 数える
        ("2025-03-01 05:10:00", "2025-03-01 05:20:00", 1, 1.0, "2025-02"),  # 対象月の外
        ("2025-03-01 05:10:00", "2025-03-01 05:20:00", 1, -0.1, "2025-03"),  # 距離が負
        ("2025-03-01 05:10:00", "2025-03-01 05:00:00", 1, 1.0, "2025-03"),  # 乗車が降車より後
        ("2025-03-01 05:10:00", "2025-03-01 05:20:00", 1, None, "2025-03"),  # 距離が欠損
        ("2025-03-01 05:10:00", "2025-03-01 05:20:00", 264, 1.0, "2025-03"),  # 使わないゾーン
    ])
    got = counts(zone_hour_grid(spark, trips, "2025-03-01 05:00:00", "2025-03-01 06:00:00"))
    assert got[(1, "2025-03-01 05:00")] == 1
    assert sum(got.values()) == 1


def test_period_is_half_open(spark):
    trips = trips_df(spark, [
        ("2025-03-01 00:00:00", "2025-03-01 00:10:00", 1, 1.0, "2025-03"),  # startちょうどは含む
        ("2025-03-01 02:00:00", "2025-03-01 02:10:00", 1, 1.0, "2025-03"),  # endちょうどは含まない
    ])
    got = counts(zone_hour_grid(spark, trips, "2025-03-01 00:00:00", "2025-03-01 02:00:00", zone_min=1, zone_max=1))
    assert got == {(1, "2025-03-01 00:00"): 1, (1, "2025-03-01 01:00"): 0}


def test_dst_day_has_24_hours(spark):
    """ニューヨークの夏時間が始まる2025-03-09も、セッションのタイムゾーン(UTC)では24時間ある。"""
    grid = zone_hour_grid(spark, trips_df(spark, []), "2025-03-09 00:00:00", "2025-03-10 00:00:00", zone_min=1, zone_max=1)
    assert grid.count() == 24


def test_schema_and_unique_keys(spark):
    grid = zone_hour_grid(spark, trips_df(spark, []), "2025-03-01 00:00:00", "2025-03-02 00:00:00", zone_min=1, zone_max=5)
    assert [(f.name, f.dataType.simpleString()) for f in grid.schema.fields] == [
        ("zone_id", "int"), ("pickup_hour", "timestamp"), ("pickup_count", "int"),
    ]
    assert grid.count() == grid.select("zone_id", "pickup_hour").distinct().count() == 5 * 24
