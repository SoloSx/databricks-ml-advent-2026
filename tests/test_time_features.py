"""時刻の特徴量の単体テスト(22日目)。"""
from datetime import datetime

import pandas as pd
import pytest
from pyspark.sql import functions as F

from taxi_demand.model import TIME_FEATURES, add_time_features


def test_add_time_features_known_dates():
    """Sparkを使わない。2025-03-03は月曜日、2025-03-08は土曜日、2025-03-09は日曜日。"""
    pdf = pd.DataFrame({"pickup_hour": pd.to_datetime(["2025-03-03 07:00", "2025-03-08 23:00", "2025-03-09 02:00"])})
    got = add_time_features(pdf)[TIME_FEATURES].to_dict("list")
    assert got == {"hour_of_day": [7, 23, 2], "day_of_week": [0, 5, 6], "is_weekend": [0, 1, 1]}


@pytest.mark.remote
def test_matches_spark_functions(spark):
    """夏時間の切り替えをはさむ3日間で、手元のpandasとサーバーのSparkの時刻の特徴量が一致する。"""
    hours = spark.range(1).select(
        F.explode(
            F.expr("sequence(TIMESTAMP '2025-03-08 00:00:00', TIMESTAMP '2025-03-10 23:00:00', INTERVAL 1 HOUR)")
        ).alias("pickup_hour")
    )
    expected = hours.select(
        F.date_format("pickup_hour", "yyyy-MM-dd HH:mm").alias("key"),
        F.hour("pickup_hour").alias("hour_of_day"),
        ((F.dayofweek("pickup_hour") + 5) % 7).alias("day_of_week"),
        F.dayofweek("pickup_hour").isin(1, 7).cast("int").alias("is_weekend"),
    ).toPandas()
    local = add_time_features(hours.toPandas())
    local["key"] = local["pickup_hour"].dt.strftime("%Y-%m-%d %H:%M")
    merged = expected.merge(local, on="key", suffixes=("_spark", "_local"))
    assert len(merged) == len(expected) == 72
    for col in TIME_FEATURES:
        assert (merged[f"{col}_spark"] == merged[f"{col}_local"]).all(), col


@pytest.mark.remote
def test_python_datetime_roundtrip(spark):
    """手元のdatetimeを送って受け取ったときに、サーバーでの値と手元に戻った値が送った値と同じか。"""
    sent = [datetime(2025, 3, 9, h) for h in range(6)]
    df = spark.createDataFrame([(t,) for t in sent], "pickup_hour TIMESTAMP")
    on_server = [r.s for r in df.select(F.date_format("pickup_hour", "yyyy-MM-dd HH:mm").alias("s")).collect()]
    received = [r.pickup_hour for r in df.collect()]
    assert on_server == [t.strftime("%Y-%m-%d %H:%M") for t in sent]
    assert received == sent
