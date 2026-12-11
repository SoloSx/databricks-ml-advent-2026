"""reference_featuresの単体テスト(22日目)。"""
import pytest
from pyspark.sql import functions as F

from taxi_demand.features import reference_features


@pytest.mark.remote
def test_windows_use_only_past_rows(spark):
    demand = spark.range(200).select(
        F.lit(1).alias("zone_id"),
        F.expr("timestampadd(HOUR, CAST(id AS INT), TIMESTAMP '2025-03-01 00:00:00')").alias("pickup_hour"),
        F.col("id").cast("int").alias("pickup_count"),
    )
    got = {r.pickup_count: r for r in reference_features(demand).collect()}
    assert got[0].pickups_1h is None and got[0].pickups_avg_24h is None
    assert got[1].pickups_1h == 0
    assert got[24].pickups_avg_24h == pytest.approx(11.5)
    assert got[199].pickups_avg_24h == pytest.approx(186.5)
    assert got[168].pickups_avg_168h == pytest.approx(83.5)
    assert got[167].pickups_same_hour_1w is None
    assert got[168].pickups_same_hour_1w == 0
