"""乗車記録の検査ルール。パイプライン(pipelines/demand_sdp.py)と検証のSQLで共有する。"""

ZONE_MIN, ZONE_MAX = 1, 263  # 264(Unknown)と265(N/A)は集計に使わない

# 満たさない行を出力から除くルール。1日目のdata.build_zone_hourly_demandのWHERE句と同じ条件にし、
# NULLの列があっても偽になるようにIS NOT NULLを明示する
DROP_RULES = {
    "pickup_in_source_month": (
        "pickup_datetime IS NOT NULL AND source_month IS NOT NULL "
        "AND date_format(pickup_datetime, 'yyyy-MM') = source_month"
    ),
    "non_negative_distance": "trip_distance IS NOT NULL AND trip_distance >= 0",
    "pickup_not_after_dropoff": (
        "pickup_datetime IS NOT NULL AND dropoff_datetime IS NOT NULL "
        "AND pickup_datetime <= dropoff_datetime"
    ),
}

# 満たさない行も残し、件数だけを記録するルール
WARN_RULES = {
    "known_pickup_zone": (
        f"pu_location_id IS NOT NULL AND pu_location_id BETWEEN {ZONE_MIN} AND {ZONE_MAX}"
    ),
}
