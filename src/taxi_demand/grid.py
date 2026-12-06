"""23日目: zone_hourly_demandを(ゾーン, 時間)の密な配列にする。torchとdatabricks-feature-engineeringに依存しない。"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEMAND_TABLE = "advent2026.features.zone_hourly_demand"
ZONE_MIN, ZONE_MAX = 1, 263
HISTORY = 168
GRID_START, GRID_END = "2025-01-01 00:00:00", "2025-06-01 00:00:00"
# 1日目のtrain.pyのPERIODSと同じ。学習は168時間のウィンドウが埋まる2025-01-08 00:00から
PERIODS = {
    "train": ("2025-01-08 00:00:00", "2025-04-01 00:00:00"),
    "valid": ("2025-04-01 00:00:00", "2025-05-01 00:00:00"),
    "test": ("2025-05-01 00:00:00", "2025-06-01 00:00:00"),
}


def load_grid(spark, version: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """指定したバージョンを読み、(263ゾーン, 3,624時間)の配列にする。"""
    pdf = spark.sql(f"""
        SELECT zone_id, pickup_hour, pickup_count
        FROM {DEMAND_TABLE} VERSION AS OF {version}
        WHERE pickup_hour >= TIMESTAMP '{GRID_START}' AND pickup_hour < TIMESTAMP '{GRID_END}'
    """).toPandas()
    pdf["pickup_hour"] = pd.to_datetime(pdf["pickup_hour"]).astype("datetime64[ns]")  # 時刻の精度をそろえる
    hours = pd.date_range(GRID_START, GRID_END, freq="h", inclusive="left")
    grid = pdf.pivot(index="zone_id", columns="pickup_hour", values="pickup_count").reindex(
        index=range(ZONE_MIN, ZONE_MAX + 1), columns=hours
    )
    if grid.isna().to_numpy().any():
        raise ValueError("ゾーン×時間のグリッドに欠けがある")
    return grid.to_numpy(dtype=np.float32), hours


def period_hours(hours: pd.DatetimeIndex, period: str) -> np.ndarray:
    """期間に入る時刻の添字。168時間のウィンドウが埋まらない時刻があれば止める。"""
    start, end = PERIODS[period]
    idx = np.flatnonzero((hours >= pd.Timestamp(start)) & (hours < pd.Timestamp(end)))
    if idx[0] < HISTORY:
        raise ValueError(f"{period}に168時間のウィンドウが埋まらない時刻がある")
    return idx
