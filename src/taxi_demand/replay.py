"""TLCの2025-06のYellow Taxi乗車記録を、乗車時刻の順に運用DBのpublic.trips_liveへ書き込む(再生)。"""

from __future__ import annotations

import argparse
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import psycopg

from taxi_demand.ops_db import connect

SOURCE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-06.parquet"

# TLCの列名からpublic.trips_liveの列名への対応
COLUMN_MAP = {
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "PULocationID": "pu_location_id",
    "DOLocationID": "do_location_id",
    "passenger_count": "passenger_count",
    "trip_distance": "trip_distance",
    "fare_amount": "fare_amount",
    "total_amount": "total_amount",
}
TARGET_COLUMNS = ["trip_id", *COLUMN_MAP.values()]
COLUMN_LIST = ", ".join(TARGET_COLUMNS)


def load_month(cache_dir: Path) -> pd.DataFrame:
    """2025-06のParquetを読み、ファイルの中の行番号からtrip_idを決める。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / SOURCE_URL.rsplit("/", 1)[-1]
    if not path.exists():
        urllib.request.urlretrieve(SOURCE_URL, path)
    df = pd.read_parquet(path, columns=list(COLUMN_MAP)).rename(columns=COLUMN_MAP)
    # 行番号を使うので、同じファイルなら何度実行しても同じtrip_idになる
    df.insert(0, "trip_id", range(1, len(df) + 1))
    # 欠損があるとfloatで読まれるので、NULLを残したまま整数にする
    df["passenger_count"] = df["passenger_count"].astype("Int64")
    return df[TARGET_COLUMNS]


def to_python(value):
    """pandasやnumpyの値を、psycopgが書き込めるPythonの値にする。"""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):  # numpyのスカラー
        return value.item()
    return value


def insert_window(conn: psycopg.Connection, df: pd.DataFrame, start: datetime, end: datetime) -> int:
    """乗車時刻がstart以上end未満の行を1つのトランザクションで書き込み、追加した行数を返す。"""
    batch = df[(df["pickup_datetime"] >= start) & (df["pickup_datetime"] < end)]
    with conn.transaction():
        conn.execute(
            "CREATE TEMP TABLE trips_stage (LIKE public.trips_live INCLUDING DEFAULTS) ON COMMIT DROP"
        )
        with conn.cursor() as cur:
            with cur.copy(f"COPY trips_stage ({COLUMN_LIST}) FROM STDIN") as copy:
                for row in batch.itertuples(index=False, name=None):
                    copy.write_row(tuple(to_python(v) for v in row))
            # 同じ時間帯を再生し直しても重複しないよう、既にあるtrip_idは飛ばす
            cur.execute(
                f"INSERT INTO public.trips_live ({COLUMN_LIST}) "
                f"SELECT {COLUMN_LIST} FROM trips_stage ON CONFLICT (trip_id) DO NOTHING"
            )
            inserted = cur.rowcount
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="2025-06の乗車記録をpublic.trips_liveへ再生する")
    parser.add_argument("--start", required=True, help="再生を始める乗車時刻(例: 2025-06-01T00:00)")
    parser.add_argument("--hours", type=int, required=True, help="再生する時間の長さ")
    parser.add_argument("--step-hours", type=int, default=None, help="1回に書き込む時間の幅。省略時は--hoursと同じ")
    parser.add_argument("--interval-seconds", type=float, default=0, help="書き込みのあいだに待つ秒数")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "advent2026")
    args = parser.parse_args()

    df = load_month(args.cache_dir)
    start = datetime.fromisoformat(args.start)
    end = start + timedelta(hours=args.hours)
    step = timedelta(hours=args.step_hours or args.hours)

    with connect() as conn:
        window_start = start
        while window_start < end:
            window_end = min(window_start + step, end)
            inserted = insert_window(conn, df, window_start, window_end)
            committed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(
                f"{window_start:%Y-%m-%d %H:%M}..{window_end:%Y-%m-%d %H:%M} "
                f"inserted={inserted} committed_at={committed_at}"
            )
            window_start = window_end
            if window_start < end and args.interval_seconds > 0:
                time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
