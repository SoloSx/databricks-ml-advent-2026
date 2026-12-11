"""TLCの乗車記録の取り込みと、ゾーン×時間のグリッド化。"""
import io

import pandas as pd
import pyarrow.parquet as pq
import requests
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
CATALOG = "advent2026"
TRIPS_TABLE = f"{CATALOG}.raw.yellow_trips"
ZONES_TABLE = f"{CATALOG}.raw.taxi_zones"
DEMAND_TABLE = f"{CATALOG}.features.zone_hourly_demand"
ZONE_MIN, ZONE_MAX = 1, 263  # 264(Unknown)と265(N/A)は使わない
LABEL_COL = "label"  # ソースのテーブルにない名前にする(ポイント1)

TRIP_SCHEMA = {
    "tpep_pickup_datetime": "timestamp",
    "tpep_dropoff_datetime": "timestamp",
    "PULocationID": "int",
    "DOLocationID": "int",
    "passenger_count": "double",
    "trip_distance": "double",
    "fare_amount": "double",
    "total_amount": "double",
}


def _get(url: str) -> bytes:
    resp = requests.get(url, timeout=600)
    resp.raise_for_status()
    return resp.content


def load_yellow_trips(spark: SparkSession, months: list[str], chunk_rows: int = 1_000_000) -> None:
    """月ごとのParquetから必要な列だけを読み、raw.yellow_tripsを作り直す。"""
    columns_ddl = ", ".join(f"{c} {t.upper()}" for c, t in TRIP_SCHEMA.items())
    spark.sql(
        f"CREATE OR REPLACE TABLE {TRIPS_TABLE} ({columns_ddl}, source_month STRING) "
        "COMMENT 'TLCのYellow Taxiの乗車記録(取り込んだまま)'"
    )
    for month in months:
        url = f"{TLC_BASE_URL}/trip-data/yellow_tripdata_{month}.parquet"
        pdf = pq.read_table(io.BytesIO(_get(url)), columns=list(TRIP_SCHEMA)).to_pandas()
        for start in range(0, len(pdf), chunk_rows):
            (
                spark.createDataFrame(pdf.iloc[start : start + chunk_rows])
                .select([F.col(c).cast(t).alias(c) for c, t in TRIP_SCHEMA.items()])
                .withColumn("source_month", F.lit(month))
                .write.mode("append")
                .saveAsTable(TRIPS_TABLE)
            )


def load_taxi_zones(spark: SparkSession) -> None:
    """ゾーン表のCSVを読み、raw.taxi_zonesを作り直す。"""
    text = _get(f"{TLC_BASE_URL}/misc/taxi_zone_lookup.csv").decode("utf-8")
    # 文字列の"N/A"を欠損値に変えないよう、pandasの既定の欠損値の解釈を切る
    pdf = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    (
        spark.createDataFrame(pdf)
        .select(F.col("LocationID").cast("int").alias("LocationID"), "Borough", "Zone", "service_zone")
        .write.mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(ZONES_TABLE)
    )

def build_zone_hourly_demand(spark: SparkSession, start: str, end: str) -> None:
    """[start, end)の各1時間とゾーン1〜263の組み合わせごとに乗車数を集計し、乗車がない時間は0で埋める。"""
    spark.sql(f"""
        CREATE OR REPLACE TABLE {DEMAND_TABLE} (
          zone_id INT NOT NULL,
          pickup_hour TIMESTAMP NOT NULL,
          pickup_count INT NOT NULL
        )
        COMMENT 'ゾーン×1時間の乗車数。乗車がない時間は0。Feature Viewsのソース'
    """)
    spark.sql(f"""
        INSERT INTO {DEMAND_TABLE}
        WITH zones AS (
          SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id
        ),
        hours AS (
          SELECT explode(sequence(
            TIMESTAMP '{start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR
          )) AS pickup_hour
        ),
        trips AS (
          SELECT
            PULocationID AS zone_id,
            date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour,
            COUNT(*) AS pickup_count
          FROM {TRIPS_TABLE}
          WHERE date_format(tpep_pickup_datetime, 'yyyy-MM') = source_month
            AND trip_distance >= 0
            AND tpep_pickup_datetime <= tpep_dropoff_datetime
            AND PULocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}
          GROUP BY ALL
        )
        SELECT z.zone_id, h.pickup_hour, CAST(coalesce(t.pickup_count, 0) AS INT) AS pickup_count
        FROM zones AS z
        CROSS JOIN hours AS h
        LEFT JOIN trips AS t
          ON t.zone_id = z.zone_id AND t.pickup_hour = h.pickup_hour
    """)


def build_labeled_df(spark: SparkSession, start: str, end: str) -> DataFrame:
    """[start, end)のラベル付きDataFrame。列はzone_id、pickup_hour、label。"""
    return (
        spark.table(DEMAND_TABLE)
        .where(
            (F.col("pickup_hour") >= F.to_timestamp(F.lit(start)))
            & (F.col("pickup_hour") < F.to_timestamp(F.lit(end)))
        )
        .select("zone_id", "pickup_hour", F.col("pickup_count").alias(LABEL_COL))
    )


def append_zone_hours(spark: SparkSession, start: str, end: str) -> None:
    """[start, end)の各1時間について、ゾーン1〜263の乗車数をzone_hourly_demandに追加する。既にある行は変えない。"""
    spark.sql(f"""
        CREATE OR REPLACE TEMP VIEW new_zone_hours AS
        WITH zones AS (
          SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id
        ),
        hours AS (
          SELECT explode(sequence(
            TIMESTAMP '{start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR
          )) AS pickup_hour
        ),
        trips AS (
          SELECT
            PULocationID AS zone_id,
            date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour,
            COUNT(*) AS pickup_count
          FROM {TRIPS_TABLE}
          WHERE tpep_pickup_datetime >= TIMESTAMP '{start}'
            AND tpep_pickup_datetime < TIMESTAMP '{end}'
            AND date_format(tpep_pickup_datetime, 'yyyy-MM') = source_month
            AND trip_distance >= 0
            AND tpep_pickup_datetime <= tpep_dropoff_datetime
            AND PULocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}
          GROUP BY ALL
        )
        SELECT z.zone_id, h.pickup_hour, CAST(coalesce(t.pickup_count, 0) AS INT) AS pickup_count
        FROM zones AS z
        CROSS JOIN hours AS h
        LEFT JOIN trips AS t
          ON t.zone_id = z.zone_id AND t.pickup_hour = h.pickup_hour
    """)
    spark.sql(f"""
        MERGE INTO {DEMAND_TABLE} AS d
        USING new_zone_hours AS s
        ON d.zone_id = s.zone_id AND d.pickup_hour = s.pickup_hour
        WHEN NOT MATCHED THEN
          INSERT (zone_id, pickup_hour, pickup_count) VALUES (s.zone_id, s.pickup_hour, s.pickup_count)
    """)


# ---- 19日目: Unity Catalogのボリューム ----
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from functools import reduce

LANDING_ROOT = "/Volumes/advent2026/raw/landing"
TLC_LANDING_DIR = f"{LANDING_ROOT}/tlc"
TLC_MANIFEST = f"{TLC_LANDING_DIR}/manifest.json"
CHUNK_BYTES = 8 * 1024 * 1024


def tlc_sources(months: list[str]) -> dict[str, str]:
    """ボリュームに置くパスと、取得元のURLの対応を返す。"""
    sources = {
        f"{TLC_LANDING_DIR}/yellow/yellow_tripdata_{month}.parquet": (
            f"{TLC_BASE_URL}/trip-data/yellow_tripdata_{month}.parquet"
        )
        for month in months
    }
    sources[f"{TLC_LANDING_DIR}/misc/taxi_zone_lookup.csv"] = f"{TLC_BASE_URL}/misc/taxi_zone_lookup.csv"
    return sources


def download_to_volume(url: str, dest: str) -> dict:
    """URLのファイルを先頭から順にボリュームへ書き、大きさ、SHA-256、所要時間を返す。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    started = time.perf_counter()
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        # 追記やseekをせず、1回のopenで書き切る
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                f.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    return {
        "path": dest,
        "url": url,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "seconds": round(time.perf_counter() - started, 2),
        "landed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def read_manifest() -> dict[str, dict]:
    if not os.path.exists(TLC_MANIFEST):
        return {}
    with open(TLC_MANIFEST, "rb") as f:
        return {record["path"]: record for record in json.load(f)["files"]}


def write_manifest(records: dict[str, dict]) -> None:
    body = json.dumps(
        {"files": sorted(records.values(), key=lambda r: r["path"])}, ensure_ascii=False, indent=2
    )
    # 既存のマニフェストは追記せず、全体を書き直す
    with open(TLC_MANIFEST, "wb") as f:
        f.write(body.encode("utf-8"))


def land_tlc_files(months: list[str], overwrite: bool = False) -> list[dict]:
    """TLCの月次Parquetとゾーン表をlandingボリュームに置き、マニフェストを更新する。"""
    manifest = read_manifest()
    sources = tlc_sources(months)
    for dest, url in sources.items():
        if not overwrite and dest in manifest and os.path.exists(dest):
            continue
        manifest[dest] = download_to_volume(url, dest)
    write_manifest(manifest)
    return [manifest[dest] for dest in sources]


def read_yellow_trips_from_volume(spark: SparkSession, months: list[str]) -> DataFrame:
    """landingの月次Parquetを1か月ずつ読み、raw.yellow_tripsと同じ列と型にそろえる。"""
    frames = [
        spark.read.parquet(f"{TLC_LANDING_DIR}/yellow/yellow_tripdata_{month}.parquet")
        .select([F.col(c).cast(t).alias(c) for c, t in TRIP_SCHEMA.items()])
        .withColumn("source_month", F.lit(month))
        for month in months
    ]
    return reduce(DataFrame.unionByName, frames)


def read_taxi_zones_from_volume() -> pd.DataFrame:
    """landingのゾーン表を読む。1日目と同じく、文字列の"N/A"を欠損値にしない。"""
    return pd.read_csv(f"{TLC_LANDING_DIR}/misc/taxi_zone_lookup.csv", dtype=str, keep_default_na=False)


def load_yellow_trips_from_volume(spark: SparkSession, months: list[str]) -> None:
    """1日目のload_yellow_tripsのボリューム版。raw.yellow_tripsを作り直すときに使う。"""
    columns_ddl = ", ".join(f"{c} {t.upper()}" for c, t in TRIP_SCHEMA.items())
    spark.sql(
        f"CREATE OR REPLACE TABLE {TRIPS_TABLE} ({columns_ddl}, source_month STRING) "
        "COMMENT 'TLCのYellow Taxiの乗車記録(取り込んだまま)'"
    )
    read_yellow_trips_from_volume(spark, months).write.mode("append").saveAsTable(TRIPS_TABLE)


def zone_hour_grid(
    spark: SparkSession,
    trips: DataFrame,
    start: str,
    end: str,
    zone_min: int = ZONE_MIN,
    zone_max: int = ZONE_MAX,
) -> DataFrame:
    """build_zone_hourly_demandと同じ条件で、[start, end)の各1時間とゾーンの組み合わせごとの乗車数を返す(22日目)。

    テーブルに書かないので、小さな入力で単体テストできる。
    """
    zones = spark.range(zone_min, zone_max + 1).select(F.col("id").cast("int").alias("zone_id"))
    hours = spark.range(1).select(
        F.explode(
            F.expr(f"sequence(TIMESTAMP '{start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR)")
        ).alias("pickup_hour")
    )
    counts = (
        trips.where(
            (F.date_format("tpep_pickup_datetime", "yyyy-MM") == F.col("source_month"))
            & (F.col("trip_distance") >= 0)
            & (F.col("tpep_pickup_datetime") <= F.col("tpep_dropoff_datetime"))
            & F.col("PULocationID").between(zone_min, zone_max)
        )
        .groupBy(
            F.col("PULocationID").cast("int").alias("zone_id"),
            F.date_trunc("HOUR", "tpep_pickup_datetime").alias("pickup_hour"),
        )
        .agg(F.count(F.lit(1)).alias("n_trips"))
    )
    return (
        zones.crossJoin(hours)
        .join(counts, ["zone_id", "pickup_hour"], "left")
        .select(
            "zone_id",
            "pickup_hour",
            F.coalesce(F.col("n_trips"), F.lit(0)).cast("int").alias("pickup_count"),
        )
    )
