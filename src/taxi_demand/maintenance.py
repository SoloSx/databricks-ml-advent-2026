"""Predictive Optimizationの設定とテーブルのファイル配置を調べ、比較用のテーブルを作る。"""
from __future__ import annotations

import json
from datetime import date, timedelta

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

CATALOG = "advent2026"
SOURCE_TABLE = f"{CATALOG}.raw.yellow_trips"
BENCH_ON = f"{CATALOG}.raw.yellow_trips_po_on"
BENCH_OFF = f"{CATALOG}.raw.yellow_trips_po_off"
SERIES_TABLES = [
    SOURCE_TABLE,                              # 1日目
    f"{CATALOG}.features.zone_hourly_demand",  # 1日目(4日目で保持期間を30日に変更)
    f"{CATALOG}.raw.trips_live",               # 8日目
    f"{CATALOG}.sdp.trips_silver",             # 9日目
    f"{CATALOG}.sdp.zone_hourly_demand",       # 9日目
]
COLUMNS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID",
    "passenger_count", "trip_distance", "fare_amount", "total_amount", "source_month",
]
BENCH_DDL = """
CREATE TABLE {table} (
  tpep_pickup_datetime TIMESTAMP,
  tpep_dropoff_datetime TIMESTAMP,
  PULocationID INT,
  DOLocationID INT,
  passenger_count DOUBLE,
  trip_distance DOUBLE,
  fare_amount DOUBLE,
  total_amount DOUBLE,
  source_month STRING
)
{cluster_by}
COMMENT '10日目の比較用。raw.yellow_tripsを1日ずつ追記した写し'
TBLPROPERTIES (
  'delta.autoOptimize.autoCompact' = 'false',
  'delta.autoOptimize.optimizeWrite' = 'false'
)
"""


def describe_extended(spark: SparkSession, kind: str, name: str) -> dict[str, str | None]:
    """DESCRIBE {kind} EXTENDEDの結果を、1列目を項目名、2列目を値にした辞書で返す。"""
    # CATALOG、SCHEMA、TABLEで列名が違うので、列名に頼らず先頭の2列を使う
    rows = spark.sql(f"DESCRIBE {kind} EXTENDED {name}").collect()
    return {str(r[0]).strip(): r[1] for r in rows}


def po_setting(spark: SparkSession, kind: str, name: str) -> str | None:
    """Predictive Optimizationの行の値を返す。継承した設定ならその旨も値に含まれる。"""
    for key, value in describe_extended(spark, kind, name).items():
        if key.lower() == "predictive optimization":
            return value
    return None


def table_layout(spark: SparkSession, table: str) -> dict:
    """設定、ファイル数、大きさ、クラスタリングを1行にまとめる。"""
    row: dict = {"table": table}
    try:
        info = describe_extended(spark, "TABLE", table)
        row["type"] = info.get("Type")
        row["predictive_optimization"] = po_setting(spark, "TABLE", table)
        detail = spark.sql(f"DESCRIBE DETAIL {table}").first().asDict()
        props = {r[0]: r[1] for r in spark.sql(f"SHOW TBLPROPERTIES {table}").collect()}
        row.update(
            num_files=detail.get("numFiles"),
            size_bytes=detail.get("sizeInBytes"),
            clustering_columns=detail.get("clusteringColumns"),
            cluster_by_auto=props.get("clusterByAuto"),
            deleted_file_retention=props.get("delta.deletedFileRetentionDuration"),
        )
    except Exception as e:  # マテリアライズドビューなどで使えない文があれば、エラーを残して続ける
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return row


def history_by_operation(spark: SparkSession, table: str) -> DataFrame:
    """DESCRIBE HISTORYを、操作、autoの値、実行したユーザーごとに数える。"""
    return (
        spark.sql(f"DESCRIBE HISTORY {table}")
        .groupBy("operation", F.col("operationParameters")["auto"].alias("auto"), "userName")
        .agg(
            F.count("*").alias("n"),
            F.min("timestamp").alias("first_at"),
            F.max("timestamp").alias("last_at"),
        )
        .orderBy("first_at")
    )


def po_evaluations(spark: SparkSession, table: str) -> dict | None:
    """predictive_optimization_evaluationsを返す。Databricks Runtime 18 LTS以上で、有効なマネージドテーブルだけ。"""
    # TODO(確認): DESCRIBE TABLEのリファレンスは「Databricks Runtime 18 and above」と書いており、Predictive Optimizationのページの「18 LTS」と食い違う
    raw = spark.sql(f"DESCRIBE TABLE EXTENDED {table} AS JSON").first()[0]
    return json.loads(raw).get("predictive_optimization_evaluations")


def create_bench_tables(spark: SparkSession) -> None:
    """比較用の2つのテーブルを作る。測る前に操作が走らないよう、どちらも無効にしておく。"""
    for table, cluster_by in [(BENCH_ON, "CLUSTER BY AUTO"), (BENCH_OFF, "")]:
        spark.sql(f"DROP TABLE IF EXISTS {table}")
        spark.sql(BENCH_DDL.format(table=table, cluster_by=cluster_by))
        spark.sql(f"ALTER TABLE {table} DISABLE PREDICTIVE OPTIMIZATION")
    # 新しいテーブルに自動アップグレードで付く自動のリキッドクラスタリングを外す
    # TODO(確認): クラスタリングが付いていないテーブルにCLUSTER BY NONEを実行したときの挙動
    spark.sql(f"ALTER TABLE {BENCH_OFF} CLUSTER BY NONE")


def load_bench_tables(
    spark: SparkSession,
    start: date = date(2025, 1, 1),
    end: date = date(2025, 6, 30),
    files_per_commit: int = 4,
) -> None:
    """乗車日ごとに、2つのテーブルへ同じデータを追記する。1回の追記でfiles_per_commit個のファイルを書く。"""
    src = spark.table(SOURCE_TABLE)
    day = start
    while day <= end:
        lo = F.lit(f"{day} 00:00:00").cast("timestamp")
        hi = F.lit(f"{day + timedelta(days=1)} 00:00:00").cast("timestamp")
        df = (
            src.where((F.col("tpep_pickup_datetime") >= lo) & (F.col("tpep_pickup_datetime") < hi))
            .select(*COLUMNS)
            .repartition(files_per_commit)
        )
        for table in (BENCH_ON, BENCH_OFF):
            df.write.mode("append").saveAsTable(table)
        day += timedelta(days=1)
