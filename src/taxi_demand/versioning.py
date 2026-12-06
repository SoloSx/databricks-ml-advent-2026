"""Unity Catalogのマネージドテーブル(Delta Lake)のバージョンを扱う関数。

学習に使ったテーブルのバージョンをMLflowのrunに記録し、後からそのバージョンのデータを読み出す。
"""
from __future__ import annotations

import datetime as dt

import mlflow
from mlflow.data.delta_dataset_source import DeltaDatasetSource
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# runのタグのキー。テーブル名ごとに1つ
VERSION_TAG_PREFIX = "advent2026.table_version."


def current_version(spark: SparkSession, table_name: str) -> int:
    """最新のコミットのバージョンを返す(DESCRIBE HISTORYは新しい順に並ぶ)。"""
    row = spark.sql(f"DESCRIBE HISTORY {table_name} LIMIT 1").first()
    return int(row["version"])


def my_last_version(
    spark: SparkSession, table_name: str, operation: str, after: int
) -> int:
    """afterより後に自分が実行した操作operationのバージョンを返す。

    Predictive Optimizationや自動アップグレードも同じテーブルにコミットするため、
    最新のバージョンではなく、操作の種類と実行したユーザーで絞り込む。
    """
    row = (
        spark.sql(f"DESCRIBE HISTORY {table_name}")
        .where(
            (F.col("operation") == operation)
            & (F.col("userName") == F.expr("current_user()"))
            & (F.col("version") > after)
        )
        .agg(F.max("version").alias("version"))
        .first()
    )
    if row["version"] is None:
        raise ValueError(f"{operation} after version {after} was not found in the history")
    return int(row["version"])


def version_at(spark: SparkSession, table_name: str, at: dt.datetime) -> int | None:
    """時刻atの時点で最新だったバージョンを返す。履歴に残っていなければNoneを返す。"""
    row = (
        spark.sql(f"DESCRIBE HISTORY {table_name}")
        .where(F.col("timestamp") <= F.lit(at))
        .agg(F.max("version").alias("version"))
        .first()
    )
    return None if row["version"] is None else int(row["version"])


def read_version(spark: SparkSession, table_name: str, version: int) -> DataFrame:
    """タイムトラベルで指定したバージョンを読む。"""
    return spark.read.option("versionAsOf", version).table(table_name)


def log_table_version(
    table_name: str,
    version: int,
    context: str = "training",
    targets: str | None = None,
) -> None:
    """実行中のrunに、テーブルのバージョンをデータセットとタグの2通りで記録する。"""
    dataset = mlflow.data.load_delta(
        table_name=table_name,
        version=str(version),  # ドキュメントの型ヒントはOptional[str]
        targets=targets,
        name=f"{table_name}@v{version}",
    )
    mlflow.log_input(dataset, context=context)
    # 整数の0はDeltaDatasetSourceの記録から省かれるため、タグにも残す
    mlflow.set_tag(f"{VERSION_TAG_PREFIX}{table_name}", str(version))


def find_table_version_in_run(run_id: str, table_name: str) -> int | None:
    """runに記録されたテーブルのバージョンを、タグ、データセットの順に探す。"""
    run = mlflow.get_run(run_id)
    tag = run.data.tags.get(f"{VERSION_TAG_PREFIX}{table_name}")
    if tag is not None:
        return int(tag)
    for dataset_input in run.inputs.dataset_inputs:
        # Delta以外のソースはget_sourceで復元できない場合があるため飛ばす
        if dataset_input.dataset.source_type != "delta_table":
            continue
        source = mlflow.data.get_source(dataset_input)
        if (
            isinstance(source, DeltaDatasetSource)
            and (source.delta_table_name or "").lower() == table_name.lower()
            and source.delta_table_version is not None
        ):
            return int(source.delta_table_version)
    return None


def count_differences(
    spark: SparkSession, table_name: str, version_a: int, version_b: int
) -> dict[str, int]:
    """2つのバージョンの差を、重複も数える差集合の行数で返す。両方0なら同じデータ。"""
    a = read_version(spark, table_name, version_a)
    b = read_version(spark, table_name, version_b)
    return {
        "only_in_a": a.exceptAll(b).count(),
        "only_in_b": b.exceptAll(a).count(),
    }


def changed_rows(
    spark: SparkSession,
    table_name: str,
    old_version: int,
    new_version: int,
    keys: tuple[str, ...] = ("zone_id", "pickup_hour"),
    value: str = "pickup_count",
) -> DataFrame:
    """キーで照合し、値が変わった行(片方にしかない行を含む)を返す。"""
    old = read_version(spark, table_name, old_version).select(
        *keys, F.col(value).alias(f"{value}_old")
    )
    new = read_version(spark, table_name, new_version).select(
        *keys, F.col(value).alias(f"{value}_new")
    )
    return old.join(new, on=list(keys), how="full_outer").where(
        ~F.col(f"{value}_old").eqNullSafe(F.col(f"{value}_new"))
    )


def fingerprint(df: DataFrame, digits: int = 6) -> dict[str, str | int]:
    """行の順序によらないDataFrameの指紋(行数と、行ごとのハッシュの合計)を返す。

    浮動小数点の列は、集計の順序で末尾の桁が変わる可能性があるため、丸めてからハッシュを取る。
    """
    cols = []
    for name, dtype in sorted(df.dtypes):
        col = F.col(name)
        cols.append(F.round(col, digits) if dtype in ("double", "float") else col)
    row = (
        df.select(F.xxhash64(*cols).cast("decimal(38,0)").alias("h"))
        .agg(F.count("*").alias("rows"), F.sum("h").alias("checksum"))
        .first()
    )
    return {"rows": int(row["rows"]), "checksum": str(row["checksum"])}
