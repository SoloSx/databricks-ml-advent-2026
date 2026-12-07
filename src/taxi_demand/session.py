"""Sparkのセッションを得る。手元ではDatabricks Connectのセッション、Databricksの上ではそのコンピュートのセッション(22日目)。

接続にかかる時間を測る: PYTHONPATH=src python -m taxi_demand.session
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

from pyspark.sql import SparkSession

SESSION_TIME_ZONE = "UTC"


def get_spark() -> SparkSession:
    """コンピュートはコードに書かず、DEFAULTのプロファイル(serverless_compute_id = auto)で決める。"""
    try:
        from databricks.connect import DatabricksSession
    except ImportError:
        return SparkSession.builder.getOrCreate()
    return DatabricksSession.builder.getOrCreate()


def configure(spark: SparkSession) -> SparkSession:
    spark.conf.set("spark.sql.session.timeZone", SESSION_TIME_ZONE)
    return spark


def dumps(obj) -> str:
    """Decimalや時刻はそのまま文字列にする。"""
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def measure() -> dict:
    """セッションの作成(databricks.connectの読み込みを含む)、1回目と2回目のクエリの時間を測る。"""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    spark = get_spark()
    t1 = time.perf_counter()
    spark.range(1).collect()
    t2 = time.perf_counter()
    spark.range(1).collect()
    t3 = time.perf_counter()
    info = {
        "started_at": started_at,
        "get_or_create_s": round(t1 - t0, 3),
        "first_query_s": round(t2 - t1, 3),
        "second_query_s": round(t3 - t2, 3),
        "server_spark_version": spark.version,
        "python": platform.python_version(),
        "databricks_connect": package_version("databricks-connect"),
    }
    spark.stop()
    return info


if __name__ == "__main__":
    print(json.dumps(measure(), ensure_ascii=False))
