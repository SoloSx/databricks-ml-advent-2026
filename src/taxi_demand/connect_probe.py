"""このリポジトリのコードが使うAPIを1つずつ試し、結果を記録する(22日目)。

手元: PYTHONPATH=src python -m taxi_demand.connect_probe
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Callable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from taxi_demand.session import configure, dumps, get_spark

PROBE_TABLE = "advent2026.ml.zz_day22_probe"
LOCAL_PROBE_RESULT = "reports/22_probe_local.json"
NOTEBOOK_PROBE_RESULT = "/Volumes/advent2026/ml/artifacts/day22/probe_notebook.json"


def check_create_then_insert(spark):
    """1日目のbuild_zone_hourly_demandと同じ形。列を書いたCREATEのあとにINSERT ... SELECT。"""
    spark.sql(f"CREATE OR REPLACE TABLE {PROBE_TABLE} (zone_id INT, n BIGINT)")
    spark.sql(f"INSERT INTO {PROBE_TABLE} SELECT CAST(id AS INT), id FROM range(3)")
    return spark.table(PROBE_TABLE).count()


def check_ctas(spark):
    spark.sql(f"CREATE OR REPLACE TABLE {PROBE_TABLE}_ctas AS SELECT id FROM range(3)")
    return spark.table(f"{PROBE_TABLE}_ctas").count()


def check_save_as_table(spark):
    spark.sql("SELECT id FROM range(3)").write.mode("overwrite").saveAsTable(f"{PROBE_TABLE}_saved")
    return spark.table(f"{PROBE_TABLE}_saved").count()


def check_spark_context(spark):
    return spark.sparkContext.defaultParallelism


def check_rdd(spark):
    return spark.range(3).rdd.count()


def check_volume_via_spark(spark):
    """19日目のread_yellow_trips_from_volumeと同じく、ボリュームのParquetをSparkで読む。"""
    from taxi_demand.data import TLC_LANDING_DIR

    return spark.read.parquet(f"{TLC_LANDING_DIR}/yellow/yellow_tripdata_2025-01.parquet").count()


def check_volume_via_open(spark):
    """19日目のread_manifestは、Pythonのopenでボリュームのファイルを読む。"""
    from taxi_demand.data import TLC_MANIFEST, read_manifest

    return {"exists": os.path.exists(TLC_MANIFEST), "files_in_manifest": len(read_manifest())}


def check_dbutils_fs(spark):
    from databricks.sdk import WorkspaceClient

    return [f.name for f in WorkspaceClient().dbutils.fs.ls("/Volumes/advent2026/ml/artifacts")][:5]


def check_fe_build_features(spark):
    """Featureを組み立てるだけで、ワークスペースは呼ばない。"""
    from taxi_demand.features import build_features

    return [f.name for f in build_features()]


def check_fe_get_feature(spark):
    from databricks.feature_engineering import FeatureEngineeringClient

    return FeatureEngineeringClient().get_feature(full_name="advent2026.features.pickups_1h").name


def check_fe_create_training_set(spark):
    from databricks.feature_engineering import FeatureEngineeringClient

    from taxi_demand.data import LABEL_COL, build_labeled_df
    from taxi_demand.features import get_registered_features

    fe = FeatureEngineeringClient()
    labeled = build_labeled_df(spark, "2025-03-03 07:00:00", "2025-03-03 08:00:00")
    training_set = fe.create_training_set(df=labeled, features=get_registered_features(fe), label=LABEL_COL)
    return training_set.load_df().count()


def check_udf_environment(spark):
    """UDFの中で、サーバーのPythonとpandasのバージョンを返す。"""
    def env(batches):
        import platform

        import pandas

        for _ in batches:
            yield pandas.DataFrame({"python": [platform.python_version()], "pandas": [pandas.__version__]})

    return spark.range(1).mapInPandas(env, "python STRING, pandas STRING").first().asDict()


def check_udf_imports_taxi_demand(spark):
    """UDFの中から、手元のパッケージtaxi_demandを読み込む。"""
    def with_time_features(batches):
        from taxi_demand.model import add_time_features

        for pdf in batches:
            yield add_time_features(pdf)[["pickup_hour", "hour_of_day", "day_of_week", "is_weekend"]]

    hours = spark.range(1).select(F.expr("TIMESTAMP '2025-03-03 07:00:00'").alias("pickup_hour"))
    schema = "pickup_hour TIMESTAMP, hour_of_day BIGINT, day_of_week BIGINT, is_weekend BIGINT"
    return hours.mapInPandas(with_time_features, schema).first().asDict()


def check_mlflow_search(spark):
    """2日目の実験を読むだけで、runは作らない。"""
    import mlflow

    mlflow.set_tracking_uri("databricks")  # TODO(確認): DEFAULTのプロファイルの認証が使われるか
    experiments = mlflow.search_experiments(filter_string="name = '/Shared/advent2026/demand-forecast'")
    return [e.experiment_id for e in experiments]


CHECKS: dict[str, Callable[[SparkSession], object]] = {
    "create_then_insert": check_create_then_insert,
    "ctas": check_ctas,
    "save_as_table": check_save_as_table,
    "spark_context": check_spark_context,
    "rdd": check_rdd,
    "volume_via_spark": check_volume_via_spark,
    "volume_via_open": check_volume_via_open,
    "dbutils_fs": check_dbutils_fs,
    "fe_build_features": check_fe_build_features,
    "fe_get_feature": check_fe_get_feature,
    "udf_environment": check_udf_environment,
    "udf_imports_taxi_demand": check_udf_imports_taxi_demand,
    "mlflow_search": check_mlflow_search,
    # サーバーレスのノートブックでは、これのあとでSparkのセッションが使えなくなったので最後に置く
    "fe_create_training_set": check_fe_create_training_set,
}


def _reason(e: Exception) -> str:
    """失敗の理由の1行。PythonExceptionはメッセージの1行目が空で、UDFの中の例外は後ろの行に出るので、例外の名前で始まる行を優先する。"""
    lines = [line.strip() for line in str(e).splitlines() if line.strip()]
    errors = [line for line in lines if re.match(r"^\w+(Error|Exception): ", line)]
    return (errors[-1] if errors else lines[0] if lines else "")[:300]


def run_checks(spark: SparkSession) -> list[dict]:
    results = []
    for name, check in CHECKS.items():
        try:
            results.append({"check": name, "ok": True, "value": check(spark)})
        except Exception as e:  # 失敗の理由を残して次のチェックへ進む
            results.append({"check": name, "ok": False, "error": type(e).__name__, "message": _reason(e)})
    return results


def cleanup(spark: SparkSession) -> None:
    for suffix in ["", "_ctas", "_saved"]:
        spark.sql(f"DROP TABLE IF EXISTS {PROBE_TABLE}{suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="手元から使えるAPIの確認(22日目)")
    parser.add_argument("--out", default=LOCAL_PROBE_RESULT)
    args = parser.parse_args()

    spark = configure(get_spark())
    try:
        results = run_checks(spark)
    finally:
        cleanup(spark)
        spark.stop()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(dumps(results))
    for r in results:
        print(f"{r['check']:<26} {'OK' if r['ok'] else 'NG'} {r.get('error', '')} {r.get('message', '')}")


if __name__ == "__main__":
    main()
