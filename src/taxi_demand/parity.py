"""同じ特徴量生成と学習を、手元(Databricks Connect)とノートブックで動かし、結果を比べる(22日目)。

手元で動かす: PYTHONPATH=src python -m taxi_demand.parity run
比べる:       PYTHONPATH=src python -m taxi_demand.parity compare
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_demand.data import DEMAND_TABLE, LABEL_COL, TRIPS_TABLE, zone_hour_grid
from taxi_demand.features import FEATURE_NAMES, reference_features
from taxi_demand.model import DemandModel
from taxi_demand.session import configure, dumps, get_spark

# 1日目で作った範囲。2025-06の行は14日目以降に足されるので比べない
GRID_PERIOD = ("2025-01-01 00:00:00", "2025-06-01 00:00:00")
PERIODS = {
    "train": ("2025-01-08 00:00:00", "2025-04-01 00:00:00"),
    "valid": ("2025-04-01 00:00:00", "2025-05-01 00:00:00"),
}
LOCAL_RESULT = "reports/22_parity_local.json"
NOTEBOOK_RESULT = "/Volumes/advent2026/ml/artifacts/day22/parity_notebook.json"


def between(start: str, end: str):
    return (F.col("pickup_hour") >= F.to_timestamp(F.lit(start))) & (
        F.col("pickup_hour") < F.to_timestamp(F.lit(end))
    )


def grid_vs_table(spark: SparkSession) -> dict:
    start, end = GRID_PERIOD
    grid = zone_hour_grid(spark, spark.table(TRIPS_TABLE), start, end)
    table = spark.table(DEMAND_TABLE).where(between(start, end)).select("zone_id", "pickup_hour", "pickup_count")
    return {
        "grid_rows": grid.count(),
        "table_rows": table.count(),
        "only_in_grid": grid.exceptAll(table).count(),
        "only_in_table": table.exceptAll(grid).count(),
    }


def build_frames(spark: SparkSession) -> dict[str, DataFrame]:
    demand = spark.table(DEMAND_TABLE).where(between(*GRID_PERIOD))
    features = reference_features(demand).withColumnRenamed("pickup_count", LABEL_COL)
    return {name: features.where(between(start, end)) for name, (start, end) in PERIODS.items()}


def feature_digest(df: DataFrame) -> dict:
    """行数、特徴量ごとの欠損の件数と合計、行ごとのCRC32の合計。"""
    cols = ["zone_id", "pickup_hour", LABEL_COL, *FEATURE_NAMES]

    def as_text(c: str):
        col = F.round(F.col(c), 6) if c in FEATURE_NAMES else F.col(c)
        return F.coalesce(col.cast("string"), F.lit("null"))

    aggs = [
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.crc32(F.concat_ws("|", *[as_text(c) for c in cols]).cast("binary"))).alias("row_crc_sum"),
    ]
    for c in FEATURE_NAMES:
        aggs.append(F.sum(F.col(c).isNull().cast("int")).alias(f"{c}_nulls"))
        aggs.append(F.round(F.sum(c), 3).alias(f"{c}_sum"))
    return df.agg(*aggs).first().asDict()


def metrics(y_true, y_pred) -> dict[str, float]:
    """1日目のevaluateと同じ定義のMAE、RMSE、WAPE。"""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "wape": float(np.sum(np.abs(err)) / np.sum(y_true)),
    }


def run_parity(spark: SparkSession, where: str) -> dict:
    result = {
        "where": where,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "spark_version": spark.version,
        "xgboost": xgboost.__version__,
    }
    t0 = time.perf_counter()
    result["grid_vs_table"] = grid_vs_table(spark)
    t1 = time.perf_counter()
    frames = build_frames(spark)
    result["digest"] = {name: feature_digest(df) for name, df in frames.items()}
    t2 = time.perf_counter()
    pdfs = {name: df.orderBy("zone_id", "pickup_hour").toPandas() for name, df in frames.items()}
    t3 = time.perf_counter()
    model = DemandModel().fit(pdfs["train"], label_col=LABEL_COL)
    t4 = time.perf_counter()
    pred = model.predict(None, pdfs["valid"])
    result["valid_metrics"] = metrics(pdfs["valid"][LABEL_COL], pred)
    result["valid_pred_head"] = [round(float(x), 6) for x in pred[:5]]
    result["seconds"] = {
        "grid": round(t1 - t0, 2),
        "features": round(t2 - t1, 2),
        "to_pandas": round(t3 - t2, 2),
        "fit": round(t4 - t3, 2),
    }
    return result


def compare(local: dict, notebook: dict) -> dict:
    out = {
        "grid_vs_table": {"local": local["grid_vs_table"], "notebook": notebook["grid_vs_table"]},
        "digest_equal": {p: local["digest"][p] == notebook["digest"][p] for p in PERIODS},
        "pred_head_max_abs_diff": max(
            abs(a - b) for a, b in zip(local["valid_pred_head"], notebook["valid_pred_head"])
        ),
    }
    for name in ["mae", "rmse", "wape"]:
        a, b = local["valid_metrics"][name], notebook["valid_metrics"][name]
        out[f"valid_{name}"] = {"local": a, "notebook": b, "abs_diff": abs(a - b)}
    for key in ["python", "platform", "spark_version", "xgboost", "seconds"]:
        out[key] = {"local": local[key], "notebook": notebook[key]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="手元とノートブックの結果を比べる(22日目)")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "compare"])
    parser.add_argument("--local", default=LOCAL_RESULT)
    parser.add_argument("--notebook", default=NOTEBOOK_RESULT)
    args = parser.parse_args()

    spark = configure(get_spark())
    try:
        if args.command == "run":
            result = run_parity(spark, where="local")
            Path(args.local).parent.mkdir(parents=True, exist_ok=True)
            Path(args.local).write_text(dumps(result))
            print(dumps(result))
        else:
            local = json.loads(Path(args.local).read_text())
            # ボリュームのファイルも、Sparkで読めば手元にマウントがなくても読める
            notebook = json.loads(spark.read.text(args.notebook, wholetext=True).first()[0])
            print(dumps(compare(local, notebook)))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
