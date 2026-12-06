"""ジョブadvent2026-demand-pipelineのタスクで共通に使う定数と関数。"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from mlflow import MlflowClient
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_demand.data import ZONE_MAX, ZONE_MIN

if TYPE_CHECKING:  # 型注釈だけに使う。14_checkをfeature-engineeringのない環境でも動かすため
    from databricks.feature_engineering import FeatureEngineeringClient

MODEL_NAME = "advent2026.ml.demand_xgb"
EXPERIMENT_NAME = "/Shared/advent2026/demand-forecast"
TRIPS_LIVE_TABLE = "advent2026.raw.trips_live"
SDP_DEMAND_TABLE = "advent2026.sdp.zone_hourly_demand"
PREDICTIONS_TABLE = "advent2026.ml.predictions_batch"
# 12日目のRequestSourceの特徴量の列名。features.pyから読むとfeature-engineeringが要るので、ここで定義する
TARGET_HOUR_COL = "target_hour"
# 3日目でmlflow.log_paramsに記録したXGBRegressorの引数名(バージョン1と3のrunの記録と同じ)
XGB_PARAM_KEYS = [
    "objective", "n_estimators", "learning_rate", "max_depth", "subsample",
    "colsample_bytree", "min_child_weight", "tree_method", "random_state",
]


def maybe_fail(task_key: str, fail_task: str) -> None:
    """ジョブのパラメータfail_taskが自分のタスク名なら失敗する(修復実行の検証用)。"""
    if fail_task.strip() == task_key:
        raise RuntimeError(f"fail_task={fail_task!r}のため{task_key}を失敗させる")


def parse_hour(value: str, name: str) -> datetime:
    """'2025-06-03 14:00:00'の形の文字列を、タイムゾーンなしの1時間単位の時刻にする。"""
    text = value.strip()
    if not text or "{{" in text:  # 解決されなかった動的な値の参照は使わない(ポイント2)
        raise ValueError(f"{name}の値が不正: {value!r}")
    ts = datetime.fromisoformat(text)
    if ts.tzinfo is not None or ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{name}はタイムゾーンなしの1時間単位の時刻にする: {value!r}")
    return ts


def fmt_hour(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def xgb_params_from_logged(params: dict[str, str]) -> dict:
    """runに文字列で記録されたパラメータから、XGBRegressorの引数を数値に戻して取り出す。"""
    def cast(value: str):
        for caster in (int, float):
            try:
                return caster(value)
            except ValueError:
                pass
        return value

    return {k: cast(params[k]) for k in XGB_PARAM_KEYS if params.get(k) not in (None, "", "None")}


def find_version_by_run(client: MlflowClient, run_id: str):
    matched = [mv for mv in client.search_model_versions(f"name='{MODEL_NAME}'") if mv.run_id == run_id]
    if len(matched) != 1:
        raise RuntimeError(f"run {run_id}のバージョンが{len(matched)}件見つかった")
    return matched[0]


def hourly_keys(spark: SparkSession, first_hour: datetime, last_hour: datetime) -> DataFrame:
    """ゾーン1〜263と、first_hourからlast_hourまで(両端を含む)の各1時間の組み合わせ。"""
    return spark.sql(f"""
        SELECT z.zone_id, h.pickup_hour
        FROM (SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id) AS z
        CROSS JOIN (
          SELECT explode(sequence(TIMESTAMP '{fmt_hour(first_hour)}', TIMESTAMP '{fmt_hour(last_hour)}',
                                  INTERVAL 1 HOUR)) AS pickup_hour
        ) AS h
    """)


def score_version(fe: FeatureEngineeringClient, version: int, keys: DataFrame) -> DataFrame:
    # 12日目のバージョンは予測する時刻をRequestSourceのtarget_hourで受け取るので、pickup_hourと同じ値を足す
    keys = keys.withColumn(TARGET_HOUR_COL, F.col("pickup_hour"))
    scored = fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{version}", df=keys)
    return scored.select("zone_id", "pickup_hour", "prediction")
