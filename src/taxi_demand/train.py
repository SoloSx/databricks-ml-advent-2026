"""学習データの作成、XGBoostの学習、MLflowへの記録。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.pyfunc
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import Feature
from mlflow.data.dataset import Dataset
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_demand.data import DEMAND_TABLE, LABEL_COL, build_labeled_df
from taxi_demand.evaluate import plot_zone_mae, regression_metrics, zone_errors
from taxi_demand.features import CATALOG, FEATURE_NAMES as DEMAND_FEATURES, SCHEMA, get_registered_features
from taxi_demand.model import TIME_FEATURES, DemandModel, add_time_features

# 学習期間は2025-01-01〜03-31だが、168時間のウィンドウが埋まる2025-01-08 00:00から使う
PERIODS = {
    "train": ("2025-01-08 00:00:00", "2025-04-01 00:00:00"),
    "valid": ("2025-04-01 00:00:00", "2025-05-01 00:00:00"),
    "test": ("2025-05-01 00:00:00", "2025-06-01 00:00:00"),
}


def make_training_set(fe: FeatureEngineeringClient, spark: SparkSession, features: list[Feature], period: str):
    start, end = PERIODS[period]
    return fe.create_training_set(
        df=build_labeled_df(spark, start, end),
        features=features,
        label=LABEL_COL,
    )


# ---- 2日目: MLflowへの記録 ----

SOURCE_TABLE = DEMAND_TABLE
LABEL = LABEL_COL
FEATURE_FULL_NAMES = [f"{CATALOG}.{SCHEMA}.{name}" for name in DEMAND_FEATURES]
# XGBoostに渡す列(需要の4特徴量と時刻の特徴量)と、DemandModelに渡す列(時刻の特徴量はモデルの中で計算する)
MODEL_FEATURES = [*DEMAND_FEATURES, *TIME_FEATURES]
MODEL_INPUT_COLUMNS = ["zone_id", "pickup_hour", *DEMAND_FEATURES]
DATASET_CONTEXTS = {"train": "training", "valid": "validation", "test": "test"}
METRIC_PREFIXES = {"valid": "val", "test": "test"}


def _between(start: str, end: str):
    return (F.col("pickup_hour") >= F.to_timestamp(F.lit(start))) & (
        F.col("pickup_hour") < F.to_timestamp(F.lit(end))
    )


def build_training_df(spark: SparkSession) -> DataFrame:
    """学習からテストまでの全期間について、特徴量を結合したデータフレームを返す"""
    fe = FeatureEngineeringClient()
    training_set = fe.create_training_set(
        df=build_labeled_df(spark, PERIODS["train"][0], PERIODS["test"][1]),
        features=get_registered_features(fe),
        label=LABEL,
    )
    return training_set.load_df()


def split_spark(df: DataFrame) -> dict[str, DataFrame]:
    """データセットの記録に使う、期間ごとのSparkのデータフレーム"""
    return {period: df.where(_between(start, end)) for period, (start, end) in PERIODS.items()}


def to_model_frame(df: DataFrame) -> pd.DataFrame:
    """キーで並べてからpandasに変換し、時刻の特徴量を足す"""
    pdf = df.orderBy("zone_id", "pickup_hour").toPandas()
    return add_time_features(pdf)


def split_pandas(pdf: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """学習と評価に使う、期間ごとのpandasのデータフレーム"""
    out = {}
    for period, (start, end) in PERIODS.items():
        in_period = (pdf["pickup_hour"] >= pd.Timestamp(start)) & (pdf["pickup_hour"] < pd.Timestamp(end))
        out[period] = pdf.loc[in_period].reset_index(drop=True)
    return out


def make_datasets(sdfs: dict[str, DataFrame]) -> dict[str, Dataset]:
    """期間ごとのデータフレームを、ソースのDeltaテーブルを指すデータセットにする"""
    return {
        period: mlflow.data.from_spark(
            sdf,
            # versionを省略し、記録する時点のバージョンをMLflowに推定させる
            table_name=SOURCE_TABLE,
            name=f"zone_hourly_demand_{period}",
            targets=LABEL,
        )
        for period, sdf in sdfs.items()
    }


def log_datasets(datasets: dict[str, Dataset]) -> None:
    for period, dataset in datasets.items():
        mlflow.log_input(dataset, context=DATASET_CONTEXTS[period])


def common_params() -> dict[str, str]:
    """どのrunにも残す、データの条件"""
    params = {f"{period}_period": f"{start}/{end}" for period, (start, end) in PERIODS.items()}
    params["source_table"] = SOURCE_TABLE
    params["features"] = ",".join(FEATURE_FULL_NAMES)
    return params


def evaluate_and_log(
    predictions: dict[str, pd.DataFrame],
    datasets: dict[str, Dataset],
    model_id: str | None = None,
) -> dict[str, float]:
    """検証期間とテスト期間の指標、ゾーン別の誤差の表、図を、実行中のrunに記録する"""
    logged: dict[str, float] = {}
    for period, prefix in METRIC_PREFIXES.items():
        pdf = predictions[period]
        metrics = {
            f"{prefix}_{name}": value
            for name, value in regression_metrics(pdf[LABEL], pdf["prediction"]).items()
        }
        # 指標を評価に使ったデータセットとLoggedModelに結び付ける
        mlflow.log_metrics(metrics, model_id=model_id, dataset=datasets[period])
        logged.update(metrics)

    zone_err = zone_errors(predictions["valid"], label=LABEL)
    mlflow.log_table(zone_err, artifact_file="eval/zone_errors_valid.json")
    fig = plot_zone_mae(zone_err)
    mlflow.log_figure(fig, "eval/zone_mae_valid.png")
    plt.close(fig)
    return logged


BASE_PARAMS = {
    "max_depth": 8,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "tree_method": "hist",
    # early stoppingには最後の指標(mae)が使われる
    "eval_metric": ["rmse", "mae"],
    "seed": 42,
}
OBJECTIVES = {
    "reg:squarederror": {},
    "count:poisson": {},  # max_delta_stepは既定で0.7
    "reg:tweedie": {"tweedie_variance_power": 1.5},
}
NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 50


def train_xgb(train_pdf: pd.DataFrame, valid_pdf: pd.DataFrame, objective: str) -> tuple[xgb.Booster, dict]:
    params = {**BASE_PARAMS, "objective": objective, **OBJECTIVES[objective]}
    dtrain = xgb.DMatrix(train_pdf[MODEL_FEATURES].astype("float64"), label=train_pdf[LABEL])
    dvalid = xgb.DMatrix(valid_pdf[MODEL_FEATURES].astype("float64"), label=valid_pdf[LABEL])
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        # early stoppingにはevalsの最後(valid)が使われる
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=100,
    )
    return booster, params


def run_baseline(sdfs: dict[str, DataFrame], pdfs: dict[str, pd.DataFrame], tags: dict[str, str]) -> str:
    """1週間前の同じ時刻の乗車数をそのまま予測値にするベースライン"""
    run_tags = {**tags, "model_type": "baseline", "logging": "manual"}
    with mlflow.start_run(run_name="baseline-same-hour-1w", tags=run_tags) as run:
        mlflow.log_params({**common_params(), "method": "pickups_same_hour_1w"})
        datasets = make_datasets(sdfs)
        log_datasets(datasets)
        predictions = {
            period: pdfs[period].assign(prediction=pdfs[period]["pickups_same_hour_1w"])
            for period in METRIC_PREFIXES
        }
        evaluate_and_log(predictions, datasets)
        return run.info.run_id


def run_xgb_manual(
    sdfs: dict[str, DataFrame],
    pdfs: dict[str, pd.DataFrame],
    objective: str,
    tags: dict[str, str],
    code_path: str,
) -> str:
    """1つの目的関数でXGBoostを学習し、手動ログで記録する"""
    run_name = f"xgb-{objective.split(':')[1]}"
    run_tags = {**tags, "model_type": "xgboost", "objective": objective, "logging": "manual"}
    with mlflow.start_run(run_name=run_name, tags=run_tags) as run:
        datasets = make_datasets(sdfs)
        log_datasets(datasets)

        booster, params = train_xgb(pdfs["train"], pdfs["valid"], objective)
        # xgboost.trainは最後の反復のモデルを返すので、最良の反復までに切り詰める
        best_booster = booster[: booster.best_iteration + 1]

        mlflow.log_params(
            {
                **common_params(),
                **params,
                "num_boost_round": NUM_BOOST_ROUND,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            }
        )
        mlflow.log_metrics({"best_iteration": booster.best_iteration})

        # registered_model_nameを指定しないので、Unity Catalogには登録しない
        model_info = mlflow.pyfunc.log_model(
            name="demand_model",
            python_model=DemandModel(booster=best_booster),
            code_paths=[code_path],
            input_example=pdfs["valid"][MODEL_INPUT_COLUMNS].head(5),
        )

        # 記録したモデルを読み直して予測し、記録したものと評価したものをそろえる
        loaded = mlflow.pyfunc.load_model(model_info.model_uri)
        predictions = {
            period: pdfs[period].assign(
                prediction=np.asarray(loaded.predict(pdfs[period][MODEL_INPUT_COLUMNS])).reshape(-1)
            )
            for period in METRIC_PREFIXES
        }
        evaluate_and_log(predictions, datasets, model_id=model_info.model_id)
        return run.info.run_id


def run_xgb_autolog(pdfs: dict[str, pd.DataFrame], tags: dict[str, str]) -> str:
    """reg:squarederrorの学習を、自動ログだけで記録する"""
    mlflow.xgboost.autolog(
        log_input_examples=True,
        log_model_signatures=True,
        log_models=True,
        log_datasets=True,
    )
    run_tags = {**tags, "model_type": "xgboost", "objective": "reg:squarederror", "logging": "autolog"}
    try:
        with mlflow.start_run(run_name="xgb-squarederror-autolog", tags=run_tags) as run:
            train_xgb(pdfs["train"], pdfs["valid"], "reg:squarederror")
            return run.info.run_id
    finally:
        # 以降の手動ログのrunに混ざらないよう止める
        mlflow.xgboost.autolog(disable=True)


# ---- 12日目: サービングで使うモデルの学習データ ----
from taxi_demand.features import TARGET_HOUR_COL  # noqa: E402

# サービング時に内側のモデルへ渡らない列
SERVING_EXCLUDE_COLUMNS = ["zone_id", "pickup_hour"]


def make_serving_training_set(fe: FeatureEngineeringClient, spark: SparkSession, features: list[Feature], period: str):
    """サービングで使うモデルの学習データ。pickup_hourの値をtarget_hourに複製し、RequestSourceの特徴量で渡す。"""
    start, end = PERIODS[period]
    labeled = build_labeled_df(spark, start, end).withColumn(TARGET_HOUR_COL, F.col("pickup_hour"))
    return fe.create_training_set(
        df=labeled,
        features=features,
        label=LABEL_COL,
        exclude_columns=SERVING_EXCLUDE_COLUMNS,
    )
