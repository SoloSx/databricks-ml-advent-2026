# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

from taxi_demand.data import LABEL_COL, build_labeled_df
from taxi_demand.evaluate import evaluate
from taxi_demand.features import get_registered_features
from taxi_demand.inference_log import raw_model
from taxi_demand.train import PERIODS, make_training_set

dbutils.widgets.text("torch_run_ids", "")  # 1xA10と1xH100のrun IDをカンマ区切りで
RUN_IDS = [r.strip() for r in dbutils.widgets.get("torch_run_ids").split(",") if r.strip()]
N_TEST = 263 * 744  # 期待値: 263ゾーン×744時間
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
fe = FeatureEngineeringClient()
spark.conf.set("spark.sql.session.timeZone", "UTC")


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    """結合のキーの型をそろえる(Sparkとparquetで時刻の精度が違うことがあるため)。"""
    return df.assign(zone_id=df["zone_id"].astype("int64"),
                     pickup_hour=pd.to_datetime(df["pickup_hour"]).astype("datetime64[ns]"))


test_fv = normalize_keys(make_training_set(fe, spark, get_registered_features(fe), "test").load_df().toPandas())
# 14日目の再学習で、championは2025-05まで学習したバージョンになった。テスト期間(2025-05)を学習に
# 使っていない、12日目のバージョン(学習は2025-01〜03、target_hourを受け取る)と比べる
dbutils.widgets.text("xgb_version", "3")
xgb_mv = client.get_model_version("advent2026.ml.demand_xgb", dbutils.widgets.get("xgb_version"))
keys = (build_labeled_df(spark, *PERIODS["test"])
        .select("zone_id", "pickup_hour")
        .withColumn("target_hour", F.col("pickup_hour")))
# fe.score_batchは対話のサーバーレスのノートブックでSparkのセッションを止めたので(13日目、15日目)、
# create_training_setで特徴量を結合し、登録したモデルの中の内側のモデルで予測する
xgb_pdf = fe.create_training_set(df=keys, features=get_registered_features(fe), label=None).load_df().toPandas()
xgb_model = raw_model(int(xgb_mv.version))
xgb_schema = xgb_model.metadata.get_input_schema()
xgb_pdf["pred_xgb"] = xgb_model.predict(xgb_pdf[xgb_schema.input_names()] if xgb_schema else xgb_pdf)
scored = normalize_keys(xgb_pdf[["zone_id", "pickup_hour", "pred_xgb"]])
all_ = test_fv[["zone_id", "pickup_hour", LABEL_COL, "pickups_same_hour_1w"]].merge(
    scored, on=["zone_id", "pickup_hour"], how="inner", validate="one_to_one")
models = {"baseline_same_hour_1w": "pickups_same_hour_1w", f"xgb_v{xgb_mv.version}": "pred_xgb"}

for run_id in RUN_IDS:
    label = client.get_run(run_id).data.tags["accelerator"]
    pred = normalize_keys(pd.read_parquet(f"/Volumes/advent2026/ml/artifacts/demand_torch/{run_id}/test_predictions.parquet"))
    all_ = all_.merge(pred.rename(columns={"label": f"label_{label}", "prediction": f"pred_{label}"}),
                      on=["zone_id", "pickup_hour"], how="inner", validate="one_to_one")
    assert np.allclose(all_[LABEL_COL], all_[f"label_{label}"]), f"{label}のラベルが1日目の学習データと一致しない"
    models[f"torch_demandnet_{label}"] = f"pred_{label}"

assert len(all_) == N_TEST, len(all_)
table = pd.DataFrame([{"model": name, **evaluate(all_[LABEL_COL], all_[col])} for name, col in models.items()])
display(table)
for run_id in RUN_IDS:  # GPUの学習のrunに、比較の結果を足す
    with mlflow.start_run(run_id=run_id):
        mlflow.log_table(table, artifact_file="eval/test_comparison.json")
