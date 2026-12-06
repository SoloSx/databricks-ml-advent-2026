# Databricks notebook source
import json
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")
for name, default in {"as_of": "", "train_start": "2025-01-08 00:00:00", "eval_hours": "168",
                      "trigger_type": "", "job_run_id": "", "fail_task": ""}.items():
    dbutils.widgets.text(name, default)
arg = dbutils.widgets.get

# COMMAND ----------

from datetime import timedelta
from importlib.metadata import version as pkg_version

import mlflow
import xgboost
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient

from pyspark.sql import functions as F

from taxi_demand.data import LABEL_COL, build_labeled_df
from taxi_demand.features import TARGET_HOUR_COL, get_or_register_target_hour, get_registered_features
from taxi_demand.model import DemandModel
from taxi_demand.train import SERVING_EXCLUDE_COLUMNS
from taxi_demand.retrain import (
    EXPERIMENT_NAME, MODEL_NAME, find_version_by_run, fmt_hour, maybe_fail, parse_hour, xgb_params_from_logged,
)

maybe_fail("train", arg("fail_task"))
print({n: pkg_version(n) for n in ["databricks-feature-engineering", "mlflow", "xgboost"]}, sys.version)
as_of = parse_hour(arg("as_of"), "as_of")
train_start = parse_hour(arg("train_start"), "train_start")
train_end = as_of - timedelta(hours=int(arg("eval_hours")))  # ここからas_ofまでは評価に使う
if train_end <= train_start:
    raise ValueError(f"学習の終わり({train_end})が学習の開始({train_start})以前になっている")

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)
fe, client = FeatureEngineeringClient(), MlflowClient()
champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
champion_params = client.get_run(champion.run_id).data.params
params = xgb_params_from_logged(champion_params)
# 12日目のchampionは、予測する時刻をRequestSourceの特徴量target_hourで受け取る。championと同じ入力の形で学習する
time_col = champion_params.get("time_col", "pickup_hour")
labeled = build_labeled_df(spark, fmt_hour(train_start), fmt_hour(train_end))
features, exclude_columns = get_registered_features(fe), []
if time_col == TARGET_HOUR_COL:
    labeled = labeled.withColumn(TARGET_HOUR_COL, F.col("pickup_hour"))
    features = features + [get_or_register_target_hour(fe)]
    exclude_columns = SERVING_EXCLUDE_COLUMNS
training_set = fe.create_training_set(
    df=labeled, features=features, label=LABEL_COL, exclude_columns=exclude_columns,
)

# COMMAND ----------

with mlflow.start_run(run_name=f"retrain-{as_of:%Y%m%d%H}") as run:
    mlflow.set_tags({"project": "advent2026", "day": "14", "job_run_id": arg("job_run_id"),
                     "trigger_type": arg("trigger_type"), "base_champion_version": champion.version})
    mlflow.log_params({**params, "time_col": time_col,
                       "train_start": fmt_hour(train_start), "train_end": fmt_hour(train_end)})
    train_pdf = training_set.load_df().toPandas()
    model = DemandModel(xgb_params=params, time_col=time_col).fit(train_pdf, label_col=LABEL_COL)
    fe.log_model(
        model=model,
        artifact_path="demand_model",
        flavor=mlflow.pyfunc,
        training_set=training_set,
        registered_model_name=MODEL_NAME,
        infer_input_example=True,
        extra_pip_requirements=[f"xgboost=={xgboost.__version__}"],
        code_paths=[f"{REPO_ROOT}/src/taxi_demand"],  # 3日目と同じく、**kwargsでmlflow.pyfunc.save_modelに渡る
    )
    mlflow.log_metric("train_rows", len(train_pdf))

version = find_version_by_run(client, run.info.run_id).version
client.set_registered_model_alias(MODEL_NAME, "challenger", version)
client.set_model_version_tag(MODEL_NAME, version, "job_run_id", arg("job_run_id"))
client.set_model_version_tag(MODEL_NAME, version, "time_col", time_col)
dbutils.jobs.taskValues.set(key="challenger_version", value=int(version))
dbutils.jobs.taskValues.set(key="train_run_id", value=run.info.run_id)
dbutils.jobs.taskValues.set(key="as_of", value=fmt_hour(as_of))  # 後続のタスクへ引き継ぐ
values = {"champion_version": int(champion.version), "challenger_version": int(version), "train_run_id": run.info.run_id,
          "as_of": fmt_hour(as_of), "params": params, "time_col": time_col, "train_rows": len(train_pdf)}
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
