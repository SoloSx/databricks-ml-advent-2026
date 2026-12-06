# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
from importlib.metadata import version

import mlflow
from databricks.sdk import WorkspaceClient

# リポジトリを置いたワークスペースのパス。サーバーレスでは作業ディレクトリが保証されないので絶対パスにする
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")

EXPERIMENT_PATH = "/Shared/advent2026/demand-forecast"
COMMON_TAGS = {"project": "advent2026", "day": "02"}

# 実験を置くフォルダを作る(必要な親フォルダもまとめて作られる)
WorkspaceClient().workspace.mkdirs("/Shared/advent2026")

# 実験をこのノートブックの記録先にする
experiment = mlflow.set_experiment(EXPERIMENT_PATH)
mlflow.set_experiment_tags({"project": "advent2026"})
print(experiment.experiment_id, experiment.artifact_location)

# 手動ログのrunに自動ログの記録が混ざらないよう、すべての自動ログを止めておく
mlflow.autolog(disable=True)


# COMMAND ----------

# 検証環境のバージョン
from importlib.metadata import PackageNotFoundError

for pkg in ["mlflow", "mlflow-skinny", "databricks-feature-engineering", "xgboost", "databricks-sdk"]:
    try:
        print(pkg, version(pkg))
    except PackageNotFoundError:
        print(pkg, "-")
print("python", sys.version.split()[0])

# COMMAND ----------

from taxi_demand.train import build_training_df, split_pandas, split_spark, to_model_frame

training_df = build_training_df(spark)
sdfs = split_spark(training_df)
pdfs = split_pandas(to_model_frame(training_df))
for period, pdf in pdfs.items():
    print(period, len(pdf), pdf["pickup_hour"].min(), pdf["pickup_hour"].max())

# COMMAND ----------

from taxi_demand.train import OBJECTIVES, run_baseline, run_xgb_manual

# DemandModelと一緒に記録するコードのフォルダ
CODE_PATH = f"{REPO_ROOT}/src/taxi_demand"

run_ids = {"baseline": run_baseline(sdfs, pdfs, COMMON_TAGS)}
for objective in OBJECTIVES:
    run_ids[objective] = run_xgb_manual(sdfs, pdfs, objective, COMMON_TAGS, CODE_PATH)
run_ids

# COMMAND ----------

from taxi_demand.train import run_xgb_autolog

run_ids["autolog"] = run_xgb_autolog(pdfs, COMMON_TAGS)
run_ids

# COMMAND ----------

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_PATH],
    filter_string="tags.day = '02' AND tags.logging = 'manual'",
    order_by=["metrics.val_mae ASC"],
)
columns = [
    "run_id",
    "tags.mlflow.runName",
    "params.objective",
    "metrics.best_iteration",
    "metrics.val_mae",
    "metrics.val_rmse",
    "metrics.val_wape",
    "metrics.test_mae",
    "metrics.test_rmse",
    "metrics.test_wape",
]
display(runs[columns])

# COMMAND ----------

import mlflow.models
from mlflow import MlflowClient

client = MlflowClient()


def list_artifacts_recursive(run_id: str, path: str | None = None) -> list[str]:
    paths = []
    for info in client.list_artifacts(run_id, path):
        if info.is_dir:
            paths.extend(list_artifacts_recursive(run_id, info.path))
        else:
            paths.append(info.path)
    return paths


def recorded_items(run_id: str) -> dict:
    run = client.get_run(run_id)
    # filter_stringで絞り込める属性にsource_run_idは挙がっていないので、取り出してから属性で絞り込む
    logged_models = [
        model
        for model in mlflow.search_logged_models(
            experiment_ids=[run.info.experiment_id],
            output_format="list",
        )
        if model.source_run_id == run_id
    ]
    models = []
    for model in logged_models:
        info = mlflow.models.get_model_info(f"models:/{model.model_id}")
        models.append(
            {
                "name": model.name,
                "model_id": model.model_id,
                "signature": str(info.signature),
                "input_example": info.saved_input_example_info,
            }
        )
    return {
        "params": dict(sorted(run.data.params.items())),
        # 指標ごとに、記録されたステップの数
        "metric_steps": {key: len(client.get_metric_history(run_id, key)) for key in sorted(run.data.metrics)},
        "tags": {k: v for k, v in sorted(run.data.tags.items()) if not k.startswith("mlflow.")},
        "artifacts": list_artifacts_recursive(run_id),
        "datasets": [
            {
                "name": d.dataset.name,
                "source_type": d.dataset.source_type,
                "input_tags": {t.key: t.value for t in d.tags},
            }
            for d in run.inputs.dataset_inputs
        ],
        "logged_models": models,
    }

# COMMAND ----------

import json

print(json.dumps(recorded_items(run_ids["autolog"]), indent=2, ensure_ascii=False, default=str))

# COMMAND ----------

print(json.dumps(recorded_items(run_ids["reg:squarederror"]), indent=2, ensure_ascii=False, default=str))

# COMMAND ----------

from pyspark.sql import functions as F

best_run_id = runs.iloc[0]["run_id"]
best_run = mlflow.get_run(best_run_id)
for dataset_input in best_run.inputs.dataset_inputs:
    dataset = dataset_input.dataset
    input_tags = {tag.key: tag.value for tag in dataset_input.tags}
    source = mlflow.data.get_source(dataset_input)
    print(dataset.name, input_tags.get("mlflow.data.context"))
    print("  source_type:", dataset.source_type)
    print("  digest     :", dataset.digest)
    print("  profile    :", dataset.profile)
    print("  source     :", source.to_dict())

display(
    spark.sql("DESCRIBE HISTORY advent2026.features.zone_hourly_demand")
    .select("version", "timestamp", "operation")
    .orderBy(F.desc("version"))
    .limit(5)
)

# COMMAND ----------

# サーバーレスではversionを省略するとバージョンが記録されないので、DESCRIBE HISTORYの最新を明示して作り直す
import mlflow
from pyspark.sql import functions as F

SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
latest_version = (
    spark.sql(f"DESCRIBE HISTORY {SOURCE_TABLE}").agg(F.max("version")).first()[0]
)
dataset = mlflow.data.from_spark(
    spark.table(SOURCE_TABLE),
    table_name=SOURCE_TABLE,
    version=latest_version,
    name="zone_hourly_demand",
)
print(latest_version, dataset.source.to_dict())

# COMMAND ----------

# 最良のrunの、検証期間の絶対誤差の合計が大きい5ゾーン(ゾーン名を付ける)
best = mlflow.search_runs(
    experiment_names=["/Shared/advent2026/demand-forecast"],
    filter_string="tags.day = '02' AND tags.logging = 'manual'",
    order_by=["metrics.val_mae ASC"],
    max_results=1,
).iloc[0]
zone_err = mlflow.load_table("eval/zone_errors_valid.json", run_ids=[best["run_id"]])
zones = spark.table("advent2026.raw.taxi_zones").toPandas()
top5 = zone_err.head(5).merge(zones, left_on="zone_id", right_on="LocationID", how="left")
print(best["tags.mlflow.runName"])
print(top5[["zone_id", "Zone", "actual_sum", "abs_error_sum", "mae", "wape"]].to_string())
