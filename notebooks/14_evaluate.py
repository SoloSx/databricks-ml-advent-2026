# Databricks notebook source
import json
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")
for name, default in {"as_of": "", "eval_hours": "168", "min_mae_improvement": "0",
                      "challenger_version": "", "train_run_id": "", "fail_task": ""}.items():
    dbutils.widgets.text(name, default)
arg = dbutils.widgets.get

# COMMAND ----------

from datetime import timedelta

import mlflow
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient

from taxi_demand.data import LABEL_COL, build_labeled_df
from taxi_demand.evaluate import evaluate
from taxi_demand.retrain import MODEL_NAME, fmt_hour, maybe_fail, parse_hour, score_version

maybe_fail("evaluate", arg("fail_task"))
as_of = parse_hour(arg("as_of"), "as_of")
eval_start = as_of - timedelta(hours=int(arg("eval_hours")))
mlflow.set_registry_uri("databricks-uc")
fe, client = FeatureEngineeringClient(), MlflowClient()
versions = {
    "champion": int(client.get_model_version_by_alias(MODEL_NAME, "champion").version),
    "challenger": int(arg("challenger_version")),
}
labeled = build_labeled_df(spark, fmt_hour(eval_start), fmt_hour(as_of))
keys = labeled.select("zone_id", "pickup_hour")

results = {}
for role, version in versions.items():
    pdf = score_version(fe, version, keys).join(labeled, ["zone_id", "pickup_hour"]).toPandas()
    results[role] = {"version": version, "rows": len(pdf), **evaluate(pdf[LABEL_COL], pdf["prediction"])}
display(pd.DataFrame(results).T)

is_better = (
    versions["champion"] != versions["challenger"]
    and results["challenger"]["mae"] < results["champion"]["mae"] - float(arg("min_mae_improvement"))
)
client.log_metric(arg("train_run_id"), "recent_mae", results["challenger"]["mae"])
client.log_metric(arg("train_run_id"), "recent_champion_mae", results["champion"]["mae"])

values = {
    "as_of": fmt_hour(as_of),  # batch_predictへ引き継ぐ
    "is_better": is_better,  # 条件タスクでは"true"か"false"として比べられる
    "champion_version": versions["champion"],
    "challenger_version": versions["challenger"],
    "champion_mae": results["champion"]["mae"],
    "challenger_mae": results["challenger"]["mae"],
}
for key, value in values.items():
    dbutils.jobs.taskValues.set(key=key, value=value)
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
