# Databricks notebook source
import json
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
for name in ["champion_version", "challenger_version", "job_run_id", "fail_task"]:
    dbutils.widgets.text(name, "")
arg = dbutils.widgets.get

# COMMAND ----------

import mlflow
from mlflow import MlflowClient

from taxi_demand.retrain import MODEL_NAME, maybe_fail

maybe_fail("promote", arg("fail_task"))
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

expected, new = int(arg("champion_version")), int(arg("challenger_version"))
current = int(client.get_model_version_by_alias(MODEL_NAME, "champion").version)
if current != expected:
    raise RuntimeError(f"評価のあとにchampionが{expected}から{current}に変わっているので昇格しない")

client.set_registered_model_alias(MODEL_NAME, "champion", new)
client.set_model_version_tag(MODEL_NAME, str(new), "promoted_by_job_run", arg("job_run_id"))
client.set_model_version_tag(MODEL_NAME, str(new), "previous_champion_version", str(current))
dbutils.jobs.taskValues.set(key="champion_version", value=new)
dbutils.jobs.taskValues.set(key="previous_champion_version", value=current)
values = {"champion_version": new, "previous_champion_version": current}
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
