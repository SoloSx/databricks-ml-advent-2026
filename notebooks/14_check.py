# Databricks notebook source
import sys

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

import mlflow
from mlflow import MlflowClient

from taxi_demand.retrain import MODEL_NAME, PREDICTIONS_TABLE

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()


def aliases() -> dict[str, str]:
    return {a: client.get_model_version_by_alias(MODEL_NAME, a).version for a in ["champion", "challenger"]}


print(aliases())
display(spark.sql(f"""
    SELECT job_run_id, model_version, count(*) AS n_rows, min(pickup_hour) AS first_hour,
           max(pickup_hour) AS last_hour
    FROM {PREDICTIONS_TABLE}
    GROUP BY ALL
    ORDER BY first_hour
"""))
display(spark.sql(f"SELECT count(*) - count(DISTINCT zone_id, pickup_hour) AS n_duplicate_keys FROM {PREDICTIONS_TABLE}"))

# COMMAND ----------

client.set_registered_model_alias(MODEL_NAME, "champion", "<検証1の後のchampionのバージョン>")
print(aliases())
