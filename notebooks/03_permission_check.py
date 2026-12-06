# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient

mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()
client = MlflowClient()

MODEL_NAME = "advent2026.ml.demand_xgb"
CHAMPION_URI = f"models:/{MODEL_NAME}@champion"

# 所有者のノートブックから、challengerのバージョン番号を受け取る
dbutils.widgets.text("challenger_version", "")
CHALLENGER_VERSION = dbutils.widgets.get("challenger_version")

keys = spark.sql(
    """
    SELECT CAST(z AS INT) AS zone_id, h AS pickup_hour
    FROM VALUES (132), (161), (237) AS zones(z)
    CROSS JOIN (
      SELECT explode(sequence(
        TIMESTAMP'2025-05-01 00:00:00', TIMESTAMP'2025-05-01 23:00:00', INTERVAL 1 HOUR
      )) AS h
    )
    """
)


def champion_version() -> str:
    return client.get_model_version_by_alias(MODEL_NAME, "champion").version


def set_and_delete_tag() -> str:
    version = champion_version()
    client.set_model_version_tag(MODEL_NAME, version, "permission_check", "reader")
    client.delete_model_version_tag(MODEL_NAME, version, "permission_check")
    return version


checks = {
    "list_models_in_schema": lambda: [m.name for m in WorkspaceClient().registered_models.list(catalog_name="advent2026", schema_name="ml")],
    "get_registered_model": lambda: dict(client.get_registered_model(MODEL_NAME).aliases),
    "get_model_version_by_alias": champion_version,
    "pyfunc.load_model(@champion)": lambda: mlflow.pyfunc.load_model(CHAMPION_URI).metadata.run_id,
    "score_batch": lambda: fe.score_batch(
        model_uri=f"models:/{MODEL_NAME}/{champion_version()}", df=keys
    ).count(),
    "set_registered_model_alias": lambda: client.set_registered_model_alias(
        MODEL_NAME, "challenger", CHALLENGER_VERSION
    ),
    "set_model_version_tag": set_and_delete_tag,
}

results = {}
for name, check in checks.items():
    try:
        results[name] = f"OK: {check()}"
    except Exception as e:
        message = str(e).splitlines()[0] if str(e) else ""
        results[name] = f"NG: {type(e).__name__}: {message[:200]}"
    print(name, results[name])

# 所有者のノートブックがjobs.get_run_outputで読む
dbutils.notebook.exit(json.dumps(results, ensure_ascii=False))
