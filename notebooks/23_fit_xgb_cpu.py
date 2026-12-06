# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------

import time

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient

from taxi_demand.data import LABEL_COL
from taxi_demand.evaluate import evaluate
from taxi_demand.features import get_registered_features
from taxi_demand.model import DemandModel
from taxi_demand.train import make_training_set

spark.conf.set("spark.sql.session.timeZone", "UTC")
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
fe = FeatureEngineeringClient()

champion = client.get_model_version_by_alias("advent2026.ml.demand_xgb", "champion")
logged = client.get_run(champion.run_id).data.params
# TODO(確認): championのrunに記録したパラメータ名(3日目と12日目はXGBRegressorの引数名で記録した想定)
XGB_KEYS = ["objective", "n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree",
            "min_child_weight", "tree_method", "random_state", "tweedie_variance_power"]


def _cast(value: str):
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            pass
    return value


params = {k: _cast(logged[k]) for k in XGB_KEYS if k in logged}
features = get_registered_features(fe)
train_pdf = make_training_set(fe, spark, features, "train").load_df().toPandas()
test_pdf = make_training_set(fe, spark, features, "test").load_df().toPandas()

t0 = time.perf_counter()
model = DemandModel(xgb_params=params).fit(train_pdf, label_col=LABEL_COL)
train_seconds = time.perf_counter() - t0
print(champion.version, params, len(train_pdf), f"train={train_seconds:.1f}s",
      evaluate(test_pdf[LABEL_COL], model.predict(None, test_pdf)))
