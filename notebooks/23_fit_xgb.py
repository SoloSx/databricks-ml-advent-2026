# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------

import time

import mlflow
import xgboost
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

# 14日目の再学習で、championは2025-05まで学習したバージョンになった。
# 学習期間が1日目と同じ12日目のバージョン3のrunに記録した、XGBRegressorの引数を使う
dbutils.widgets.text("xgb_version", "3")
xgb_mv = client.get_model_version("advent2026.ml.demand_xgb", dbutils.widgets.get("xgb_version"))
logged = client.get_run(xgb_mv.run_id).data.params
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
print(xgb_mv.version, xgboost.__version__, params, len(train_pdf), f"train={train_seconds:.1f}s",
      evaluate(test_pdf[LABEL_COL], model.predict(None, test_pdf)))
