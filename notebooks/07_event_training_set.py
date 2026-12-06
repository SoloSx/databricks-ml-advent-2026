# Databricks notebook source
# サーバーレスのコンピュートで実行する

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from databricks.feature_engineering import FeatureEngineeringClient

DEMAND = ["pickups_1h", "pickups_avg_24h", "pickups_avg_168h", "pickups_same_hour_1w"]
EVENTS = ["events_in_zone", "events_in_borough"]
OBJECTIVE = "count:poisson"  # 2日目で検証期間のMAEが最も小さかった目的関数

fe = FeatureEngineeringClient()
features = [fe.get_feature(full_name=f"advent2026.features.{name}") for name in DEMAND]

# ビューを読むと、その時点で外部カタログを通してRDSに問い合わせる
# ラベルの列名は特徴量のソースのテーブルにない名前にするため、pickup_countをlabelに変える
labels = (spark.table("advent2026.features.zone_hourly_events")
          .where("pickup_hour < TIMESTAMP '2025-05-01 00:00:00'")
          .withColumnRenamed("pickup_count", "label"))
training_set = fe.create_training_set(df=labels, features=features, label="label", exclude_columns=["borough"])
pdf = training_set.load_df().toPandas()
print(pdf.shape, pdf.columns.tolist())

# COMMAND ----------

pdf["hour"] = pdf["pickup_hour"].dt.hour
pdf["dayofweek"] = pdf["pickup_hour"].dt.dayofweek
pdf["is_weekend"] = (pdf["dayofweek"] >= 5).astype(int)
base = ["zone_id", "hour", "dayofweek", "is_weekend"] + DEMAND
train = pdf[pdf["pickup_hour"] < pd.Timestamp("2025-04-01")]
valid = pdf[pdf["pickup_hour"] >= pd.Timestamp("2025-04-01")]

mlflow.set_experiment("/Shared/advent2026/demand-forecast")
results = {}
for run_name, cols in {"day07_base": base, "day07_events": base + EVENTS}.items():
    with mlflow.start_run(run_name=run_name, tags={"project": "advent2026", "day": "07"}):
        model = xgb.XGBRegressor(objective=OBJECTIVE, n_estimators=1000, learning_rate=0.05, max_depth=8,
                                 early_stopping_rounds=50, eval_metric="mae", random_state=42)
        model.fit(train[cols], train["label"], eval_set=[(valid[cols], valid["label"])], verbose=False)
        y, p = valid["label"].to_numpy(), model.predict(valid[cols])
        err = np.abs(y - p)
        metrics = {"val_mae": err.mean(), "val_rmse": np.sqrt(((y - p) ** 2).mean()), "val_wape": err.sum() / y.sum()}
        mlflow.log_params({"objective": OBJECTIVE, "features": ",".join(cols), "best_iteration": model.best_iteration})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        results[run_name] = metrics

display(pd.DataFrame(results).T)
