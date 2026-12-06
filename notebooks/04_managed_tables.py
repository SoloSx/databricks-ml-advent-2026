# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import datetime as dt
import sys
from importlib.metadata import version as pkg_version

import mlflow
import pandas as pd
import xgboost as xgb
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

# リポジトリを置いたワークスペースのパス(1日目と同じ)。サーバーレスでは作業ディレクトリが保証されないので絶対パスにする
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")

from taxi_demand.data import LABEL_COL  # noqa: E402
from taxi_demand.evaluate import evaluate  # noqa: E402
from taxi_demand.features import get_registered_features  # noqa: E402
from taxi_demand.model import add_time_features  # noqa: E402
from taxi_demand.train import PERIODS  # noqa: E402
from taxi_demand.versioning import (  # noqa: E402
    changed_rows,
    count_differences,
    current_version,
    find_table_version_in_run,
    fingerprint,
    log_table_version,
    my_last_version,
    read_version,
    version_at,
)

TABLE = "advent2026.features.zone_hourly_demand"
MODEL_NAME = "advent2026.ml.demand_xgb"
EXPERIMENT = "/Shared/advent2026/demand-forecast"

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
fe = FeatureEngineeringClient()
client = MlflowClient()

print("python", sys.version.split()[0])
print("spark", spark.version)
for pkg in ["mlflow", "xgboost", "databricks-feature-engineering"]:
    print(pkg, pkg_version(pkg))

# COMMAND ----------

display(
    spark.sql(f"DESCRIBE TABLE EXTENDED {TABLE}").where(
        F.col("col_name").isin("Type", "Provider", "Location", "Predictive Optimization")
    )
)

display(
    spark.sql(f"DESCRIBE DETAIL {TABLE}").select(
        "format", "numFiles", "sizeInBytes", "properties", "tableFeatures"
    )
)

display(
    spark.sql(f"DESCRIBE HISTORY {TABLE}").select(
        "version", "timestamp", "operation", "operationParameters", "operationMetrics"
    )
)

# COMMAND ----------

mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
champion_run = mlflow.get_run(mv.run_id)
print("model version:", mv.version, "run_id:", mv.run_id)

# runに記録された入力をすべて表示する
for dataset_input in champion_run.inputs.dataset_inputs:
    d = dataset_input.dataset
    print(d.name, d.source_type, d.source)

recorded = find_table_version_in_run(mv.run_id, TABLE)
started = dt.datetime.fromtimestamp(champion_run.info.start_time / 1000, tz=dt.timezone.utc)
estimated = version_at(spark, TABLE, started)
print("runに記録されたバージョン:", recorded)
print("runの開始時刻:", started, "その時点のバージョン:", estimated)

v_n = recorded if recorded is not None else estimated
assert v_n is not None, "championの学習に使ったバージョンを特定できない"
v_now = current_version(spark, TABLE)
print("バージョンN:", v_n, "現在:", v_now)
print("Nと現在の差:", count_differences(spark, TABLE, v_n, v_now))

# COMMAND ----------

display(spark.sql(f"SHOW TBLPROPERTIES {TABLE}"))

v_before = current_version(spark, TABLE)
try:
    display(
        spark.sql(
            f"SELECT _change_type, count(*) AS n "
            f"FROM table_changes('{TABLE}', {v_before}) GROUP BY _change_type"
        )
    )
except Exception as e:  # 読めない場合はエラーの種類と冒頭を残す
    print(type(e).__name__, str(e)[:500])

# COMMAND ----------

spark.sql(f"""
ALTER TABLE {TABLE} SET TBLPROPERTIES (
  'delta.logRetentionDuration' = 'interval 45 days',
  'delta.deletedFileRetentionDuration' = 'interval 30 days',
  'delta.enableChangeDataFeed' = 'true'
)
""")
v_m = my_last_version(spark, TABLE, "SET TBLPROPERTIES", after=v_before)
print("バージョンM:", v_m)
display(spark.sql(f"SHOW TBLPROPERTIES {TABLE}"))

# プロパティを変えただけなので、NとMのデータは同じはず(期待値は両方0)
print("NとMの差:", count_differences(spark, TABLE, v_n, v_m))

# COMMAND ----------

KEYS = ["zone_id", "pickup_hour"]
TRAIN_START, VALID_START = PERIODS["train"][0], PERIODS["valid"][0]
VALID_END = PERIODS["valid"][1]

# championと同じ目的関数。同じデータから同じモデルができるかを見るため、行と列の抽出はせず、シードとスレッド数を固定する
XGB_PARAMS = {
    "objective": "count:poisson",
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 4,
}


def build_training_df(version: int):
    """指定したバージョンのラベルに、Feature Viewsの特徴量を結合する。"""
    labels = (
        read_version(spark, TABLE, version)
        .where((F.col("pickup_hour") >= TRAIN_START) & (F.col("pickup_hour") < VALID_END))
        .select(*KEYS, F.col("pickup_count").alias(LABEL_COL))
    )
    training_set = fe.create_training_set(
        df=labels, features=get_registered_features(fe), label=LABEL_COL
    )
    return training_set.load_df()


def train_and_log(run_name: str) -> dict:
    """現在のバージョンで学習データを作って学習し、バージョンと指標をrunに記録する。"""
    version = current_version(spark, TABLE)
    sdf = build_training_df(version)
    fp = fingerprint(sdf)

    pdf = add_time_features(sdf.orderBy(*KEYS).toPandas())
    feature_cols = sorted(c for c in pdf.columns if c not in (*KEYS, LABEL_COL))
    pdf[feature_cols] = pdf[feature_cols].astype("float64").round(6)
    is_valid = pdf["pickup_hour"] >= pd.Timestamp(VALID_START)
    train, valid = pdf[~is_valid], pdf[is_valid]

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"project": "advent2026", "day": "04"})
        log_table_version(TABLE, version, context="training", targets="pickup_count")
        mlflow.set_tags(
            {"training_set_rows": str(fp["rows"]), "training_set_checksum": fp["checksum"]}
        )
        mlflow.log_params(XGB_PARAMS)
        mlflow.log_param("feature_columns", ",".join(feature_cols))

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(train[feature_cols], train[LABEL_COL])
        metrics = evaluate(valid[LABEL_COL].to_numpy(), model.predict(valid[feature_cols]))
        mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items()})

    return {"run_name": run_name, "run_id": run.info.run_id, "version": version, **fp, **metrics}

# COMMAND ----------

results = [
    train_and_log("day04-before-update-1"),
    train_and_log("day04-before-update-2"),
]
display(pd.DataFrame(results))

# COMMAND ----------

spark.sql(f"""
UPDATE {TABLE}
SET pickup_count = 0
WHERE pickup_hour >= '2025-03-24'
  AND pickup_hour < '2025-04-07'
  AND pickup_count > 0
""")
v_u = my_last_version(spark, TABLE, "UPDATE", after=v_m)
print("バージョンU:", v_u)

results.append(train_and_log("day04-after-bad-update"))
display(pd.DataFrame(results))

# COMMAND ----------

display(
    spark.sql(f"DESCRIBE HISTORY {TABLE} LIMIT 3").select(
        "version", "timestamp", "operation", "operationParameters", "operationMetrics"
    )
)

# COMMAND ----------

diff = changed_rows(spark, TABLE, v_m, v_u)
display(
    diff.groupBy(F.to_date("pickup_hour").alias("date"))
    .agg(
        F.count("*").alias("changed_rows"),
        F.sum("pickup_count_old").alias("old_total"),
        F.sum("pickup_count_new").alias("new_total"),
    )
    .orderBy("date")
)

display(spark.sql(f"""
SELECT 'M' AS version, count(*) AS row_count, sum(pickup_count) AS total FROM {TABLE}@v{v_m}
UNION ALL
SELECT 'U', count(*), sum(pickup_count) FROM {TABLE}@v{v_u}
"""))

# COMMAND ----------

display(spark.sql(f"""
SELECT _commit_version, _change_type, count(*) AS n
FROM table_changes('{TABLE}', {v_u}, {v_u})
GROUP BY _commit_version, _change_type
ORDER BY _change_type
"""))

changes = (
    spark.read.option("readChangeFeed", "true")
    .option("startingVersion", v_u)
    .option("endingVersion", v_u)
    .table(TABLE)
)
display(
    changes.where(
        (F.col("zone_id") == 161) & (F.col("pickup_hour") == "2025-03-28 18:00:00")
    ).orderBy("_change_type")
)

# COMMAND ----------

display(spark.sql(f"RESTORE TABLE {TABLE} TO VERSION AS OF {v_m}"))
v_r = my_last_version(spark, TABLE, "RESTORE", after=v_u)
print("バージョンR:", v_r)

# 期待値はどちらも両方0
print("MとRの差:", count_differences(spark, TABLE, v_m, v_r))
print("NとRの差:", count_differences(spark, TABLE, v_n, v_r))

# 戻した後もMで設定したプロパティが残っているか
display(spark.sql(f"SHOW TBLPROPERTIES {TABLE}"))

# UPDATEとRESTOREのコミットがCDFでどう見えるか
display(spark.sql(f"""
SELECT _commit_version, _change_type, count(*) AS n
FROM table_changes('{TABLE}', {v_u}, {v_r})
GROUP BY _commit_version, _change_type
ORDER BY _commit_version, _change_type
"""))

# COMMAND ----------

results.append(train_and_log("day04-after-restore"))
display(pd.DataFrame(results))

# COMMAND ----------

hist = spark.sql(f"DESCRIBE HISTORY {TABLE}")
oldest = hist.agg(F.min("version").alias("version"), F.min("timestamp").alias("ts")).first()
print("最も古いバージョン:", oldest["version"], oldest["ts"])
print("そのバージョンの行数:", read_version(spark, TABLE, oldest["version"]).count())

before_created = oldest["ts"] - dt.timedelta(days=1)
try:
    (
        spark.read.option("timestampAsOf", before_created.strftime("%Y-%m-%d %H:%M:%S"))
        .table(TABLE)
        .count()
    )
except Exception as e:
    print(type(e).__name__, str(e)[:500])
