# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
from importlib.metadata import version as pkg_version

import mlflow
import numpy as np
import pandas as pd
import xgboost
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# リポジトリを置いたワークスペースのパス。サーバーレスでは作業ディレクトリが保証されないので絶対パスにする
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
SRC_DIR = f"{REPO_ROOT}/src"
sys.path.append(SRC_DIR)
spark.conf.set("spark.sql.session.timeZone", "UTC")

from taxi_demand.data import LABEL_COL, build_labeled_df
from taxi_demand.evaluate import evaluate
from taxi_demand.features import FEATURE_NAMES, get_registered_features
from taxi_demand.model import DemandModel
from taxi_demand.train import PERIODS, make_training_set

for pkg in ["databricks-feature-engineering", "mlflow", "xgboost", "databricks-sdk"]:
    print(pkg, pkg_version(pkg))
print("python", sys.version.split()[0])

EXPERIMENT_NAME = "/Shared/advent2026/demand-forecast"
MODEL_NAME = "advent2026.ml.demand_xgb"
SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
FEATURE_COLUMNS = list(FEATURE_NAMES)  # load_dfとscore_batchの出力での特徴量の列名(pickups_1hなど)
KEY_COLS = ["zone_id", "pickup_hour"]
CODE_PATH = os.path.join(SRC_DIR, "taxi_demand")

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)

fe = FeatureEngineeringClient()
client = MlflowClient()

features = get_registered_features(fe)
train_set = make_training_set(fe, spark, features, "train")
valid_set = make_training_set(fe, spark, features, "valid")


def labeled_frame(period: str) -> DataFrame:
    """zone_id、pickup_hour、ラベルの3列を、PERIODSの期間で切り出す"""
    start, end = PERIODS[period]
    return build_labeled_df(spark, start, end)


def keys_frame(period: str) -> DataFrame:
    """推論の入力と同じ、zone_idとpickup_hourの2列だけのDataFrame"""
    return labeled_frame(period).select(*KEY_COLS)

# COMMAND ----------

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="attributes.status = 'FINISHED' AND tags.day = '02'",
    order_by=["metrics.val_mae ASC"],
)
is_xgb_manual = (runs["tags.model_type"] == "xgboost") & (runs["tags.logging"] == "manual")
candidates = (
    runs[is_xgb_manual]
    .drop_duplicates(subset="params.objective", keep="first")
    .head(2)
    .reset_index(drop=True)
)
print(candidates[["run_id", "tags.mlflow.runName", "params.objective", "metrics.best_iteration", "metrics.val_mae"]].to_string())
assert len(candidates) == 2, "目的関数の違うrunが2つ見つからない"

# xgboost.trainのパラメータ名 -> XGBRegressorの引数名
PARAM_MAP = {
    "objective": "objective",
    "max_depth": "max_depth",
    "eta": "learning_rate",
    "subsample": "subsample",
    "colsample_bytree": "colsample_bytree",
    "min_child_weight": "min_child_weight",
    "tree_method": "tree_method",
    "seed": "random_state",
    "tweedie_variance_power": "tweedie_variance_power",
}


def _cast(value: str):
    """MLflowのパラメータは文字列で保存されるので、数値に戻せるものは戻す"""
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            continue
    return value


def xgb_params_from_run(run: pd.Series) -> dict:
    params = {}
    for source_key, target_key in PARAM_MAP.items():
        value = run.get(f"params.{source_key}")
        if isinstance(value, str) and value not in ("", "None"):
            params[target_key] = _cast(value)
    best_iteration = run.get("metrics.best_iteration")
    if pd.notna(best_iteration):
        params["n_estimators"] = int(best_iteration) + 1
    return params

# COMMAND ----------


def find_version_by_run(run_id: str):
    matched = [
        mv for mv in client.search_model_versions(f"name='{MODEL_NAME}'") if mv.run_id == run_id
    ]
    if len(matched) != 1:
        raise RuntimeError(f"run {run_id} のバージョンが{len(matched)}件見つかった")
    return matched[0]


def train_and_register(source_run: pd.Series) -> dict:
    params = xgb_params_from_run(source_run)
    with mlflow.start_run(run_name=f"uc-register-{params['objective']}") as run:
        mlflow.set_tags(
            {"project": "advent2026", "day": "03", "source_run_id": source_run["run_id"]}
        )
        mlflow.log_params(params)

        # load_dfの結果をそのまま学習に使う
        train_pdf = train_set.load_df().toPandas()
        model = DemandModel(xgb_params=params).fit(train_pdf, label_col=LABEL_COL)

        valid_pdf = valid_set.load_df().toPandas()
        y_pred = model.predict(None, valid_pdf.drop(columns=[LABEL_COL]))
        metrics = evaluate(valid_pdf[LABEL_COL], y_pred)
        mlflow.log_metrics({f"val_{key}": float(value) for key, value in metrics.items()})

        fe.log_model(
            model=model,
            artifact_path="demand_model",
            flavor=mlflow.pyfunc,
            training_set=train_set,
            registered_model_name=MODEL_NAME,
            infer_input_example=True,
            extra_pip_requirements=[f"xgboost=={xgboost.__version__}"],
            code_paths=[CODE_PATH],
        )

    mv = find_version_by_run(run.info.run_id)
    return {
        "version": mv.version,
        "run_id": run.info.run_id,
        "source_run_id": source_run["run_id"],
        "objective": params["objective"],
        "source_val_mae": float(source_run["metrics.val_mae"]),
        "val_mae": float(metrics["mae"]),
        "model": model,  # 検証2でDemandModelを直接呼ぶために残す
    }


registered = [train_and_register(row) for _, row in candidates.iterrows()]
best, second = registered
for r in registered:
    print({key: value for key, value in r.items() if key != "model"})

# COMMAND ----------

client.set_registered_model_alias(MODEL_NAME, "champion", best["version"])
client.set_registered_model_alias(MODEL_NAME, "challenger", second["version"])

client.update_registered_model(
    name=MODEL_NAME,
    description="NYCタクシーのゾーン別、1時間ごとの乗車数を予測するXGBoostのモデル。Feature Viewsの4特徴量と、pickup_hourから計算する時刻の特徴量を使う。",
)
for key, value in {"project": "advent2026", "day": "03"}.items():
    client.set_registered_model_tag(MODEL_NAME, key, value)

for r in registered:
    client.set_model_version_tag(MODEL_NAME, r["version"], "objective", r["objective"])
    client.set_model_version_tag(MODEL_NAME, r["version"], "source_run_id", r["source_run_id"])
    client.update_model_version(
        name=MODEL_NAME,
        version=r["version"],
        description=f"2日目のrun {r['source_run_id']} のパラメータで学習し直したモデル。目的関数は{r['objective']}。",
    )

print(client.get_registered_model(MODEL_NAME).aliases)

# COMMAND ----------


def score_with_alias(alias: str, keys: DataFrame) -> tuple[DataFrame, str]:
    """エイリアスが指すバージョンで、zone_idとpickup_hourだけのDataFrameを推論する"""
    mv = client.get_model_version_by_alias(MODEL_NAME, alias)
    scored = fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{mv.version}", df=keys)
    return (
        scored.select("zone_id", "pickup_hour", "prediction")
        .withColumn("model_version", F.lit(int(mv.version)))
        .withColumn("scored_at", F.current_timestamp())
    ), mv.version

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
from databricks.sdk.service.workspace import WorkspaceObjectAccessControlRequest, WorkspaceObjectPermissionLevel

w = WorkspaceClient()

# 権限の確認に使うサービスプリンシパルのアプリケーションID
CHECKER_SP = "<application-id>"
READER = f"`{CHECKER_SP}`"
CHECK_NOTEBOOK = f"{REPO_ROOT}/notebooks/03_permission_check"

GRANTS_STAGE1 = [
    f"GRANT USE CATALOG ON CATALOG advent2026 TO {READER}",
    f"GRANT USE SCHEMA ON SCHEMA advent2026.ml TO {READER}",
    f"GRANT EXECUTE ON FUNCTION {MODEL_NAME} TO {READER}",
]
GRANTS_STAGE2 = [
    f"GRANT USE SCHEMA ON SCHEMA advent2026.features TO {READER}",
    f"GRANT READ FEATURE ON SCHEMA advent2026.features TO {READER}",
    f"GRANT SELECT ON TABLE {SOURCE_TABLE} TO {READER}",
]


def run_sql(statements: list[str]) -> None:
    for statement in statements:
        spark.sql(statement)
        print(statement)


def show_reader_grants() -> None:
    print(spark.sql(f"SHOW GRANTS {READER} ON FUNCTION {MODEL_NAME}").toPandas().to_string())


# サービスプリンシパルが確認用のノートブックを実行できるようにする
notebook_id = w.workspace.get_status(CHECK_NOTEBOOK).object_id
w.workspace.update_permissions(
    workspace_object_type="notebooks",
    workspace_object_id=str(notebook_id),
    access_control_list=[
        WorkspaceObjectAccessControlRequest(
            service_principal_name=CHECKER_SP, permission_level=WorkspaceObjectPermissionLevel.CAN_RUN
        )
    ],
)

# 確認用のノートブックを、サービスプリンシパルの権限で動かすジョブ
check_job = w.jobs.create(
    name="advent2026-day03-permission-check",
    run_as=jobs.JobRunAs(service_principal_name=CHECKER_SP),
    tasks=[
        jobs.Task(
            task_key="check",
            notebook_task=jobs.NotebookTask(
                notebook_path=CHECK_NOTEBOOK,
                base_parameters={"challenger_version": second["version"]},
            ),
        )
    ],
    tags={"project": "advent2026", "day": "03"},
)


def run_permission_check() -> dict:
    run = w.jobs.run_now(job_id=check_job.job_id).result()
    output = w.jobs.get_run_output(run.tasks[0].run_id)
    return json.loads(output.notebook_output.result)


print("job_id:", check_job.job_id)

# COMMAND ----------

CHAMPION_URI = f"models:/{MODEL_NAME}@champion"
RUN_TO_VERSION = {r["run_id"]: r["version"] for r in registered}

test_keys = keys_frame("test")
labels_pdf = labeled_frame("test").toPandas()


def score_version(version: str) -> pd.DataFrame:
    return (
        fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{version}", df=test_keys)
        .select(*KEY_COLS, F.col("prediction").alias(f"pred_v{version}"))
        .toPandas()
    )


reference_pdf = score_version(best["version"]).merge(score_version(second["version"]), on=KEY_COLS)


def uri_run_version(uri: str) -> str:
    """URIが指すモデルのrunを、登録したバージョン番号に読み替える。失敗しても比較は続ける"""
    try:
        run_id = mlflow.models.get_model_info(uri).run_id
        return RUN_TO_VERSION.get(run_id, run_id)
    except Exception as e:
        return f"{type(e).__name__}"


def summarize(point: str, scored: DataFrame, used_version: str) -> dict:
    pdf = scored.toPandas().merge(reference_pdf, on=KEY_COLS).merge(labels_pdf, on=KEY_COLS)
    return {
        "point": point,
        "alias_version": client.get_model_version_by_alias(MODEL_NAME, "champion").version,
        "uri_run_version": uri_run_version(CHAMPION_URI),
        "used_version": used_version,
        "max_diff_best": float((pdf["prediction"] - pdf[f"pred_v{best['version']}"]).abs().max()),
        "max_diff_second": float((pdf["prediction"] - pdf[f"pred_v{second['version']}"]).abs().max()),
        "test_mae": float((pdf["prediction"] - pdf[LABEL_COL]).abs().mean()),
        "rows": len(pdf),
    }

# COMMAND ----------

# 付け替える前に読み込んでおく。Feature Viewsのモデルを読み込めなくても、以降の比較は続ける
try:
    loaded_before = mlflow.pyfunc.load_model(CHAMPION_URI)
except Exception as e:
    loaded_before = None
    print(f"load_model: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")

scored, used = score_with_alias("champion", test_keys)
results = [summarize("before", scored, used)]
print(results[-1])

# COMMAND ----------

client.set_registered_model_alias(MODEL_NAME, "champion", second["version"])
client.set_registered_model_alias(MODEL_NAME, "challenger", best["version"])

scored, used = score_with_alias("champion", test_keys)
results.append(summarize("after_swap", scored, used))
print(results[-1])
if loaded_before is not None:
    print("付け替える前に読み込んだモデルのrun:", RUN_TO_VERSION.get(loaded_before.metadata.run_id))

# COMMAND ----------

client.set_registered_model_alias(MODEL_NAME, "champion", best["version"])
client.set_registered_model_alias(MODEL_NAME, "challenger", second["version"])

scored, used = score_with_alias("champion", test_keys)
results.append(summarize("rolled_back", scored, used))
print(pd.DataFrame(results).to_string())

# COMMAND ----------

try:
    direct = (
        fe.score_batch(model_uri=CHAMPION_URI, df=test_keys)
        .select(*KEY_COLS, "prediction")
        .toPandas()
        .merge(reference_pdf, on=KEY_COLS)
    )
    print("rows:", len(direct))
    print("max_diff_best:", float((direct["prediction"] - direct[f"pred_v{best['version']}"]).abs().max()))
except Exception as e:
    message = str(e).splitlines()[0] if str(e) else ""
    print(f"{type(e).__name__}: {message[:300]}")

# COMMAND ----------

expected = fe.create_training_set(df=test_keys, features=features, label=None).load_df().toPandas()
expected["direct_prediction"] = np.asarray(best["model"].predict(None, expected[[*KEY_COLS, *FEATURE_COLUMNS]]))

scored_full = fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{best['version']}", df=test_keys).toPandas()

print("入力の行数:", test_keys.count())
print("出力の行数:", len(scored_full))
print("出力の列:", list(scored_full.columns))

merged = scored_full.merge(expected, on=KEY_COLS, suffixes=("_scored", "_expected"))
for col in FEATURE_COLUMNS:
    a, b = merged[f"{col}_scored"], merged[f"{col}_expected"]
    mismatch = ((a - b).abs() > 1e-9) | (a.isna() != b.isna())
    print(f"{col}: 不一致 {int(mismatch.sum())} 行 / {len(merged)} 行")

print("DemandModelを直接呼んだ予測との最大絶対差:", float((merged["prediction"] - merged["direct_prediction"]).abs().max()))

# COMMAND ----------

show_reader_grants()
print(json.dumps(run_permission_check(), indent=2, ensure_ascii=False))

# COMMAND ----------

run_sql(GRANTS_STAGE1)
show_reader_grants()
print(json.dumps(run_permission_check(), indent=2, ensure_ascii=False))

# COMMAND ----------

run_sql(GRANTS_STAGE2)
show_reader_grants()
print(json.dumps(run_permission_check(), indent=2, ensure_ascii=False))
