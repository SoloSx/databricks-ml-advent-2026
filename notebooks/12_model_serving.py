# Databricks notebook source
# MAGIC %pip install --upgrade "databricks-feature-engineering>=0.18.4" databricks-sdk xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import time
import uuid
from datetime import timedelta
from importlib.metadata import version as pkg_version

import mlflow
import numpy as np
import pandas as pd
import requests
import xgboost
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from pyspark.sql import functions as F


# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------


from taxi_demand.data import LABEL_COL
from taxi_demand.evaluate import evaluate
from taxi_demand.features import FEATURE_NAMES, TARGET_HOUR_COL, get_registered_features
from taxi_demand.model import DemandModel
from taxi_demand.train import make_training_set

for package in ["databricks-feature-engineering", "databricks-sdk", "xgboost"]:
    print(package, pkg_version(package))
# サーバーレスの環境のMLflowはmlflow-skinnyのパッケージなので、モジュールの属性から読む
print("mlflow", mlflow.__version__)
print("python", sys.version)

EXPERIMENT_NAME = "/Shared/advent2026/demand-forecast"
MODEL_NAME = "advent2026.ml.demand_xgb"
SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
ENDPOINT_NAME = "advent2026-demand"
PAYLOAD_TABLE = "advent2026.ml.demand_endpoint_payload"
CODE_PATH = os.path.join(SRC_DIR, "taxi_demand")
TAGS = {"project": "advent2026", "day": "12"}

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)

fe = FeatureEngineeringClient()
client = MlflowClient()
w = WorkspaceClient()


# 3日目のxgb_params_from_runが読み替えたXGBRegressorの引数名。これ以外のパラメータは使わない
XGB_PARAM_NAMES = [
    "objective", "max_depth", "learning_rate", "subsample", "colsample_bytree",
    "min_child_weight", "tree_method", "random_state", "tweedie_variance_power", "n_estimators",
]


def _cast(value: str):
    """MLflowのパラメータは文字列で保存されるので、数値に戻せるものは戻す"""
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            continue
    return value


champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
champion_run = mlflow.get_run(champion.run_id)
champion_params = {
    key: _cast(value)
    for key, value in champion_run.data.params.items()
    if key in XGB_PARAM_NAMES and value not in ("", "None")
}
champion_val_mae = champion_run.data.metrics.get("val_mae")
print("champion version", champion.version, champion_params, champion_val_mae)

# COMMAND ----------

from taxi_demand.features import get_or_register_target_hour
from taxi_demand.train import make_serving_training_set

demand_features = get_registered_features(fe)
target_hour_feature = get_or_register_target_hour(fe)
serving_features = demand_features + [target_hour_feature]

train_set = make_serving_training_set(fe, spark, serving_features, "train")
valid_set = make_serving_training_set(fe, spark, serving_features, "valid")
train_pdf = train_set.load_df().toPandas()
valid_pdf = valid_set.load_df().toPandas()
print(train_pdf.columns.tolist(), len(train_pdf), len(valid_pdf))

with mlflow.start_run(run_name="serving-target-hour") as run:
    # 自動ログが有効でも、学習の記録がこのrunに入るように、学習はrunの中で行う
    model = DemandModel(xgb_params=champion_params, time_col=TARGET_HOUR_COL).fit(train_pdf, label_col=LABEL_COL)
    metrics = evaluate(valid_pdf[LABEL_COL], model.predict(None, valid_pdf.drop(columns=[LABEL_COL])))
    mlflow.set_tags({**TAGS, "source_model_version": champion.version})
    mlflow.log_params({**champion_params, "time_col": TARGET_HOUR_COL})
    mlflow.log_metrics({f"val_{key}": float(value) for key, value in metrics.items()})
    started = time.perf_counter()
    fe.log_model(
        model=model,
        artifact_path="demand_model",
        flavor=mlflow.pyfunc,
        training_set=train_set,
        registered_model_name=MODEL_NAME,
        infer_input_example=True,
        extra_pip_requirements=[f"xgboost=={xgboost.__version__}"],
        code_paths=[CODE_PATH],  # 3日目と同じく、**kwargsでmlflow.pyfunc.save_modelに渡る
        validate_serving_inputs=True,
    )
    log_model_seconds = time.perf_counter() - started

serving_version = next(
    mv for mv in client.search_model_versions(f"name='{MODEL_NAME}'") if mv.run_id == run.info.run_id
)
print("new version", serving_version.version, "log_model", round(log_model_seconds, 1), "s")
print("val_mae new", metrics["mae"], "champion", champion_val_mae)

# COMMAND ----------

client.set_model_version_tag(MODEL_NAME, serving_version.version, "previous_champion_version", champion.version)
client.set_model_version_tag(MODEL_NAME, serving_version.version, "time_col", TARGET_HOUR_COL)
client.set_registered_model_alias(MODEL_NAME, "champion", serving_version.version)
deploy_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
print("champion ->", deploy_version)

# COMMAND ----------

from taxi_demand.online import ONLINE_PREFIX, find_tables

print(find_tables(spark, ONLINE_PREFIX))

me = w.current_user.me().user_name
report = fe.grant_feature_serving_access(
    grant_to=[me],
    model_uri=f"models:/{MODEL_NAME}@champion",
    dry_run=True,
)
print(report)

# COMMAND ----------

from databricks.sdk.service.serving import (
    AiGatewayConfig,
    AiGatewayInferenceTableConfig,
    EndpointCoreConfigInput,
    EndpointTag,
    ServedEntityInput,
)

SERVED_ENTITY_NAME = f"demand-xgb-{deploy_version}"

served_entity = ServedEntityInput(
    name=SERVED_ENTITY_NAME,
    entity_name=MODEL_NAME,
    entity_version=str(deploy_version),
    workload_size="Small",
    scale_to_zero_enabled=True,
    environment_vars={"ENABLE_FEATURE_TRACING": "true"},
)

created_at = time.time()
w.serving_endpoints.create(
    name=ENDPOINT_NAME,
    config=EndpointCoreConfigInput(name=ENDPOINT_NAME, served_entities=[served_entity]),
    ai_gateway=AiGatewayConfig(
        inference_table_config=AiGatewayInferenceTableConfig(
            catalog_name="advent2026",
            schema_name="ml",
            table_name_prefix="demand_endpoint",  # 推論テーブルはadvent2026.ml.demand_endpoint_payloadになった
            enabled=True,
        )
    ),
    tags=[EndpointTag(key=key, value=value) for key, value in TAGS.items()],
)


def _value(x):
    return getattr(x, "value", x)


def endpoint_snapshot() -> dict:
    ep = w.serving_endpoints.get(ENDPOINT_NAME)
    entities = (ep.pending_config.served_entities if ep.pending_config else None) or (
        ep.config.served_entities if ep.config else []
    )
    state = entities[0].state if entities and entities[0].state else None
    return {
        "elapsed_s": round(time.time() - created_at, 1),
        "ready": _value(ep.state.ready) if ep.state else None,
        "config_update": _value(ep.state.config_update) if ep.state else None,
        "deployment": _value(state.deployment) if state else None,
        "message": state.deployment_state_message if state else None,
    }


timeline = []
while time.time() - created_at < 60 * 60:
    snap = endpoint_snapshot()
    changed = not timeline or any(snap[key] != timeline[-1][key] for key in snap if key != "elapsed_s")
    if changed:
        timeline.append(snap)
        print(snap)
    if snap["ready"] == "READY" and snap["config_update"] == "NOT_UPDATING":
        break
    if snap["config_update"] in ("UPDATE_FAILED", "UPDATE_CANCELED") or snap["deployment"] in (
        "DEPLOYMENT_FAILED",
        "DEPLOYMENT_ABORTED",
    ):
        break
    time.sleep(15)

print("deploy seconds", round(time.time() - created_at, 1))

# COMMAND ----------

build = w.serving_endpoints.build_logs(ENDPOINT_NAME, SERVED_ENTITY_NAME)
print(len(build.logs or ""))
print((build.logs or "")[-3000:])

# COMMAND ----------

# 別のセッションでも、Step.1のあとにこのセルから実行できるようにする
deploy_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
sig_inputs = mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{deploy_version}").signature.inputs.input_names()
print(deploy_version, sig_inputs)

latest_hour = spark.table(SOURCE_TABLE).agg(F.max("pickup_hour")).first()[0]
t_star = latest_hour + timedelta(hours=1)
print("latest pickup_hour", latest_hour, "t*", t_star)


def make_records(zone_ids, hour, overrides: dict | None = None) -> list[dict]:
    hour_str = hour.strftime("%Y-%m-%dT%H:%M:%S")
    records = []
    for zone_id in zone_ids:
        record = {"zone_id": int(zone_id), TARGET_HOUR_COL: hour_str}
        if "pickup_hour" in sig_inputs:  # バージョン3のシグネチャには、任意の入力として残った
            record["pickup_hour"] = hour_str
        if overrides is not None:
            record.update(overrides[int(zone_id)])
        records.append(record)
    return records


def query(records: list[dict], tag: str):
    return w.serving_endpoints.query(
        name=ENDPOINT_NAME,
        dataframe_records=records,
        client_request_id=f"day12-{tag}-{uuid.uuid4().hex[:8]}",
    )

# COMMAND ----------

resp = query(make_records([161, 237, 132], t_star), "smoke")
print(resp.served_model_name, resp.predictions)

# COMMAND ----------

if "pickup_hour" not in sig_inputs:
    extra = [{**r, "pickup_hour": r[TARGET_HOUR_COL]} for r in make_records([161, 237, 132], t_star)]
    try:
        resp_extra = query(extra, "extra-col")
        print("accepted", resp_extra.predictions, resp_extra.predictions == resp.predictions)
    except Exception as e:  # 余分な列を拒否したときの例外の型はドキュメントに書かれていない
        print("rejected", f"{type(e).__name__}: {e}")

# COMMAND ----------

demand_features = get_registered_features(fe)
before_set = make_training_set(fe, spark, demand_features, "train")
before_pdf = before_set.load_df().toPandas()
print(before_pdf.columns.tolist())

with mlflow.start_run(run_name=f"serving-input-check-v{champion.version}"):
    before_model = DemandModel(xgb_params=champion_params).fit(before_pdf, label_col=LABEL_COL)
    mlflow.set_tags({**TAGS, "purpose": "serving-input-check", "source_model_version": champion.version})
    try:
        fe.log_model(
            model=before_model,
            artifact_path="demand_model",
            flavor=mlflow.pyfunc,
            training_set=before_set,
            infer_input_example=True,
            extra_pip_requirements=[f"xgboost=={xgboost.__version__}"],
            code_paths=[CODE_PATH],
            validate_serving_inputs=True,
        )
        before_check = "例外なし"  # 警告はexceptでは捕まらず、セルの出力に表示される
    except Exception as e:  # 例外の型はドキュメントに書かれていない
        before_check = f"{type(e).__name__}: {e}"
print(before_check)

print(mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{champion.version}").signature.inputs)

# COMMAND ----------

print(mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{serving_version.version}").signature.inputs)

# COMMAND ----------


def reference_features(t):
    """時刻tの4特徴量を、zone_hourly_demandからウィンドウの定義どおりに直接計算する"""
    t_lit = F.lit(t).cast("timestamp")
    hours_before = (F.unix_timestamp(t_lit) - F.unix_timestamp("pickup_hour")) / 3600
    return (
        spark.table(SOURCE_TABLE)
        .where((F.col("pickup_hour") < t_lit) & (F.col("pickup_hour") >= t_lit - F.expr("INTERVAL 168 HOURS")))
        .withColumn("h", hours_before)
        .groupBy("zone_id")
        .agg(
            F.sum(F.when(F.col("h") == 1, F.col("pickup_count"))).alias("pickups_1h"),
            F.avg(F.when(F.col("h") <= 24, F.col("pickup_count"))).alias("pickups_avg_24h"),
            F.avg("pickup_count").alias("pickups_avg_168h"),
            F.sum(F.when(F.col("h") == 168, F.col("pickup_count"))).alias("pickups_same_hour_1w"),
        )
    )


ref_pdf = reference_features(t_star).toPandas().sort_values("zone_id").reset_index(drop=True)
zone_ids = ref_pdf["zone_id"].tolist()

# Sumの特徴量はLONG、Avgの特徴量はDOUBLEなので、型を合わせる
overrides = {
    int(r.zone_id): {
        "pickups_1h": int(r.pickups_1h),
        "pickups_avg_24h": float(r.pickups_avg_24h),
        "pickups_avg_168h": float(r.pickups_avg_168h),
        "pickups_same_hour_1w": int(r.pickups_same_hour_1w),
    }
    for r in ref_pdf.itertuples()
}

lookup = query(make_records(zone_ids, t_star), "lookup")
override = query(make_records(zone_ids, t_star, overrides), "override")

cmp = pd.DataFrame({"zone_id": zone_ids, "lookup": lookup.predictions, "override_ref": override.predictions})
cmp["abs_diff"] = (cmp["lookup"] - cmp["override_ref"]).abs()
print(len(cmp), cmp["abs_diff"].max(), int((cmp["abs_diff"] > 1e-6).sum()))
display(cmp.sort_values("abs_diff", ascending=False).head(10))

# COMMAND ----------

from taxi_demand.online import ONLINE_PREFIX, find_tables

# オンラインのテーブルの値で上書きした予測。NULLの特徴量は上書きに含めないので、その列はエンドポイントがオンラインから引く
online_pdf = None
for table in find_tables(spark, ONLINE_PREFIX):
    pdf = spark.table(table).toPandas()
    online_pdf = pdf if online_pdf is None else online_pdf.merge(pdf, on="zone_id")
INT_FEATURES = {"pickups_1h", "pickups_same_hour_1w"}
online_overrides = {
    int(r["zone_id"]): {
        name: int(r[name]) if name in INT_FEATURES else float(r[name])
        for name in FEATURE_NAMES
        if pd.notna(r[name])
    }
    for _, r in online_pdf.iterrows()
}
override_online = query(make_records(zone_ids, t_star, online_overrides), "override-online")
cmp["override_online"] = override_online.predictions
online_diff = (cmp["lookup"] - cmp["override_online"]).abs()
print(online_pdf[FEATURE_NAMES].isna().sum().to_dict())
print(len(cmp), online_diff.max(), int((online_diff > 1e-6).sum()))

# COMMAND ----------

# エンドポイントがどの特徴量の値で予測したかを、登録したバージョンの中のモデル(raw_model)をノートブックで動かして確かめる
local_dir = mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{deploy_version}")
raw_model = mlflow.pyfunc.load_model(os.path.join(local_dir, "data", "feature_store", "raw_model"))
online_sorted = online_pdf.sort_values("zone_id").reset_index(drop=True)
assert online_sorted["zone_id"].tolist() == zone_ids
for label, features_pdf in [("ref", ref_pdf), ("online", online_sorted)]:
    x = features_pdf[FEATURE_NAMES].astype("float64").assign(**{TARGET_HOUR_COL: pd.Timestamp(t_star)})
    cmp[f"local_{label}"] = raw_model.predict(x)
    print(f"lookup vs local({label})", float((cmp["lookup"] - cmp[f"local_{label}"]).abs().max()))

# COMMAND ----------

keys = spark.createDataFrame(
    [(int(z), t_star, t_star) for z in zone_ids],
    f"zone_id INT, pickup_hour TIMESTAMP, {TARGET_HOUR_COL} TIMESTAMP",
)
started = time.perf_counter()
scored = (
    fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{deploy_version}", df=keys)
    .toPandas()
    .sort_values("zone_id")
    .reset_index(drop=True)
)
print("score_batch", round(time.perf_counter() - started, 1), "s", scored.columns.tolist())

merged = scored.merge(cmp[["zone_id", "lookup"]], on="zone_id").merge(
    ref_pdf, on="zone_id", suffixes=("_batch", "_ref")
)
merged["pred_abs_diff"] = (merged["prediction"] - merged["lookup"]).abs()
print("prediction", len(merged), merged["pred_abs_diff"].max(), int((merged["pred_abs_diff"] > 1e-6).sum()))
for name in FEATURE_NAMES:
    diff = (merged[f"{name}_batch"] - merged[f"{name}_ref"]).abs()
    print(name, int((diff > 1e-9).sum()), int(merged[f"{name}_batch"].isna().sum()))

# COMMAND ----------

# score_batchの切り分け: 3日目のバージョン1(RequestSourceなし)でも同じエラーになるか
check_keys = spark.createDataFrame([(161, t_star)], "zone_id INT, pickup_hour TIMESTAMP")
try:
    print(fe.score_batch(model_uri=f"models:/{MODEL_NAME}/1", df=check_keys).toPandas())
except Exception as e:  # noqa: BLE001
    print(type(e).__name__, str(e)[:300])

# COMMAND ----------

# fe.score_batchがサーバーレスのSparkのセッションを止めたので、同じ計算(t*の時点の特徴量の結合とモデルの予測)をcreate_training_setとraw_modelで行う
keys4 = spark.createDataFrame([(int(z), t_star) for z in zone_ids], "zone_id INT, pickup_hour TIMESTAMP")
keys4 = keys4.withColumn(TARGET_HOUR_COL, F.col("pickup_hour")).withColumn(LABEL_COL, F.lit(0))
serving_features = get_registered_features(fe) + [fe.get_feature(full_name=f"advent2026.features.{TARGET_HOUR_COL}")]
batch_pdf = (
    fe.create_training_set(df=keys4, features=serving_features, label=LABEL_COL)
    .load_df().toPandas().sort_values("zone_id").reset_index(drop=True)
)
local_dir = mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{deploy_version}")
raw_model = mlflow.pyfunc.load_model(os.path.join(local_dir, "data", "feature_store", "raw_model"))
batch_x = batch_pdf[FEATURE_NAMES].astype("float64").assign(**{TARGET_HOUR_COL: pd.Timestamp(t_star)})
batch_pdf["prediction"] = raw_model.predict(batch_x)
merged = batch_pdf.merge(cmp[["zone_id", "lookup"]], on="zone_id").merge(ref_pdf, on="zone_id", suffixes=("_batch", "_ref"))
merged["pred_abs_diff"] = (merged["prediction"] - merged["lookup"]).abs()
print("prediction", len(merged), merged["pred_abs_diff"].max(), int((merged["pred_abs_diff"] > 1e-6).sum()))
for name in FEATURE_NAMES:
    diff = (merged[f"{name}_batch"] - merged[f"{name}_ref"]).abs()
    print(name, int((diff > 1e-9).sum()), int(merged[f"{name}_batch"].isna().sum()))

# COMMAND ----------

METRIC_PREFIXES = (
    "request_latency_ms",
    "model_prediction_latency_ms",
    "model_queue_time_ms",
    "provisioned_concurrent_requests_total",
)


def fetch_metrics() -> list[str]:
    resp = requests.get(
        f"{w.config.host}/api/2.0/serving-endpoints/{ENDPOINT_NAME}/metrics",
        headers=w.config.authenticate(),  # サーバーレスのノートブックでも認証ヘッダーが返った
        timeout=30,
    )
    resp.raise_for_status()
    return [line for line in resp.text.splitlines() if line.startswith(METRIC_PREFIXES)]


def timed_query(records: list[dict], tag: str) -> float:
    started = time.perf_counter()
    query(records, tag)
    return (time.perf_counter() - started) * 1000


def summarize(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {
        "n": len(a),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
        "max": round(float(a.max()), 1),
    }


one_zone = make_records([161], t_star)

# COMMAND ----------

all_zones = make_records(zone_ids, t_star)  # zone_idsは検証3のセルで作ったもの
for _ in range(5):
    timed_query(one_zone, "warmup")
warm_one = [timed_query(one_zone, "warm1") for _ in range(100)]
warm_all = [timed_query(all_zones, "warmall") for _ in range(20)]
print("1 zone", summarize(warm_one))
print("263 zones", summarize(warm_all))
for line in fetch_metrics():
    print(line)

# COMMAND ----------

# ゼロまで縮むと、provisioned_concurrent_requests_totalの行そのものがなくなった
print([line for line in fetch_metrics() if line.startswith("provisioned_concurrent_requests_total")])

started = time.perf_counter()
try:
    query(one_zone, "cold")
    cold_result = "ok"
except Exception as e:  # 初回で例外になったときも、時間と内容を残す
    cold_result = f"{type(e).__name__}: {e}"
cold_ms = (time.perf_counter() - started) * 1000
after_cold = [timed_query(one_zone, "aftercold") for _ in range(10)]
print(cold_result, round(cold_ms, 1), summarize(after_cold))

# COMMAND ----------

# ドキュメントの名前は{model_name}_payloadなので、接頭辞で絞らずに一覧する
display(spark.sql("SHOW TABLES IN advent2026.ml"))

probe_id = f"day12-it-{uuid.uuid4().hex[:8]}"
sent_at = time.time()
w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=one_zone, client_request_id=probe_id)

found_after = None
while time.time() - sent_at < 75 * 60:
    if spark.catalog.tableExists(PAYLOAD_TABLE):
        # 作られたのは、client_request_idの列を持つDeltaテーブルだった
        if spark.table(PAYLOAD_TABLE).where(F.col("client_request_id") == probe_id).count() > 0:
            found_after = time.time() - sent_at
            break
    time.sleep(30)
print("visible after", found_after)

# COMMAND ----------

spark.sql(f"DESCRIBE TABLE {PAYLOAD_TABLE}").show(truncate=False)
row = spark.table(PAYLOAD_TABLE).where(F.col("client_request_id") == probe_id)
display(row)
# ENABLE_FEATURE_TRACINGの特徴量は、この表の列には見つからなかった
print(row.select("request", "response").first())
print(spark.table(PAYLOAD_TABLE).count())

# COMMAND ----------

w.serving_endpoints.delete(ENDPOINT_NAME)
