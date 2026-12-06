# Databricks notebook source
# MAGIC %pip install databricks-sdk==0.171.0 "psycopg[binary,pool]==3.2.3" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import math
import os
import random
import secrets
import statistics
import sys
import time
import uuid
from datetime import datetime, timedelta
from importlib.metadata import version as pkg_version

import mlflow
import pandas as pd
import psycopg
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.postgres import (
    Branch,
    BranchSpec,
    Endpoint,
    EndpointSpec,
    EndpointStatusState,
    EndpointType,
    FieldMask,
    InitialEndpointSpec,
    Project,
    ProjectCustomTag,
    ProjectDefaultEndpointSettings,
    ProjectSpec,
    SyncedTable,
    SyncedTableState,
    SyncedTableSyncedTableSpec,
    SyncedTableSyncedTableSpecSyncedTableSchedulingPolicy,
)
from google.protobuf.duration_pb2 import Duration
from mlflow import MlflowClient
from psycopg import sql
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------


from taxi_demand.data import LABEL_COL
from taxi_demand.demand_client import DemandClient
from taxi_demand.features import get_registered_features
from taxi_demand.lakebase import DATABASE, PROJECT_ID, LakebaseTarget, connect, find_target, issue_token, make_pool

for name in ["databricks-sdk", "psycopg", "psycopg-pool", "databricks-feature-engineering"]:
    print(name, pkg_version(name))
# サーバーレスの環境のMLflowはmlflow-skinnyのパッケージなので、モジュールの属性から読む
print("mlflow", mlflow.__version__)
print("python", sys.version)

w = WorkspaceClient()
mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()
mlc = MlflowClient()

PROJECT = f"projects/{PROJECT_ID}"
PROD_BRANCH = f"{PROJECT}/branches/production"
MODEL_NAME = "advent2026.ml.demand_xgb"
SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
PREVIEW_TABLE = "advent2026.ml.predictions_preview"
SYNCED_TABLE = "advent2026.ml.predictions_preview_synced"
PG_SYNCED = "ml.predictions_preview_synced"  # PostgreSQLでは、Unity Catalogのスキーマ名がスキーマ名になる
SMALL_CU = {"autoscaling_limit_min_cu": 0.5, "autoscaling_limit_max_cu": 2.0}
TAGS = [ProjectCustomTag(key="project", value="advent2026"), ProjectCustomTag(key="day", value="13")]
timings: dict[str, float] = {}


def summarize(values: list[float]) -> dict:
    """測定値のリストを、件数、中央値、p95、最大にまとめる"""
    s = sorted(values)
    return {
        "n": len(s),
        "p50": round(statistics.median(s), 1),
        "p95": round(s[math.ceil(len(s) * 0.95) - 1], 1),
        "max": round(s[-1], 1),
    }


def wait_endpoint(name: str, want: EndpointStatusState, timeout: int = 900, interval: int = 5) -> float:
    """エンドポイントの状態がwantになるまで待ち、かかった秒数を返す"""
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if w.postgres.get_endpoint(name=name).status.current_state == want:
            return time.monotonic() - started
        time.sleep(interval)
    raise TimeoutError(f"{name} が {want.value} になりません")


def update_rw_endpoint(name: str, mask: list[str], **spec) -> None:
    """読み書きできるコンピュートの設定のうち、maskに挙げた項目だけを変える"""
    w.postgres.update_endpoint(
        name=name,
        endpoint=Endpoint(name=name, spec=EndpointSpec(endpoint_type=EndpointType.ENDPOINT_TYPE_READ_WRITE, **spec)),
        update_mask=FieldMask(field_mask=mask),
    ).wait()


def set_size(name: str) -> None:
    update_rw_endpoint(name, ["spec.autoscaling_limit_min_cu", "spec.autoscaling_limit_max_cu"], **SMALL_CU)


def set_suspend(name: str, seconds: int) -> None:
    """スケールトゥゼロまでの無操作の時間(60〜604800秒)"""
    update_rw_endpoint(name, ["spec.suspension"], suspend_timeout_duration=Duration(seconds=seconds))


def set_disabled(name: str, disabled: bool) -> None:
    """コンピュートを停止(disabled)する、または有効に戻す"""
    update_rw_endpoint(name, ["spec.disabled"], disabled=disabled)

# COMMAND ----------

started = time.monotonic()
project = w.postgres.create_project(
    project=Project(
        spec=ProjectSpec(
            display_name=PROJECT_ID,
            pg_version=17,
            custom_tags=TAGS,
            # initial_endpoint_specはSDKのリファレンスにだけあり、default_endpoint_settingsはPrivate Previewのサーバーレスのコンピュートポリシーのページの例にだけある
            default_endpoint_settings=ProjectDefaultEndpointSettings(
                **SMALL_CU, suspend_timeout_duration=Duration(seconds=300)
            ),
        ),
        initial_endpoint_spec=InitialEndpointSpec(**SMALL_CU, suspend_timeout_duration=Duration(seconds=300)),
    ),
    project_id=PROJECT_ID,
).wait()
timings["create_project_s"] = round(time.monotonic() - started, 1)
print(project.name, project.status.pg_version, timings)

# COMMAND ----------

admin = find_target(w, database="databricks_postgres")
ep = w.postgres.get_endpoint(name=admin.endpoint_name)
print(admin.endpoint_name, ep.status.current_state)
print(ep.status.autoscaling_limit_min_cu, ep.status.autoscaling_limit_max_cu, ep.status.suspend_timeout_duration)

# initial_endpoint_specが効かなかった場合に備えて、ドキュメントにある更新で小さくする
if ep.status.autoscaling_limit_max_cu != SMALL_CU["autoscaling_limit_max_cu"]:
    set_size(admin.endpoint_name)
if ep.status.suspend_timeout_duration is None or ep.status.suspend_timeout_duration.seconds != 300:
    set_suspend(admin.endpoint_name, 300)

timings["endpoint_active_s"] = round(wait_endpoint(admin.endpoint_name, EndpointStatusState.ACTIVE), 1)
print(timings)

# 11日目のオンラインストアも、Lakebaseのプロジェクトとして見えるかを確かめる
for p in w.postgres.list_projects():
    print(p.name, p.status.display_name)

# COMMAND ----------

with connect(w, admin, autocommit=True) as conn:
    if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DATABASE,)).fetchone() is None:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DATABASE)))

app = find_target(w)  # 同じエンドポイントで、データベースをdemand_appにした接続先

DDL = [
    """
    CREATE TABLE IF NOT EXISTS public.prediction_requests (
        request_id    uuid PRIMARY KEY,
        requested_at  timestamptz NOT NULL DEFAULT now(),
        zone_id       integer NOT NULL CHECK (zone_id BETWEEN 1 AND 263),
        pickup_hour   timestamp NOT NULL,
        prediction    double precision,
        model_version integer,
        latency_ms    double precision NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS prediction_requests_zone_hour_idx ON public.prediction_requests (zone_id, pickup_hour)",
    "CREATE INDEX IF NOT EXISTS prediction_requests_requested_at_idx ON public.prediction_requests (requested_at)",
]
with connect(w, app) as conn:
    for stmt in DDL:
        conn.execute(stmt)
    print(conn.execute("SELECT current_user, current_database(), version()").fetchone())

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {PREVIEW_TABLE} (
  zone_id INT NOT NULL,
  pickup_hour TIMESTAMP NOT NULL,
  prediction DOUBLE,
  model_version INT,
  scored_at TIMESTAMP,
  CONSTRAINT predictions_preview_pk PRIMARY KEY (zone_id, pickup_hour)
)
TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")


serving_mv = mlc.get_model_version_by_alias(MODEL_NAME, "champion")  # 12日目で付け替えたバージョン
V_BASE = int(serving_mv.tags["previous_champion_version"])  # 3日目のchampion
V_ALT = int(mlc.get_model_version_by_alias(MODEL_NAME, "challenger").version)  # 3日目のchallenger
print("serving", serving_mv.version, "base", V_BASE, "alt", V_ALT)


demand_features = get_registered_features(fe)
_raw_models: dict = {}


def raw_model(version: int):
    """登録したバージョンの中のモデル(fe.log_modelがdata/feature_store/raw_modelに保存した内側のモデル)を読む"""
    if version not in _raw_models:
        local_dir = mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{version}")
        _raw_models[version] = mlflow.pyfunc.load_model(os.path.join(local_dir, "data", "feature_store", "raw_model"))
    return _raw_models[version]


def score(version: int, zone_ids: list[int] | None = None) -> DataFrame:
    """テスト期間(2025-05)を、指定したバージョンで推論する。
    fe.score_batchはこのノートブックでSparkのセッションを止めたので(つまずき)、
    同じ計算(各行の時刻の特徴量の結合とモデルの予測)を、create_training_setと内側のモデルで行う"""
    keys = (
        spark.table(SOURCE_TABLE)
        .where("pickup_hour >= '2025-05-01' AND pickup_hour < '2025-06-01'")
        .select("zone_id", "pickup_hour")
    )
    if zone_ids:
        keys = keys.where(F.col("zone_id").isin(zone_ids))
    labeled = keys.withColumn(LABEL_COL, F.lit(0))
    pdf = fe.create_training_set(df=labeled, features=demand_features, label=LABEL_COL).load_df().toPandas()
    pdf["prediction"] = raw_model(version).predict(pdf.drop(columns=[LABEL_COL]))
    return spark.createDataFrame(pdf[["zone_id", "pickup_hour", "prediction"]]).select(
        F.col("zone_id").cast("int").alias("zone_id"),
        F.col("pickup_hour").cast("timestamp").alias("pickup_hour"),
        F.col("prediction").cast("double").alias("prediction"),
        F.lit(version).alias("model_version"),
        F.current_timestamp().alias("scored_at"),
    )


def upsert(df: DataFrame) -> None:
    """主キーが同じ行は上書きし、ない行は足す"""
    df.createOrReplaceTempView("preview_updates")
    spark.sql(f"""
        MERGE INTO {PREVIEW_TABLE} AS t
        USING preview_updates AS s
        ON t.zone_id = s.zone_id AND t.pickup_hour = s.pickup_hour
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)


upsert(score(V_BASE))
display(spark.sql(f"""
    SELECT count(*) AS n, min(pickup_hour), max(pickup_hour), min(model_version), max(model_version)
    FROM {PREVIEW_TABLE}
"""))
# 3日目のバージョン1のテスト期間のMAE(4.2256、195,672行)と比べる
display(
    spark.table(PREVIEW_TABLE).join(spark.table(SOURCE_TABLE), ["zone_id", "pickup_hour"])
    .agg(F.count("*").alias("n"), F.avg(F.abs(F.col("prediction") - F.col("pickup_count"))).alias("test_mae"))
)

# COMMAND ----------


def synced_status():
    return w.postgres.get_synced_table(name=f"synced_tables/{SYNCED_TABLE}").status


started = time.monotonic()
w.postgres.create_synced_table(
    synced_table=SyncedTable(
        spec=SyncedTableSyncedTableSpec(
            source_table_full_name=PREVIEW_TABLE,
            branch=PROD_BRANCH,
            postgres_database=DATABASE,
            primary_key_columns=["zone_id", "pickup_hour"],
            timeseries_key="scored_at",
            scheduling_policy=SyncedTableSyncedTableSpecSyncedTableSchedulingPolicy.TRIGGERED,
            create_database_objects_if_missing=True,
        )
    ),
    synced_table_id=SYNCED_TABLE,
).wait()
timings["create_synced_table_s"] = round(time.monotonic() - started, 1)

ONLINE = {SyncedTableState.SYNCED_TABLE_ONLINE, SyncedTableState.SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE}
FAILED = {SyncedTableState.SYNCED_TABLE_OFFLINE_FAILED, SyncedTableState.SYNCED_TABLE_ONLINE_PIPELINE_FAILED}
while True:
    st = synced_status()
    if st.detailed_state in FAILED:
        raise RuntimeError(st.message)
    if st.detailed_state in ONLINE and st.last_sync is not None:
        break
    time.sleep(10)
timings["initial_sync_s"] = round(time.monotonic() - started, 1)
PIPELINE_ID = st.pipeline_id
print(timings, st.detailed_state, st.last_sync.delta_table_sync_info.delta_commit_version, PIPELINE_ID)

# COMMAND ----------


def compare_with_source() -> dict:
    """元のDeltaテーブルとPostgreSQLの同期テーブルを、主キーで照合する"""
    # 同期テーブルのpickup_hourはtimestamptzなので、AT TIME ZONE 'UTC'でSparkの値(セッションのタイムゾーンはUTC)に戻す
    with connect(w, app, autocommit=True) as conn:
        rows = conn.execute(
            f"SELECT zone_id, (pickup_hour AT TIME ZONE 'UTC') AS pickup_hour, prediction, model_version FROM {PG_SYNCED}"
        ).fetchall()
    pg = pd.DataFrame(rows, columns=["zone_id", "pickup_hour", "prediction", "model_version"])
    src = spark.table(PREVIEW_TABLE).select("zone_id", "pickup_hour", "prediction", "model_version").toPandas()
    merged = src.merge(pg, on=["zone_id", "pickup_hour"], how="outer", suffixes=("_src", "_pg"), indicator=True)
    both = merged[merged["_merge"] == "both"]
    return {
        "src_rows": len(src),
        "pg_rows": len(pg),
        "only_src": int((merged["_merge"] == "left_only").sum()),
        "only_pg": int((merged["_merge"] == "right_only").sum()),
        "max_abs_diff": float((both["prediction_src"] - both["prediction_pg"]).abs().max()),
        "version_mismatch": int((both["model_version_src"] != both["model_version_pg"]).sum()),
    }


print(compare_with_source())

# COMMAND ----------

token_ms = []
for _ in range(20):
    t = time.perf_counter()
    token, expire_at = issue_token(w, app)
    token_ms.append((time.perf_counter() - t) * 1000)

connect_ms = {"direct": [], "pooled": []}
for mode in connect_ms:
    for _ in range(20):
        t = time.perf_counter()
        with connect(w, app, pooled=(mode == "pooled"), token=token, autocommit=True) as conn:
            conn.execute("SELECT 1").fetchone()
        connect_ms[mode].append((time.perf_counter() - t) * 1000)

print("token", summarize(token_ms), "有効期限まで(秒):", round(expire_at - time.time()))
for mode, values in connect_ms.items():
    print(mode, summarize(values))

# COMMAND ----------


def set_native_login(enabled: bool) -> None:
    w.postgres.update_project(
        name=PROJECT,
        project=Project(spec=ProjectSpec(enable_pg_native_login=enabled)),
        update_mask=FieldMask(field_mask=["spec.enable_pg_native_login"]),
    ).wait()


set_native_login(True)
APP_ROLE = sql.Identifier("demand_app_writer")
app_password = "Aa1!" + secrets.token_urlsafe(24)  # 画面にもログにも出さない
with connect(w, app, autocommit=True) as conn:
    conn.execute(sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(APP_ROLE, sql.Literal(app_password)))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(APP_ROLE))
    conn.execute(sql.SQL("GRANT SELECT, INSERT ON public.prediction_requests TO {}").format(APP_ROLE))

password_ms = []
for _ in range(20):
    t = time.perf_counter()
    with psycopg.connect(
        host=app.host, port=5432, dbname=DATABASE, user="demand_app_writer",
        password=app_password, sslmode="require", autocommit=True,
    ) as conn:
        conn.execute("SELECT 1").fetchone()
    password_ms.append((time.perf_counter() - t) * 1000)
print("password", summarize(password_ms))

# 後片付け: ロールを消し、パスワードの接続を無効に戻す
with connect(w, app, autocommit=True) as conn:
    conn.execute(sql.SQL("REVOKE ALL ON public.prediction_requests FROM {}").format(APP_ROLE))
    conn.execute(sql.SQL("REVOKE USAGE ON SCHEMA public FROM {}").format(APP_ROLE))
    conn.execute(sql.SQL("DROP ROLE {}").format(APP_ROLE))
set_native_login(False)
del app_password

# COMMAND ----------

short_token, short_expire_at = issue_token(w, app, ttl_seconds=300)
print("有効期限まで(秒):", round(short_expire_at - time.time()))
held = connect(w, app, token=short_token, autocommit=True)
existing = []
while time.time() < short_expire_at + 120:
    try:
        held.execute("SELECT now()").fetchone()
        existing.append((round(time.time() - short_expire_at), "ok"))
    except psycopg.Error as e:
        existing.append((round(time.time() - short_expire_at), f"{type(e).__name__}: {e}"))
        break
    time.sleep(60)
held.close()

try:
    connect(w, app, token=short_token).close()
    new_connection = "接続できた"
except psycopg.OperationalError as e:
    new_connection = f"{type(e).__name__}: {e}"
print(existing)
print(new_connection)

# COMMAND ----------

T_STAR = spark.table(SOURCE_TABLE).agg(F.max("pickup_hour")).first()[0] + timedelta(hours=1)
sig_inputs = mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{serving_mv.version}").signature.inputs.input_names()
time_cols = ("target_hour", "pickup_hour") if "pickup_hour" in sig_inputs else ("target_hour",)
print("t*", T_STAR, "time_cols", time_cols)

rng = random.Random(13)
zones = [rng.randint(1, 263) for _ in range(200)]
lookup_hours = [datetime(2025, 5, 1) + timedelta(hours=rng.randrange(744)) for _ in range(200)]

pool = make_pool(w, app, max_size=4)
client = DemandClient(w, pool, time_cols=time_cols)
for z in zones[:5]:
    client.predict_and_save(z, T_STAR)

lat = {"serving": [], "insert_commit": [], "read_by_pk": [], "read_synced": []}
for z, hour in zip(zones, lookup_hours):
    rec, insert_ms = client.predict_and_save(z, T_STAR)
    lat["serving"].append(rec.latency_ms)
    lat["insert_commit"].append(insert_ms)
    with pool.connection() as conn:
        t = time.perf_counter()
        conn.execute(
            "SELECT prediction, model_version FROM public.prediction_requests WHERE request_id = %s",
            (rec.request_id,),
        ).fetchone()
        lat["read_by_pk"].append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        conn.execute(
            f"SELECT prediction, model_version FROM {PG_SYNCED} "
            "WHERE zone_id = %s AND pickup_hour = (%s::timestamp AT TIME ZONE 'UTC')",
            (z, hour),
        ).fetchone()
        lat["read_synced"].append((time.perf_counter() - t) * 1000)

for k, v in lat.items():
    print(k, summarize(v))
with pool.connection() as conn:
    for row in conn.execute("SELECT * FROM public.prediction_requests ORDER BY requested_at DESC LIMIT 5"):
        print(row)

# COMMAND ----------

CHANGED_ZONES = [48, 68, 79, 132, 138, 161, 162, 230, 236, 237]
EXPECTED_ROWS = len(CHANGED_ZONES) * 31 * 24
sync_results = []


def measure_incremental(version: int) -> dict:
    """10ゾーンをversionの予測で書き換え、PostgreSQLで見えるまでの秒数を測る"""
    started = time.monotonic()
    upsert(score(version, CHANGED_ZONES))
    merge_s = time.monotonic() - started
    committed = time.monotonic()
    # ドキュメントの手動の同期はUIの「Sync now」とジョブのタスク。ここではパイプラインのAPIで起動する
    w.pipelines.start_update(pipeline_id=PIPELINE_ID)
    with connect(w, app, autocommit=True) as conn:
        while True:
            n = conn.execute(
                f"SELECT count(*) FROM {PG_SYNCED} WHERE zone_id = ANY(%s) AND model_version = %s",
                (CHANGED_ZONES, version),
            ).fetchone()[0]
            if n == EXPECTED_ROWS:
                break
            if time.monotonic() - committed > 1800:
                raise TimeoutError(f"{n}/{EXPECTED_ROWS}行しか反映されていません")
            time.sleep(2)
    result = {
        "version": version,
        "merge_s": round(merge_s, 1),
        "commit_to_visible_s": round(time.monotonic() - committed, 1),
        "synced_commit_version": synced_status().last_sync.delta_table_sync_info.delta_commit_version,
    }
    sync_results.append(result)
    return result


print(measure_incremental(V_ALT))
print(measure_incremental(V_BASE))
print(compare_with_source())

# COMMAND ----------


def table_state(target: LakebaseTarget) -> dict:
    with connect(w, target, autocommit=True) as conn:
        cols = [r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'prediction_requests' ORDER BY ordinal_position"
        ).fetchall()]
        n_requests = conn.execute("SELECT count(*) FROM public.prediction_requests").fetchone()[0]
        try:
            synced = conn.execute(f"SELECT count(*), count(DISTINCT model_version) FROM {PG_SYNCED}").fetchone()
        except psycopg.Error as e:
            synced = (f"{type(e).__name__}: {e}", None)
    return {"columns": cols, "requests": n_requests, "synced_rows": synced[0], "synced_versions": synced[1]}


started = time.monotonic()
w.postgres.create_branch(
    parent=PROJECT,
    branch=Branch(spec=BranchSpec(source_branch=PROD_BRANCH, ttl=Duration(seconds=24 * 3600))),
    branch_id="dev",
).wait()
timings["create_branch_s"] = round(time.monotonic() - started, 1)

dev = find_target(w, branch_id="dev")
dev_ep = w.postgres.get_endpoint(name=dev.endpoint_name)
print(dev.endpoint_name, dev_ep.status.autoscaling_limit_min_cu, dev_ep.status.autoscaling_limit_max_cu,
      dev_ep.status.suspend_timeout_duration)
# 子ブランチのコンピュートがdefault_endpoint_settingsと違えば小さくする
if dev_ep.status.autoscaling_limit_max_cu != SMALL_CU["autoscaling_limit_max_cu"]:
    set_size(dev.endpoint_name)
timings["dev_endpoint_active_s"] = round(wait_endpoint(dev.endpoint_name, EndpointStatusState.ACTIVE), 1)

state = {"before": {"production": table_state(app), "dev": table_state(dev)}}
with connect(w, dev) as conn:
    conn.execute("ALTER TABLE public.prediction_requests ADD COLUMN error_message text")
    conn.execute(
        "INSERT INTO public.prediction_requests (request_id, zone_id, pickup_hour, latency_ms, error_message) "
        "VALUES (%s, %s, %s, %s, %s)",
        (uuid.uuid4(), 132, T_STAR, 0.0, "dev branch test"),
    )
    conn.execute("DELETE FROM public.prediction_requests WHERE error_message IS NULL")
state["after_change"] = {"production": table_state(app), "dev": table_state(dev)}

measure_incremental(V_ALT)  # productionだけで同期を流す
state["after_sync"] = {"production": table_state(app), "dev": table_state(dev)}
measure_incremental(V_BASE)  # 元に戻す

print(timings)
for k, v in state.items():
    print(k, v)
print(sync_results)  # 表5-2の3回目と4回目

# devは、Lakebase AppのSchema diffで差を確かめてから次のセルで消す
print([b.name for b in w.postgres.list_branches(parent=PROJECT)])

# COMMAND ----------

w.postgres.delete_branch(name=f"{PROJECT}/branches/dev").wait()
print([b.name for b in w.postgres.list_branches(parent=PROJECT)])

# COMMAND ----------

pool.close()  # 開いた接続があると止まらない可能性がある
set_suspend(app.endpoint_name, 60)

cold = []
for i in range(3):
    token, _ = issue_token(w, app)
    with connect(w, app, token=token, autocommit=True) as conn:
        conn.execute("SELECT 1").fetchone()
    # スケールトゥゼロで止まると、current_stateがIDLEになる
    idle_s = wait_endpoint(app.endpoint_name, EndpointStatusState.IDLE, timeout=900, interval=5)
    t = time.perf_counter()
    with connect(w, app, token=token, autocommit=True) as conn:
        conn.execute("SELECT 1").fetchone()
    first_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    with connect(w, app, token=token, autocommit=True) as conn:
        conn.execute("SELECT 1").fetchone()
    second_ms = (time.perf_counter() - t) * 1000
    cold.append({"round": i + 1, "idle_after_s": round(idle_s, 1),
                 "first_connect_ms": round(first_ms, 1), "second_connect_ms": round(second_ms, 1)})
set_suspend(app.endpoint_name, 300)
print(cold)

# COMMAND ----------

set_disabled(app.endpoint_name, True)
token, _ = issue_token(w, app)
try:
    connect(w, app, token=token).close()
    while_disabled = "接続できた"
except psycopg.OperationalError as e:
    while_disabled = f"{type(e).__name__}: {e}"

started = time.monotonic()
set_disabled(app.endpoint_name, False)
while True:
    try:
        with connect(w, app, token=token, autocommit=True) as conn:
            conn.execute("SELECT 1").fetchone()
        break
    except psycopg.OperationalError:
        if time.monotonic() - started > 900:
            raise
        time.sleep(2)
print(while_disabled, "有効に戻してから接続できるまで(秒):", round(time.monotonic() - started, 1))

# COMMAND ----------

if not pool.closed:
    pool.close()
w.postgres.delete_synced_table(name=f"synced_tables/{SYNCED_TABLE}").wait()
with connect(w, app, autocommit=True) as conn:
    print("同期テーブルを消したあとのPostgreSQLのテーブル:", conn.execute("SELECT to_regclass(%s)", (PG_SYNCED,)).fetchone())
    conn.execute(f"DROP TABLE IF EXISTS {PG_SYNCED}")
spark.sql(f"DROP TABLE IF EXISTS {PREVIEW_TABLE}")
w.postgres.delete_project(name=PROJECT).wait()
print([(p.name, p.delete_time) for p in w.postgres.list_projects(show_deleted=True)])
