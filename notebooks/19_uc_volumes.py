# Databricks notebook source
# MAGIC %pip install "databricks-feature-engineering>=0.18.0" xgboost "databricks-sdk>=0.72.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
import time

import pandas as pd
from pyspark.sql import functions as F

# リポジトリを置いたワークスペースのパス。Git Foldersを扱う後日の記事で移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

# 1日目と同じく、TLCの現地時刻をそのまま扱う
spark.conf.set("spark.sql.session.timeZone", "UTC")

LANDING = "/Volumes/advent2026/raw/landing"
ARTIFACTS = "/Volumes/advent2026/ml/artifacts"
MONTHS = [f"2025-{m:02d}" for m in range(1, 7)]


def run_checks(checks: dict) -> None:
    """操作を順に試し、成否と例外の種類、かかった時間を表示する"""
    for name, check in checks.items():
        started = time.perf_counter()
        try:
            result = check()
            print(f"OK  {name}: {result} ({time.perf_counter() - started:.1f}秒)")
        except Exception as e:
            message = str(e).splitlines()[0] if str(e) else ""
            print(f"NG  {name}: {type(e).__name__}: {message[:200]}")

# COMMAND ----------

spark.sql(
    "CREATE VOLUME IF NOT EXISTS advent2026.raw.landing "
    "COMMENT 'TLCの月次Parquetなど、取り込む前の生ファイルの置き場'"
)
spark.sql(
    "CREATE VOLUME IF NOT EXISTS advent2026.ml.artifacts "
    "COMMENT '評価レポートや図など、モデル検証の成果物'"
)
for volume in ["advent2026.raw.landing", "advent2026.ml.artifacts"]:
    spark.sql(f"ALTER VOLUME {volume} SET TAGS ('project' = 'advent2026', 'day' = '19')")

display(
    spark.sql(
        """
        SELECT volume_schema, volume_name, volume_type, volume_owner, storage_location, created
        FROM advent2026.information_schema.volumes
        WHERE volume_schema IN ('raw', 'ml')
        ORDER BY volume_schema, volume_name
        """
    )
)

# COMMAND ----------

from taxi_demand.data import TLC_MANIFEST, land_tlc_files

landed = pd.DataFrame(land_tlc_files(MONTHS))
display(landed[["path", "bytes", "seconds", "sha256"]])
display(spark.sql(f"LIST '{LANDING}/tlc/yellow'"))

# COMMAND ----------

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient

from taxi_demand.inference_log import score_keys
from taxi_demand.reports import report_dir, save_evaluation_report
from taxi_demand.train import PERIODS

mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()
client = MlflowClient()

MODEL_NAME = "advent2026.ml.demand_xgb"
SOURCE_TABLE = "advent2026.features.zone_hourly_demand"
KEY_COLS = ["zone_id", "pickup_hour"]

mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
start, end = PERIODS["test"]
labels = (
    spark.table(SOURCE_TABLE)
    .where(
        (F.col("pickup_hour") >= F.to_timestamp(F.lit(start)))
        & (F.col("pickup_hour") < F.to_timestamp(F.lit(end)))
    )
    .select(*KEY_COLS, "pickup_count")
)
source_version = spark.sql(f"DESCRIBE HISTORY {SOURCE_TABLE} LIMIT 1").first()["version"]

started = time.perf_counter()
# fe.score_batchは対話のサーバーレスのノートブックでSparkのセッションを止めたので、15日目のscore_keysを使う。
# create_training_setで各行の時刻の特徴量を結合し、登録したモデルの中の内側のモデルで予測する(target_hourも足す)
scored = score_keys(fe, client, labels.select(*KEY_COLS))
scored_pdf = (
    scored.select(*KEY_COLS, "prediction")
    .join(labels, KEY_COLS)
    .orderBy(*KEY_COLS)
    .toPandas()
)
print(f"推論とpandasへの変換: {time.perf_counter() - started:.1f}秒、{len(scored_pdf)}行")

out_dir = report_dir(MODEL_NAME, mv.version, "test_2025-05")
started = time.perf_counter()
report_files = save_evaluation_report(
    scored_pdf,
    out_dir,
    metadata={
        "model_name": MODEL_NAME,
        "model_version": str(mv.version),
        "alias": "champion",
        "run_id": mv.run_id,
        "period": f"{start}/{end}",
        "period_label": "test 2025-05",
        "source_table": SOURCE_TABLE,
        "source_table_version": int(source_version),
    },
)
print(f"レポートの書き出し: {time.perf_counter() - started:.1f}秒")

# 登録モデルのバージョンから、ボリュームのレポートを辿れるようにする
client.set_model_version_tag(MODEL_NAME, mv.version, "eval_report_dir", out_dir)
display(spark.sql(f"LIST '{out_dir}'"))

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
from databricks.sdk.service.workspace import WorkspaceObjectAccessControlRequest, WorkspaceObjectPermissionLevel

w = WorkspaceClient()

# 3日目で作った、権限の確認用のサービスプリンシパルのアプリケーションID
CHECKER_SP = "<application-id>"
READERS = f"`{CHECKER_SP}`"
CHECK_NOTEBOOK = f"{REPO_ROOT}/notebooks/19_volume_permission_check"

STAGES = {
    1: [
        f"GRANT USE CATALOG ON CATALOG advent2026 TO {READERS}",
        f"GRANT USE SCHEMA ON SCHEMA advent2026.raw TO {READERS}",
        f"GRANT USE SCHEMA ON SCHEMA advent2026.ml TO {READERS}",
    ],
    2: [f"GRANT READ VOLUME ON VOLUME advent2026.ml.artifacts TO {READERS}"],
    3: [f"GRANT WRITE VOLUME ON VOLUME advent2026.ml.artifacts TO {READERS}"],
}
REVOKES = [
    f"REVOKE WRITE VOLUME ON VOLUME advent2026.ml.artifacts FROM {READERS}",
    f"REVOKE READ VOLUME ON VOLUME advent2026.ml.artifacts FROM {READERS}",
    f"REVOKE USE SCHEMA ON SCHEMA advent2026.ml FROM {READERS}",
    f"REVOKE USE SCHEMA ON SCHEMA advent2026.raw FROM {READERS}",
    f"REVOKE USE CATALOG ON CATALOG advent2026 FROM {READERS}",
]
GRANT_TARGETS = [
    "CATALOG advent2026",
    "SCHEMA advent2026.raw",
    "SCHEMA advent2026.ml",
    "VOLUME advent2026.raw.landing",
    "VOLUME advent2026.ml.artifacts",
]


def run_sql(statements: list[str]) -> None:
    for statement in statements:
        spark.sql(statement)
        print(statement)


def show_reader_grants() -> None:
    for target in GRANT_TARGETS:
        display(spark.sql(f"SHOW GRANTS {READERS} ON {target}"))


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

# 確認用のノートブックを、サービスプリンシパルの権限で動かすジョブ。読むレポートのディレクトリはStep.6のout_dir
check_job = w.jobs.create(
    name="advent2026-day19-permission-check",
    run_as=jobs.JobRunAs(service_principal_name=CHECKER_SP),
    tasks=[
        jobs.Task(
            task_key="check",
            notebook_task=jobs.NotebookTask(notebook_path=CHECK_NOTEBOOK, base_parameters={"report_dir": out_dir}),
        )
    ],
    tags={"project": "advent2026", "day": "19"},
)


def run_permission_check() -> None:
    run = w.jobs.run_now(job_id=check_job.job_id).result()
    output = json.loads(w.jobs.get_run_output(run_id=run.tasks[0].run_id).notebook_output.result)
    for name, result in output.items():
        print(f"{result[:3]} {name}: {result[4:]}")


print("job_id:", check_job.job_id)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()
ARRIVALS_DIR = f"{LANDING}/arrivals"
os.makedirs(ARRIVALS_DIR, exist_ok=True)

# 使用ポリシーのIDは、設定のCompute > Serverless usage policiesの一覧のPolicy IDの列で確かめる
USAGE_POLICY_ID = "<advent2026-day19のID>"

job = w.jobs.create(
    name="advent2026-landing-arrival",
    tags={"project": "advent2026", "day": "19"},
    max_concurrent_runs=1,
    usage_policy_id=USAGE_POLICY_ID,
    tasks=[
        jobs.Task(
            task_key="list_arrivals",
            # クラスタもenvironment_keyも指定しないノートブックのタスクは、サーバーレスで動く
            notebook_task=jobs.NotebookTask(
                # ワークスペースのノートブックのパスは、拡張子を付けず、先頭の/Workspaceを付けたままで動いた
                notebook_path=f"{REPO_ROOT}/notebooks/19_on_file_arrival",
                source=jobs.Source.WORKSPACE,
                base_parameters={"arrivals_dir": ARRIVALS_DIR},
            ),
        )
    ],
    trigger=jobs.TriggerSettings(
        pause_status=jobs.PauseStatus.UNPAUSED,
        file_arrival=jobs.FileArrivalTriggerConfiguration(
            # SDKのurlの説明は外部ロケーションだけを挙げるが、マネージドボリュームのパスでも作れた
            url=f"{ARRIVALS_DIR}/",
            min_time_between_triggers_seconds=60,
            wait_after_last_change_seconds=60,
        ),
    ),
)
print("job_id:", job.job_id)


def arrival_runs(job_id: int) -> pd.DataFrame:
    """ジョブの実行ごとに、起動の種類、開始時刻、ノートブックが返したファイルの一覧を並べる"""
    rows = []
    for run in w.jobs.list_runs(job_id=job_id, expand_tasks=True):
        try:
            output = json.loads(w.jobs.get_run_output(run_id=run.tasks[0].run_id).notebook_output.result)
        except Exception as e:
            output = {"error": type(e).__name__}
        rows.append(
            {
                "run_id": run.run_id,
                "trigger": run.trigger.value if run.trigger else None,
                "start_time": pd.to_datetime(run.start_time, unit="ms", utc=True),
                "result_state": run.state.result_state.value if run.state and run.state.result_state else None,
                "task_started_at": output.get("task_started_at"),
                "files": [f["path"] for f in output.get("files", [])],
            }
        )
    # 実行が1つもないときも列のある空の表を返す
    columns = ["run_id", "trigger", "start_time", "result_state", "task_started_at", "files"]
    return pd.DataFrame(rows, columns=columns).sort_values("start_time")

# COMMAND ----------

from taxi_demand.data import TRIP_SCHEMA, read_taxi_zones_from_volume, read_yellow_trips_from_volume

HASH_COLUMNS = [*TRIP_SCHEMA, "source_month"]


def fingerprint(df):
    """source_monthごとの行数と、行ごとのxxhash64の合計"""
    return df.groupBy("source_month").agg(
        F.count("*").alias("rows"),
        F.sum(F.xxhash64(*HASH_COLUMNS).cast("decimal(38,0)")).alias("hash_sum"),
    )


started = time.perf_counter()
table_fp = fingerprint(spark.table("advent2026.raw.yellow_trips")).alias("t")
volume_fp = fingerprint(read_yellow_trips_from_volume(spark, MONTHS)).alias("v")
compared = (
    table_fp.join(volume_fp, "source_month", "full_outer")
    .select(
        "source_month",
        F.col("t.rows").alias("table_rows"),
        F.col("v.rows").alias("volume_rows"),
        (F.col("t.hash_sum") == F.col("v.hash_sum")).alias("hash_match"),
    )
    .orderBy("source_month")
    .toPandas()
)
print(f"比較: {time.perf_counter() - started:.1f}秒")
display(compared)

# 片方にしかない月はhash_matchが欠損になり、列がobject型になるのでboolにそろえてから反転する
for month in compared.loc[~compared["hash_match"].fillna(False).astype(bool), "source_month"]:
    table_month = spark.table("advent2026.raw.yellow_trips").where(F.col("source_month") == month)
    volume_month = read_yellow_trips_from_volume(spark, [month])
    print(
        month,
        "テーブルだけ:", table_month.exceptAll(volume_month).count(),
        "ボリュームだけ:", volume_month.exceptAll(table_month).count(),
    )

zones_table = spark.table("advent2026.raw.taxi_zones").toPandas()
zones_volume = read_taxi_zones_from_volume()[zones_table.columns]
key = lambda df: df.astype(str).sort_values("LocationID").reset_index(drop=True)
print("ゾーン表の一致:", key(zones_table).equals(key(zones_volume)))

# COMMAND ----------

# 手元のuploadの出力(JSON)を、ノートブックのウィジェットに貼り付けて比べる
dbutils.widgets.text("local_upload_json", "[]")
local_upload = pd.DataFrame(json.loads(dbutils.widgets.get("local_upload_json")))
local_upload["name"] = local_upload["remote"].str.rsplit("/", n=1).str[-1]

with open(TLC_MANIFEST, "rb") as f:
    manifest = pd.DataFrame(json.load(f)["files"])
manifest["name"] = manifest["path"].str.rsplit("/", n=1).str[-1]

display(
    local_upload.merge(manifest, on="name", suffixes=("_local", "_notebook"))[
        ["name", "local_bytes", "bytes", "sha256_local", "sha256_notebook"]
    ].assign(sha256_match=lambda df: df["sha256_local"] == df["sha256_notebook"])
)

# COMMAND ----------

import io
import zipfile

import matplotlib.pyplot as plt

IO_DIR = f"{ARTIFACTS}/io_check"
os.makedirs(IO_DIR, exist_ok=True)
SAMPLE_PARQUET = f"{LANDING}/tlc/yellow/yellow_tripdata_2025-01.parquet"
sample = pd.DataFrame({"zone_id": [132, 161, 237], "value": [1.0, 2.0, 3.0]})


def append_text():
    path = f"{IO_DIR}/append.txt"
    with open(path, "w") as f:
        f.write("first\n")
    with open(path, "a") as f:
        f.write("second\n")
    with open(path) as f:
        return f.read().splitlines()


def zip_direct():
    path = f"{IO_DIR}/direct.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("sample.csv", sample.to_csv(index=False))
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def zip_via_memory():
    path = f"{IO_DIR}/via_memory.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sample.csv", sample.to_csv(index=False))
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def savefig_direct():
    path = f"{IO_DIR}/direct.png"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)
    return os.path.getsize(path)


def spark_write_csv():
    path = f"{IO_DIR}/spark_csv"
    spark.createDataFrame(sample).write.mode("overwrite").option("header", True).csv(path)
    return sorted(os.listdir(path))


def pandas_to_csv():
    path = f"{IO_DIR}/pandas.csv"
    sample.to_csv(path, index=False)
    return os.path.getsize(path)


run_checks(
    {
        "pandas.read_parquet(landing)": lambda: len(pd.read_parquet(SAMPLE_PARQUET, columns=["PULocationID"])),
        "pandas.read_csv(landing)": lambda: len(pd.read_csv(f"{LANDING}/tlc/misc/taxi_zone_lookup.csv")),
        "spark.read.parquet(landing)": lambda: spark.read.parquet(SAMPLE_PARQUET).count(),
        "SQL parquet.`path`": lambda: spark.sql(
            f"SELECT COUNT(*) AS n FROM parquet.`{SAMPLE_PARQUET}`"
        ).first()["n"],
        "SQL read_files(binaryFile)": lambda: spark.sql(
            f"SELECT * EXCEPT (content), _metadata FROM read_files('{LANDING}/tlc', format => 'binaryFile')"
        ).count(),
        "SQL LIST": lambda: spark.sql(f"LIST '{LANDING}/tlc/yellow'").count(),
        "dbutils.fs.ls": lambda: len(dbutils.fs.ls(f"{LANDING}/tlc/yellow")),
        "pandas.to_csv(artifacts)": pandas_to_csv,
        "spark.write.csv(artifacts)": spark_write_csv,
        "matplotlib.savefig(artifacts)": savefig_direct,
        "open(mode='a')で追記": append_text,
        "zipfileで直接書く": zip_direct,
        "zipfileをメモリで作って1回で書く": zip_via_memory,
        "os.listdir(/Volumes/advent2026)": lambda: os.listdir("/Volumes/advent2026"),
    }
)

# COMMAND ----------

run_sql(REVOKES)
show_reader_grants()
run_permission_check()

# COMMAND ----------

run_sql(STAGES[1])
show_reader_grants()
run_permission_check()

# COMMAND ----------

run_sql(STAGES[2])
show_reader_grants()
run_permission_check()

# COMMAND ----------

run_sql(STAGES[3])
show_reader_grants()
run_permission_check()

# COMMAND ----------

# 5分以上あけて d
from datetime import datetime, timezone

dbutils.fs.cp(f"{LANDING}/tlc/misc/taxi_zone_lookup.csv", f"{ARRIVALS_DIR}/d/taxi_zone_lookup.csv")
print("d finished_at:", datetime.now(timezone.utc).isoformat(timespec="milliseconds"))

# COMMAND ----------

# すべてのシナリオから5分以上たってから
display(arrival_runs(job.job_id))

# COMMAND ----------

w.jobs.delete(job_id=job.job_id)
w.jobs.delete(job_id=check_job.job_id)
# 確認用のノートブックに直接付けた権限(サービスプリンシパルのCAN_RUN)を外す。所有者と管理者の権限は親のフォルダから継承している
w.workspace.set_permissions(workspace_object_type="notebooks", workspace_object_id=str(notebook_id), access_control_list=[])
for path in [f"{LANDING}/upload_test", f"{LANDING}/arrivals", f"{ARTIFACTS}/io_check", f"{ARTIFACTS}/permission_check"]:
    if os.path.exists(path):
        dbutils.fs.rm(path, True)
run_sql(REVOKES)
show_reader_grants()
display(spark.sql(f"LIST '{LANDING}'"))
display(spark.sql(f"LIST '{ARTIFACTS}'"))
