# Databricks notebook source
# MAGIC %pip install databricks-sdk==0.171.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import pipelines as p

w = WorkspaceClient()

PIPELINE_NAME = "advent2026-ops-ingest"
CATALOG = "advent2026"
SCHEMA = "raw"
TABLE = "trips_live"
# 7日目で接続advent2026_ops_pgから作った外部カタログ。運用DBのデータベースtaxi_opsを指す
FOREIGN_CATALOG = "advent2026_ops"
TAGS = {"project": "advent2026", "day": "08"}

SOURCE = f"{FOREIGN_CATALOG}.public.trips_live"
TARGET = f"{CATALOG}.{SCHEMA}.{TABLE}"


def build_ingestion_definition(
    hard_deletion_interval_seconds: int | None = None,
) -> p.IngestionPipelineDefinition:
    query_based = p.IngestionPipelineDefinitionTableSpecificConfigQueryBasedConnectorConfig(
        # カーソル列は1列だけ
        cursor_columns=["updated_at"],
        # 論理削除された行を取り込み先から消す条件
        deletion_condition="deleted_at IS NOT NULL",
        # 物理削除の検出(Beta)。Noneなら無効
        hard_deletion_sync_min_interval_in_seconds=hard_deletion_interval_seconds,
    )
    return p.IngestionPipelineDefinition(
        # 外部カタログからの取り込み。作成後は変更できない
        ingest_from_uc_foreign_catalog=True,
        objects=[
            p.IngestionConfig(
                table=p.TableSpec(
                    source_catalog=FOREIGN_CATALOG,
                    source_schema="public",
                    source_table="trips_live",
                    destination_catalog=CATALOG,
                    destination_schema=SCHEMA,
                    destination_table=TABLE,
                    table_configuration=p.TableSpecificConfig(
                        primary_keys=["trip_id"],
                        scd_type=p.TableSpecificConfigScdType.SCD_TYPE_1,
                        query_based_connector_config=query_based,
                    ),
                )
            )
        ],
    )


def find_pipeline_id(name: str) -> str | None:
    for info in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
        if info.name == name:
            return info.pipeline_id
    return None


def upsert_pipeline(hard_deletion_interval_seconds: int | None = None) -> str:
    """同じ名前のパイプラインがなければ作り、あれば設定を置き換える。"""
    settings = {
        "name": PIPELINE_NAME,
        "catalog": CATALOG,
        "schema": SCHEMA,
        "serverless": True,
        "tags": TAGS,
        "ingestion_definition": build_ingestion_definition(hard_deletion_interval_seconds),
    }
    pipeline_id = find_pipeline_id(PIPELINE_NAME)
    if pipeline_id is None:
        return w.pipelines.create(**settings).pipeline_id
    # 設定全体を置き換える。作成後でも、hard_deletion_sync_min_interval_in_secondsの変更は受け付けられた
    w.pipelines.update(pipeline_id=pipeline_id, **settings)
    return pipeline_id

# COMMAND ----------

display(spark.sql(f"DESCRIBE TABLE {SOURCE}"))

# COMMAND ----------

pipeline_id = upsert_pipeline()
print(pipeline_id)

# COMMAND ----------

import time

TERMINAL_STATES = {
    p.UpdateInfoState.COMPLETED,
    p.UpdateInfoState.FAILED,
    p.UpdateInfoState.CANCELED,
}


def run_update(pipeline_id: str) -> dict:
    """更新を1回実行し、終わるまで5秒ごとに状態を確かめる。"""
    started = time.monotonic()
    update_id = w.pipelines.start_update(pipeline_id=pipeline_id).update_id
    while True:
        update = w.pipelines.get_update(pipeline_id=pipeline_id, update_id=update_id).update
        if update.state in TERMINAL_STATES:
            break
        time.sleep(5)
    return {
        "update_id": update_id,
        "state": update.state.value,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }


def compare_source_and_target():
    """運用DB(Lakehouse Federation経由)と取り込み先を、trip_idの完全外部結合で照合する。"""
    # NOT EXISTSの相関サブクエリで外部テーブルを何度も参照すると、サーバーレスで
    # IllegalArgumentException(Cannot find column index for attribute)になったので、結合を1回にまとめる
    return spark.sql(f"""
        WITH src AS (SELECT trip_id, fare_amount, updated_at, deleted_at FROM {SOURCE}),
             dst AS (SELECT trip_id, fare_amount, updated_at FROM {TARGET}),
             j AS (
               SELECT s.trip_id AS src_id, s.fare_amount AS src_fare, s.updated_at AS src_updated_at, s.deleted_at,
                      d.trip_id AS dst_id, d.fare_amount AS dst_fare, d.updated_at AS dst_updated_at
               FROM src s FULL OUTER JOIN dst d ON s.trip_id = d.trip_id
             )
        SELECT
          count(src_id) AS src_rows,
          count_if(src_id IS NOT NULL AND deleted_at IS NULL) AS src_live_rows,
          count(dst_id) AS dst_rows,
          -- 運用DBにあり論理削除もされていないのに、取り込み先にない行
          count_if(src_id IS NOT NULL AND deleted_at IS NULL AND dst_id IS NULL) AS missing_in_dst,
          -- 論理削除したのに取り込み先に残っている行
          count_if(src_id IS NOT NULL AND deleted_at IS NOT NULL AND dst_id IS NOT NULL) AS soft_deleted_in_dst,
          -- 運用DBから物理削除したのに取り込み先に残っている行
          count_if(src_id IS NULL AND dst_id IS NOT NULL) AS hard_deleted_in_dst,
          -- 運用DBと料金が違う(更新が反映されていない)行
          count_if(src_id IS NOT NULL AND dst_id IS NOT NULL AND src_fare <> dst_fare) AS stale_in_dst,
          max(src_updated_at) AS src_max_updated_at,
          max(dst_updated_at) AS dst_max_updated_at
        FROM j
    """)


def update_metrics(pipeline_id: str):
    """イベントログから、更新ごとの所要時間と、フローが書いた行数を集計する。"""
    return spark.sql(f"""
        WITH events AS (SELECT * FROM event_log('{pipeline_id}')),
        updates AS (
          SELECT origin.update_id AS update_id,
                 min(timestamp) AS first_event,
                 min(timestamp) FILTER (WHERE details:update_progress.state = 'RUNNING') AS running_at,
                 max(timestamp) FILTER (WHERE details:update_progress.state = 'COMPLETED') AS completed_at,
                 max_by(details:update_progress.state, timestamp) AS final_state
          FROM events
          WHERE event_type = 'update_progress'
          GROUP BY origin.update_id
        ),
        flows AS (
          SELECT origin.update_id AS update_id,
                 sum(coalesce(try_cast(details:flow_progress.metrics.num_output_rows AS BIGINT), 0)) AS num_output_rows,
                 sum(coalesce(try_cast(details:flow_progress.metrics.num_upserted_rows AS BIGINT), 0)) AS num_upserted_rows,
                 sum(coalesce(try_cast(details:flow_progress.metrics.num_deleted_rows AS BIGINT), 0)) AS num_deleted_rows
          FROM events
          WHERE event_type = 'flow_progress' AND origin.flow_name IS NOT NULL
          GROUP BY origin.update_id
        )
        SELECT u.update_id, u.final_state, u.first_event, u.running_at, u.completed_at,
               timestampdiff(SECOND, u.first_event, u.completed_at) AS seconds_to_completed,
               f.num_output_rows, f.num_upserted_rows, f.num_deleted_rows
        FROM updates u LEFT JOIN flows f ON u.update_id = f.update_id
        ORDER BY u.first_event
    """)


def sample_rows():
    """運用DBと取り込み先で、時刻の列の値が同じかを数行だけ見る。"""
    return spark.sql(f"""
        SELECT s.trip_id,
               s.pickup_datetime AS src_pickup_datetime, d.pickup_datetime AS dst_pickup_datetime,
               s.updated_at AS src_updated_at, d.updated_at AS dst_updated_at
        FROM {SOURCE} s JOIN {TARGET} d ON s.trip_id = d.trip_id
        ORDER BY s.trip_id
        LIMIT 5
    """)


def check(pipeline_id: str) -> None:
    """更新を1回実行し、照合とイベントログの集計を表示する。"""
    print(run_update(pipeline_id))
    display(compare_source_and_target())
    display(update_metrics(pipeline_id))

# COMMAND ----------

from datetime import datetime, timezone

import pandas as pd
from databricks.sdk.service import jobs as j

JOB_NAME = "advent2026-ops-ingest-schedule"
EVERY_MINUTE = "0 * * * * ?"  # Quartzのcron式。毎分0秒


def cron(paused: bool) -> j.CronSchedule:
    return j.CronSchedule(
        quartz_cron_expression=EVERY_MINUTE,
        timezone_id="UTC",
        pause_status=j.PauseStatus.PAUSED if paused else j.PauseStatus.UNPAUSED,
    )


def create_schedule_job(pipeline_id: str) -> int:
    for job in w.jobs.list(name=JOB_NAME):
        return job.job_id
    return w.jobs.create(
        name=JOB_NAME,
        tasks=[j.Task(task_key="ingest", pipeline_task=j.PipelineTask(pipeline_id=pipeline_id))],
        schedule=cron(paused=True),
        max_concurrent_runs=1,
        queue=j.QueueSettings(enabled=False),
        performance_target=j.PerformanceTarget.PERFORMANCE_OPTIMIZED,
        tags=TAGS,
    ).job_id


def set_schedule(job_id: int, paused: bool, performance_target: j.PerformanceTarget) -> None:
    w.jobs.update(
        job_id=job_id,
        new_settings=j.JobSettings(schedule=cron(paused), performance_target=performance_target),
    )


def now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def summarize_runs(job_id: int, since_ms: int, until_ms: int) -> pd.DataFrame:
    """期間内に始まったジョブの実行を一覧にし、開始の間隔を足す。"""
    rows = []
    for run in w.jobs.list_runs(job_id=job_id, start_time_from=since_ms, start_time_to=until_ms):
        state = run.state
        rows.append({
            "run_id": run.run_id,
            "start": pd.to_datetime(run.start_time, unit="ms", utc=True),
            "duration_seconds": (run.run_duration or 0) / 1000,
            "life_cycle_state": state.life_cycle_state.value if state and state.life_cycle_state else None,
            "result_state": state.result_state.value if state and state.result_state else None,
            "performance_target": (
                run.effective_performance_target.value if run.effective_performance_target else None
            ),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    df["interval_seconds"] = df["start"].diff().dt.total_seconds()
    return df

# COMMAND ----------

check(pipeline_id)
display(spark.sql(f"DESCRIBE TABLE {TARGET}"))
display(sample_rows())

# COMMAND ----------

# 2回目以降は、手元のコマンドのあとにこのセルを実行する
check(pipeline_id)

# COMMAND ----------

upsert_pipeline(hard_deletion_interval_seconds=60)
check(pipeline_id)

# COMMAND ----------

upsert_pipeline(hard_deletion_interval_seconds=86400)
job_id = create_schedule_job(pipeline_id)
po_from = now_ms()
set_schedule(job_id, paused=False, performance_target=j.PerformanceTarget.PERFORMANCE_OPTIMIZED)

# COMMAND ----------

set_schedule(job_id, paused=False, performance_target=j.PerformanceTarget.STANDARD)

# COMMAND ----------

set_schedule(job_id, paused=True, performance_target=j.PerformanceTarget.STANDARD)
runs = summarize_runs(job_id, po_from, now_ms())
display(runs)
display(
    runs.groupby(["performance_target", "result_state"], dropna=False)
    .agg(
        runs=("run_id", "count"),
        median_duration_seconds=("duration_seconds", "median"),
        median_interval_seconds=("interval_seconds", "median"),
    )
    .reset_index()
)

# COMMAND ----------

# 飛ばされた起動を除き、実行された起動の開始の間隔をモードごとに求める
started = runs[runs["life_cycle_state"] != "SKIPPED"].copy()
started["start_interval_seconds"] = (
    started.groupby("performance_target")["start"].diff().dt.total_seconds()
)
display(
    started.groupby("performance_target")
    .agg(runs=("run_id", "count"), median_start_interval_seconds=("start_interval_seconds", "median"))
    .reset_index()
)

# COMMAND ----------

w.jobs.delete(job_id=job_id)
