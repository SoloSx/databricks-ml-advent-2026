"""ジョブadvent2026-demand-pipelineの定義、作成、実行、修復、計測。手元のMacから実行する。"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import OperationFailed
from databricks.sdk.service import compute
from databricks.sdk.service import jobs as j

JOB_NAME = "advent2026-demand-pipeline"
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
ENV_KEY = "demand_ml"
HOURLY_AT_05 = "0 5 * * * ?"  # Quartzのcron式。毎時5分0秒
JOB_PARAMETERS = {
    "as_of_override": "",  # 空ならadvent2026.raw.trips_liveから決める
    "replay_start": "2025-06-01 00:00:00",
    "train_start": "2025-01-08 00:00:00",
    "eval_hours": "168",
    "min_mae_improvement": "0",
    "online_wait_minutes": "45",
    "fail_task": "",  # 修復実行の検証で、失敗させるタスク名を入れる
}
AS_OF = "{{tasks.features.values.as_of}}"
NO_RETRY = {"max_retries": 0, "disable_auto_optimization": True}


def pipeline_task(w: WorkspaceClient, task_key: str, name: str, depends_on: list[str]) -> j.Task:
    found = [p for p in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'") if p.name == name]
    if len(found) != 1:
        raise RuntimeError(f"パイプライン{name}が{len(found)}件見つかった")
    return j.Task(
        task_key=task_key,
        depends_on=[j.TaskDependency(task_key=d) for d in depends_on],
        pipeline_task=j.PipelineTask(pipeline_id=found[0].pipeline_id),
    )


def notebook_task(task_key: str, depends_on: list, parameters: dict | None = None, **kwargs) -> j.Task:
    """notebooks/14_<task_key>を、ジョブの環境ENV_KEYのサーバーレスで動かすタスク。"""
    return j.Task(
        task_key=task_key,
        depends_on=[d if isinstance(d, j.TaskDependency) else j.TaskDependency(task_key=d) for d in depends_on],
        notebook_task=j.NotebookTask(
            notebook_path=f"{REPO_ROOT}/notebooks/14_{task_key}",
            source=j.Source.WORKSPACE,
            base_parameters={"job_run_id": "{{job.run_id}}", **(parameters or {})},
        ),
        environment_key=ENV_KEY,
        **kwargs,
    )


def build_settings(w: WorkspaceClient, usage_policy_id: str | None) -> j.JobSettings:
    tasks = [
        pipeline_task(w, "ingest", "advent2026-ops-ingest", []),
        pipeline_task(w, "transform", "advent2026-demand-sdp", ["ingest"]),
        notebook_task("features", ["transform"], {"trigger_time": "{{job.trigger.time.iso_datetime}}"}),
        notebook_task("train", ["features"], {"as_of": AS_OF, "trigger_type": "{{job.trigger.type}}"}, **NO_RETRY),
        notebook_task("evaluate", ["train"], {
            "as_of": "{{tasks.train.values.as_of}}",
            "challenger_version": "{{tasks.train.values.challenger_version}}",
            "train_run_id": "{{tasks.train.values.train_run_id}}",
        }),
        j.Task(
            task_key="is_better_check",
            depends_on=[j.TaskDependency(task_key="evaluate")],
            condition_task=j.ConditionTask(
                op=j.ConditionTaskOp.EQUAL_TO, left="{{tasks.evaluate.values.is_better}}", right="true",
            ),
        ),
        notebook_task("promote", [j.TaskDependency(task_key="is_better_check", outcome="true")], {
            "champion_version": "{{tasks.evaluate.values.champion_version}}",
            "challenger_version": "{{tasks.evaluate.values.challenger_version}}",
        }),
        # promoteが除外されても動くよう、毎回動くevaluateにも依存させ、Run ifをNONE_FAILEDにする
        # (ALL_SUCCESSでは、promoteが除外されるとbatch_predictも除外された。つまずき2)
        notebook_task(
            "batch_predict",
            ["evaluate", "promote"],
            {"as_of": "{{tasks.evaluate.values.as_of}}", "repair_count": "{{job.repair_count}}"},
            run_if=j.RunIf.NONE_FAILED,
            **NO_RETRY,
        ),
        notebook_task("publish_online", ["features"], {
            "source_commit_ts": "{{tasks.features.values.source_commit_ts}}",
            "rows_changed": "{{tasks.features.values.rows_changed}}",
        }, timeout_seconds=3600),
    ]
    environment = j.JobEnvironment(environment_key=ENV_KEY, spec=compute.Environment(
        environment_version="6",
        dependencies=[
            "databricks-feature-engineering>=0.18.0",
            "mlflow>=3.0",
            "xgboost==3.4.1",  # 3日目と12日目でモデルに記録されたxgboostの版
            # list_materialized_featuresを使うため。確かめたソースの版
            # databricks-feature-engineering 0.18.0〜0.18.4はdatabricks-sdk<1を求めるので、この指定と両立する
            "databricks-sdk>=0.171.0",
        ],
    ))
    return j.JobSettings(
        name=JOB_NAME,
        tasks=tasks,
        parameters=[j.JobParameterDefinition(name=k, default=v) for k, v in JOB_PARAMETERS.items()],
        environments=[environment],
        schedule=j.CronSchedule(
            quartz_cron_expression=HOURLY_AT_05, timezone_id="UTC", pause_status=j.PauseStatus.PAUSED,
        ),
        max_concurrent_runs=1,
        queue=j.QueueSettings(enabled=True),
        performance_target=j.PerformanceTarget.PERFORMANCE_OPTIMIZED,
        usage_policy_id=usage_policy_id,
        tags={"project": "advent2026", "day": "14"},
        timeout_seconds=3 * 3600,
        email_notifications=j.JobEmailNotifications(on_failure=["<email-address>"]),
    )


def get_job_id(w: WorkspaceClient) -> int | None:
    found = list(w.jobs.list(name=JOB_NAME))
    if len(found) > 1:
        raise RuntimeError(f"{JOB_NAME}が{len(found)}件ある")
    return found[0].job_id if found else None


def upsert_job(w: WorkspaceClient, settings: j.JobSettings) -> int:
    job_id = get_job_id(w)
    if job_id is not None:
        w.jobs.reset(job_id=job_id, new_settings=settings)  # 設定全体を置き換える
        return job_id
    fields = {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings)}
    return w.jobs.create(**{k: v for k, v in fields.items() if v is not None}).job_id


def _ts(ms):
    return pd.to_datetime(ms, unit="ms", utc=True) if ms else None


def _sec(ms):
    return round(ms / 1000, 1) if ms is not None else None


def _state(state: j.RunState | None) -> str | None:
    value = state and (state.result_state or state.life_cycle_state)
    return value.value if value else None


def task_outputs(w: WorkspaceClient, run: j.Run) -> dict[str, dict]:
    """成功したノートブックのタスクの終了値(タスク値と同じ内容のJSON)。
    実行を取得するAPIの応答には、動的な値の参照を解決したパラメータもタスク値も入っていなかったので、終了値から読む。"""
    out = {}
    for t in run.tasks or []:
        if t.notebook_task and t.run_id and t.state and t.state.result_state == j.RunResultState.SUCCESS:
            output = w.jobs.get_run_output(run_id=t.run_id).notebook_output
            if output and output.result:
                out[t.task_key] = json.loads(output.result)
    return out


def report(w: WorkspaceClient, run_id: int) -> None:
    run = w.jobs.get_run(run_id=run_id, include_history=True)
    outputs = task_outputs(w, run)
    print(json.dumps({
        "run_id": run.run_id,
        "trigger": getattr(run.trigger, "value", None),
        "result": _state(run.state),
        "start": str(_ts(run.start_time)),
        "queue_s": _sec(run.queue_duration),
        "run_s": _sec(run.run_duration),
        "performance_target": getattr(run.effective_performance_target, "value", None),
        # 上書きしなかったパラメータはvalueが空で返るので、既定値を出す
        "job_parameters": {p.name: p.value if p.value is not None else p.default for p in run.job_parameters or []},
        "repair_history": [
            {"type": getattr(h.type, "value", None), "id": h.id, "result": _state(h.state),
             "start": str(_ts(h.start_time)), "end": str(_ts(h.end_time)), "task_run_ids": h.task_run_ids}
            for h in run.repair_history or []
        ],
    }, ensure_ascii=False, indent=2))
    rows = [{
        "task_key": t.task_key, "task_run_id": t.run_id, "result": _state(t.state),
        "outcome": t.condition_task.outcome if t.condition_task else None, "start": _ts(t.start_time),
        "queue_s": _sec(t.queue_duration), "setup_s": _sec(t.setup_duration),
        "execution_s": _sec(t.execution_duration), "cleanup_s": _sec(t.cleanup_duration),
        "run_s": _sec(t.run_duration), "values": json.dumps(outputs.get(t.task_key, {}), ensure_ascii=False),
    } for t in run.tasks or []]
    with pd.option_context("display.max_columns", None, "display.width", 300, "display.max_colwidth", 200):
        print(pd.DataFrame(rows).to_string(index=False))


def repair(w: WorkspaceClient, run_id: int, params: dict[str, str]) -> None:
    history = w.jobs.get_run(run_id=run_id, include_history=True).repair_history or []
    repair_ids = [h.id for h in history if h.type == j.RepairHistoryItemType.REPAIR]
    repair_id = w.jobs.repair_run(
        run_id=run_id,
        rerun_all_failed_tasks=True,
        job_parameters=params or None,
        latest_repair_id=repair_ids[-1] if repair_ids else None,
    ).response.repair_id
    while True:  # 修復は元の実行の中で動くので、修復の履歴に終了時刻が入るまで待つ
        history = w.jobs.get_run(run_id=run_id, include_history=True).repair_history or []
        item = next((h for h in history if h.id == repair_id), None)
        if item and item.end_time:
            print({"repair_id": repair_id, "result": _state(item.state)})
            return
        time.sleep(15)


def schedule_runs(w: WorkspaceClient, job_id: int, since_minutes: int) -> pd.DataFrame:
    """期間内に始まった実行の、予定時刻(trigger_time)、開始、キューの待ち、as_of。"""
    since_ms = int((datetime.now(timezone.utc) - timedelta(minutes=since_minutes)).timestamp() * 1000)
    rows = []
    for base in w.jobs.list_runs(job_id=job_id, start_time_from=since_ms):
        run = w.jobs.get_run(run_id=base.run_id)
        features = task_outputs(w, run).get("features", {})
        rows.append({
            "run_id": run.run_id, "trigger": getattr(run.trigger, "value", None),
            "trigger_time": features.get("trigger_time"), "start": _ts(run.start_time),
            "queue_s": _sec(run.queue_duration), "run_s": _sec(run.run_duration),
            "as_of": features.get("as_of"), "result": _state(run.state),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{JOB_NAME}の作成、実行、修復、計測")
    parser.add_argument("command", choices=["create", "run", "report", "repair", "schedule", "runs"])
    parser.add_argument("run_id", nargs="?", type=int, help="reportとrepairで使う")
    parser.add_argument("--param", action="append", default=[], help="ジョブのパラメータの上書き。key=value")
    parser.add_argument("--usage-policy-id")
    parser.add_argument("--cron", default=HOURLY_AT_05)
    parser.add_argument("--unpause", action="store_true", help="scheduleで一時停止を解除する。省略時は一時停止")
    parser.add_argument("--since-minutes", type=int, default=120)
    args = parser.parse_args()
    params = dict(p.split("=", 1) for p in args.param)

    w = WorkspaceClient()
    if args.command == "create":
        print(f"job_id={upsert_job(w, build_settings(w, args.usage_policy_id))}")
        return
    job_id = get_job_id(w)
    if args.command == "run":
        waiter = w.jobs.run_now(job_id=job_id, job_parameters=params or None)
        print(f"run_id={waiter.run_id}")
        try:
            w.jobs.wait_get_run_job_terminated_or_skipped(run_id=waiter.run_id, timeout=timedelta(hours=3))
        except OperationFailed as e:  # タスクが失敗した実行では、待つ関数が例外を投げる
            print(e)
        run = w.jobs.get_run(run_id=waiter.run_id)
        print(_state(run.state), run.run_page_url)
    elif args.command == "report":
        report(w, args.run_id)
    elif args.command == "repair":
        repair(w, args.run_id, params)
    elif args.command == "schedule":
        pause = j.PauseStatus.UNPAUSED if args.unpause else j.PauseStatus.PAUSED
        w.jobs.update(job_id=job_id, new_settings=j.JobSettings(schedule=j.CronSchedule(
            quartz_cron_expression=args.cron, timezone_id="UTC", pause_status=pause,
        )))
    elif args.command == "runs":
        print(schedule_runs(w, job_id, args.since_minutes).to_string(index=False))


if __name__ == "__main__":
    main()
