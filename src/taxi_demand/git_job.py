"""ジョブadvent2026-demand-pipelineのノートブックのタスクを、GitHubのリポジトリから読むように切り替えて計測する(21日目)。
手元のクローンのルートで、PYTHONPATH=src python -m taxi_demand.git_job ... の形で実行する。"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import timedelta
from pathlib import PurePosixPath

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs as j

from taxi_demand import demand_job
from taxi_demand.fingerprint import PACKAGE_DIR, fingerprint
from taxi_demand.git_folders import folder_status

GIT_URL = "https://github.com/<github-user>/databricks-ml-advent-2026"
MAIN_GIT_FOLDER = demand_job.REPO_ROOT  # 14日目と同じパス。21日目からはmainのGit folder
SOURCE_INFO = "source_info"


def source_info_task(git: bool) -> j.Task:
    path = "notebooks/21_source_info.py" if git else f"{MAIN_GIT_FOLDER}/notebooks/21_source_info"
    return j.Task(
        task_key=SOURCE_INFO,
        notebook_task=j.NotebookTask(
            notebook_path=path,  # Gitソースでは拡張子.pyを付けた(付けない形は試していない)
            source=j.Source.GIT if git else j.Source.WORKSPACE,
            base_parameters={"job_run_id": "{{job.run_id}}"},
        ),
        environment_key=demand_job.ENV_KEY,
        max_retries=0,
    )


def to_git(task: j.Task) -> j.Task:
    nb = task.notebook_task
    if nb is not None:
        name = PurePosixPath(nb.notebook_path).name  # 14_featuresなど
        nb.notebook_path = f"notebooks/{name}.py"
        nb.source = j.Source.GIT
    return task


def build(w: WorkspaceClient, usage_policy_id: str, ref_type: str | None, ref: str | None) -> j.JobSettings:
    settings = demand_job.build_settings(w, usage_policy_id)
    if ref_type is None:
        settings.tasks.append(source_info_task(git=False))
        return settings
    settings.git_source = j.GitSource(
        git_url=GIT_URL,
        git_provider=j.GitProvider.GIT_HUB,
        **{f"git_{ref_type}": ref},  # git_branch、git_tag、git_commitのどれか1つ
    )
    settings.tasks = [to_git(t) for t in settings.tasks] + [source_info_task(git=True)]
    return settings


def expected_fingerprint(commit: str) -> str:
    """手元のクローンで、そのコミットのsrc/taxi_demandの指紋を計算する。"""
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, PACKAGE_DIR],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    files = {
        name: subprocess.run(["git", "show", f"{commit}:{name}"], capture_output=True, check=True).stdout
        for name in names
        if name.endswith(".py")
    }
    return fingerprint(files)


def report(w: WorkspaceClient, run_id: int) -> None:
    run = w.jobs.get_run(run_id=run_id)
    # ジョブの実行のgit_sourceが空で、タスクの実行のgit_sourceにだけ使ったコミットが入ることがある(つまずき2)
    found = [s for s in [run.git_source, *(t.git_source for t in run.tasks or [])] if s and s.git_snapshot]
    gs = found[0] if found else None
    used = gs.git_snapshot.used_commit if gs else None
    summary = {
        "run_id": run.run_id,
        "result": demand_job._state(run.state),
        "ref": {k: v for k, v in (gs.as_dict() if gs else {}).items() if k in ("git_branch", "git_tag", "git_commit")},
        "used_commit": used,
        "run_as": w.jobs.get(run.job_id).run_as_user_name,
        "tasks": [],
    }
    train_run_id = None
    for t in run.tasks or []:
        snapshot = t.git_source.git_snapshot if t.git_source else None
        summary["tasks"].append({
            "task_key": t.task_key,
            "result": demand_job._state(t.state),
            "task_used_commit": snapshot.used_commit if snapshot else None,
        })
        if t.task_key == "train" and t.state and t.state.result_state == j.RunResultState.SUCCESS:
            output = w.jobs.get_run_output(run_id=t.run_id).notebook_output  # trainの終了値(14日目)
            train_run_id = json.loads(output.result).get("train_run_id") if output and output.result else None
        if t.task_key == SOURCE_INFO and t.state and t.state.result_state == j.RunResultState.SUCCESS:
            output = w.jobs.get_run_output(run_id=t.run_id).notebook_output
            info = json.loads(output.result) if output and output.result else {}
            base = used or folder_status(w, MAIN_GIT_FOLDER)["head_commit_id"]
            info["compared_with"] = base
            info["fingerprint_matches"] = info.get("fingerprint") == expected_fingerprint(base)
            summary["source_info"] = info
    if train_run_id:
        tags = w.experiments.get_run(run_id=train_run_id).run.data.tags or []
        summary["train_run_git_tags"] = {tag.key: tag.value for tag in tags if "git" in tag.key.lower()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=f"{demand_job.JOB_NAME}のGitソースへの切り替えと計測")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("apply")
    p.add_argument("--usage-policy-id", required=True)
    ref = p.add_mutually_exclusive_group(required=True)
    ref.add_argument("--workspace", action="store_true", help="14日目と同じくワークスペースのパスを参照する")
    ref.add_argument("--branch")
    ref.add_argument("--tag")
    ref.add_argument("--commit")
    sub.add_parser("source-info")
    p = sub.add_parser("run")
    p.add_argument("--param", action="append", default=[], help="ジョブのパラメータの上書き。key=value")
    p = sub.add_parser("report")
    p.add_argument("run_id", type=int)
    args = parser.parse_args()

    w = WorkspaceClient()
    if args.command == "apply":
        ref_type = next((k for k in ("branch", "tag", "commit") if getattr(args, k)), None)
        settings = build(w, args.usage_policy_id, ref_type, getattr(args, ref_type) if ref_type else None)
        # 14日目のupsert_jobはjobs.resetで設定全体を置き換える。スケジュールは一時停止のまま
        print(f"job_id={demand_job.upsert_job(w, settings)}")
        return
    job_id = demand_job.get_job_id(w)
    if job_id is None:
        raise SystemExit(f"{demand_job.JOB_NAME}がない")
    subprocess.run(["git", "fetch", "--tags", "origin"], check=True)
    if args.command == "source-info":
        waiter = w.jobs.run_now(job_id=job_id, only=[SOURCE_INFO])
        print(f"run_id={waiter.run_id}")
        w.jobs.wait_get_run_job_terminated_or_skipped(run_id=waiter.run_id, timeout=timedelta(minutes=30))
        run_id = waiter.run_id
    elif args.command == "run":
        params = dict(p.split("=", 1) for p in args.param)
        waiter = w.jobs.run_now(job_id=job_id, job_parameters=params or None)
        print(f"run_id={waiter.run_id}")
        w.jobs.wait_get_run_job_terminated_or_skipped(run_id=waiter.run_id, timeout=timedelta(hours=3))
        run_id = waiter.run_id
    else:
        run_id = args.run_id
    report(w, run_id)


if __name__ == "__main__":
    main()
