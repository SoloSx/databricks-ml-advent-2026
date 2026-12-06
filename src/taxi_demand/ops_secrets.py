"""20日目: シークレットスコープadvent2026、運用DBのパスワード、再生のジョブを手元のMacから操作する。

  export PGHOST=<rds-endpoint> PG_ADMIN_PASSWORD=... PG_READER_PASSWORD=...
  PYTHONPATH=src python -m taxi_demand.ops_secrets setup
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import time
from datetime import datetime, timezone

import psycopg
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import compute
from databricks.sdk.service import jobs as j
from databricks.sdk.service.workspace import (
    AclPermission,
    WorkspaceObjectAccessControlRequest,
    WorkspaceObjectPermissionLevel,
)
from psycopg import sql

SCOPE = "advent2026"
# 3日目で作った、権限の確認用のサービスプリンシパルのアプリケーションID(管理者ではない)
CHECKER_SP = "<application-id>"
CHECK_JOB_NAME = "advent2026-day20-acl-check"
ROLES = {  # 引数の名前: (運用DBのユーザー, シークレットのキー)
    "writer": ("replay_writer", "ops-db-writer-password"),
    "reader": ("databricks_reader", "ops-db-reader-password"),
}
PROBE_KEY = "serving-probe-token"
JOB_NAME = "advent2026-ops-replay"
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}")


def fingerprint(value: str) -> str:
    """値の代わりに表示する、SHA-256の先頭12桁。"""
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def admin_connect() -> psycopg.Connection:
    """7日目のマスターユーザーで接続する。このパスワードはスコープに入れない。"""
    return psycopg.connect(
        host=os.environ["PGHOST"], port=5432, dbname="taxi_ops", user="postgres_admin",
        password=os.environ["PG_ADMIN_PASSWORD"], sslmode="require", autocommit=True,
    )


def put_value(w: WorkspaceClient, key: str, value: str) -> None:
    w.secrets.put_secret(scope=SCOPE, key=key, string_value=value)
    log(f"put {key} fingerprint={fingerprint(value)}")


def setup(w: WorkspaceClient) -> None:
    if SCOPE not in {s.name for s in w.secrets.list_scopes()}:
        w.secrets.create_scope(scope=SCOPE)  # 作成したユーザーにMANAGEが付く
    writer_password = secrets.token_urlsafe(24)
    with admin_connect() as conn:
        if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'replay_writer'").fetchone() is None:
            conn.execute("CREATE ROLE replay_writer LOGIN")
        conn.execute(sql.SQL("ALTER ROLE replay_writer WITH PASSWORD {}").format(sql.Literal(writer_password)))
        conn.execute("GRANT CONNECT, TEMPORARY ON DATABASE taxi_ops TO replay_writer")
        conn.execute("GRANT USAGE ON SCHEMA public TO replay_writer")
        conn.execute("GRANT SELECT, INSERT ON public.trips_live TO replay_writer")
    put_value(w, ROLES["writer"][1], writer_password)
    put_value(w, ROLES["reader"][1], os.environ["PG_READER_PASSWORD"])  # 7日目で決めた値をそのまま入れる
    put_value(w, PROBE_KEY, secrets.token_urlsafe(24))  # 検証だけに使うダミーの値
    for meta in w.secrets.list_secrets(scope=SCOPE):
        log(f"secret {meta.key} last_updated_ms={meta.last_updated_timestamp}")


def apply_db(w: WorkspaceClient, role_arg: str) -> None:
    """スコープにあるパスワードを運用DBに反映する。APIで読んだ値は伏せ字にならないので表示しない。"""
    role, key = ROLES[role_arg]
    password = w.dbutils.secrets.get(scope=SCOPE, key=key)
    with admin_connect() as conn:
        conn.execute(
            sql.SQL("ALTER ROLE {} WITH PASSWORD {}").format(sql.Identifier(role), sql.Literal(password))
        )
    log(f"applied {key} to {role} fingerprint={fingerprint(password)}")


def grant_checker(w: WorkspaceClient, permission: str) -> None:
    if permission != "NONE":
        w.secrets.put_acl(scope=SCOPE, principal=CHECKER_SP, permission=AclPermission(permission))
    elif any(a.principal == CHECKER_SP for a in w.secrets.list_acls(scope=SCOPE)):
        w.secrets.delete_acl(scope=SCOPE, principal=CHECKER_SP)
    for acl in w.secrets.list_acls(scope=SCOPE):
        log(f"acl {acl.principal} {acl.permission.value}")


def check_acl(w: WorkspaceClient, stage: str) -> None:
    """削除の確認用のキーを作り、確認用のノートブックをサービスプリンシパルの権限で実行して、結果を表示する。"""
    w.secrets.put_secret(scope=SCOPE, key="acl-check", string_value="dummy")
    notebook = f"{REPO_ROOT}/notebooks/20_secret_acl_check"
    w.workspace.update_permissions(
        workspace_object_type="notebooks",
        workspace_object_id=str(w.workspace.get_status(notebook).object_id),
        access_control_list=[WorkspaceObjectAccessControlRequest(
            service_principal_name=CHECKER_SP, permission_level=WorkspaceObjectPermissionLevel.CAN_RUN,
        )],
    )
    found = list(w.jobs.list(name=CHECK_JOB_NAME))
    job_id = found[0].job_id if found else w.jobs.create(
        name=CHECK_JOB_NAME,
        run_as=j.JobRunAs(service_principal_name=CHECKER_SP),  # ジョブはRun asの権限で動く
        tasks=[j.Task(task_key="check", notebook_task=j.NotebookTask(
            notebook_path=notebook, source=j.Source.WORKSPACE,
        ))],
        tags={"project": "advent2026", "day": "20"},
    ).job_id
    run = w.jobs.run_now_and_wait(job_id=job_id, notebook_params={"stage": stage})
    out = w.jobs.get_run_output(run_id=run.tasks[0].run_id)
    for row in json.loads(out.notebook_output.result):
        log(f"{row['stage']} {row['operation']}: {row['result']} {row['detail']}")


def cleanup_check(w: WorkspaceClient) -> None:
    """検証1で作ったキー、ジョブ、ノートブックに直接付けた権限を消す。"""
    if any(m.key == "acl-check" for m in w.secrets.list_secrets(scope=SCOPE)):
        w.secrets.delete_secret(scope=SCOPE, key="acl-check")
    for job in w.jobs.list(name=CHECK_JOB_NAME):
        w.jobs.delete(job_id=job.job_id)
    notebook = f"{REPO_ROOT}/notebooks/20_secret_acl_check"
    w.workspace.set_permissions(  # 直接付けた権限を外し、フォルダから継承する権限だけにする
        workspace_object_type="notebooks",
        workspace_object_id=str(w.workspace.get_status(notebook).object_id),
        access_control_list=[],
    )


def job_id_of(w: WorkspaceClient) -> int | None:
    found = list(w.jobs.list(name=JOB_NAME))
    return found[0].job_id if found else None


def create_job(w: WorkspaceClient, pg_host: str, usage_policy_id: str) -> None:
    job = w.jobs.create(
        name=JOB_NAME,
        tasks=[j.Task(
            task_key="replay",
            notebook_task=j.NotebookTask(
                notebook_path=f"{REPO_ROOT}/notebooks/20_replay_job", source=j.Source.WORKSPACE,
            ),
            environment_key="replay",
            max_retries=0,  # 認証の失敗を検証で見るので再試行しない
        )],
        environments=[j.JobEnvironment(environment_key="replay", spec=compute.Environment(
            environment_version="6", dependencies=["psycopg[binary]>=3.2"],
        ))],
        parameters=[
            j.JobParameterDefinition(name="pg_host", default=pg_host),
            j.JobParameterDefinition(name="pg_user", default="replay_writer"),
            j.JobParameterDefinition(name="hours", default="1"),
        ],
        max_concurrent_runs=1,
        usage_policy_id=usage_policy_id,
        tags={"project": "advent2026", "day": "20"},
    )
    log(f"created job_id={job.job_id}")


def run_job(w: WorkspaceClient, label: str) -> None:
    started = time.time()
    run_id = w.jobs.run_now(job_id=job_id_of(w)).response.run_id
    while True:
        r = w.jobs.get_run(run_id=run_id)
        if r.state.life_cycle_state.value in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            break
        time.sleep(10)
    out = w.jobs.get_run_output(run_id=r.tasks[0].run_id)
    result = out.notebook_output.result if out.notebook_output else None
    error = out.error.splitlines()[0][:200] if out.error else None
    state = r.state.result_state.value if r.state.result_state else None
    log(f"{label} run_id={run_id} state={state} elapsed_s={time.time() - started:.0f} result={result} error={error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="シークレットスコープadvent2026と運用DBのパスワード、再生のジョブ")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("setup", "put-probe", "delete-probe", "delete-job", "cleanup-check"):
        sub.add_parser(name)
    for name in ("put-password", "apply-db"):
        sub.add_parser(name).add_argument("--role", choices=sorted(ROLES), required=True)
    sub.add_parser("grant-checker").add_argument("--permission", choices=["NONE", "READ", "WRITE"], required=True)
    sub.add_parser("check-acl").add_argument("--stage", choices=["none", "read", "write"], required=True)
    p = sub.add_parser("create-job")
    p.add_argument("--pg-host", required=True)
    p.add_argument("--usage-policy-id", required=True)  # サーバーレスの使用ポリシーadvent2026-day20
    sub.add_parser("run-job").add_argument("--label", required=True)
    args = parser.parse_args()

    w = WorkspaceClient()
    if args.command == "setup":
        setup(w)
    elif args.command == "put-password":  # スコープだけを新しい値にする。運用DBは古いまま
        put_value(w, ROLES[args.role][1], secrets.token_urlsafe(24))
    elif args.command == "apply-db":
        apply_db(w, args.role)
    elif args.command == "put-probe":
        put_value(w, PROBE_KEY, secrets.token_urlsafe(24))
    elif args.command == "delete-probe":
        w.secrets.delete_secret(scope=SCOPE, key=PROBE_KEY)
    elif args.command == "grant-checker":
        grant_checker(w, args.permission)
    elif args.command == "check-acl":
        check_acl(w, args.stage)
    elif args.command == "cleanup-check":
        cleanup_check(w)
    elif args.command == "create-job":
        create_job(w, args.pg_host, args.usage_policy_id)
    elif args.command == "run-job":
        run_job(w, args.label)
    else:
        w.jobs.delete(job_id=job_id_of(w))


if __name__ == "__main__":
    main()
