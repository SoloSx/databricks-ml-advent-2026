"""バンドルadvent2026のprodの準備と、デプロイのときに渡す値の解決(24日目)。
手元のクローンのルートで、PYTHONPATH=src python -m taxi_demand.bundle_ops <command> の形で実行する。
idsとgrantは人のプロファイルで、champion-versionとbindはGitHub Actionsでサービスプリンシパルとして実行する。"""
from __future__ import annotations

import argparse
import json
import subprocess

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import iam

MODEL_NAME = "advent2026.ml.demand_xgb"
OWNER_GROUP = "advent2026-ml-owners"
JOB_NAME = "advent2026-demand-pipeline"
PIPELINES = {"ops_ingest": "advent2026-ops-ingest", "demand_sdp": "advent2026-demand-sdp"}
ENDPOINT_NAME = "advent2026-demand"
DASHBOARD_NAME = "advent2026 需要予測モニタ"
WAREHOUSE_NAME = "advent2026-wh"
EXPERIMENT_PATH = "/Shared/advent2026/demand-forecast"
# オンラインストアの同期テーブルの同期のパイプライン(11日目)。バンドルの外で、実体化した人の所有で作られる
SYNCED_PIPELINE_PREFIX = "Synced table: advent2026.features."
UC_GRANTS = [
    # 検証の環境なので、カタログ全体に付ける。ALL PRIVILEGESにMANAGEは含まれない
    "GRANT ALL PRIVILEGES ON CATALOG advent2026 TO `{sp}`",
    # 7日目の外部カタログ。接続advent2026_ops_pgのUSE CONNECTIONは付けていないが、
    # サービスプリンシパルで動いたパイプラインadvent2026-ops-ingestの更新は完了した(検証4)
    "GRANT USE CATALOG, USE SCHEMA, SELECT ON CATALOG advent2026_ops TO `{sp}`",
]


def _one(found: list, what: str):
    if len(found) != 1:
        raise RuntimeError(f"{what}が{len(found)}件見つかった")
    return found[0]


def find_ids(w: WorkspaceClient) -> dict[str, tuple[str, str]]:
    """バンドルのキーごとに、(権限のAPIの種類, ID)を返す。devのコピーは名前に接頭辞が付くので拾わない。"""
    ids = {"demand_pipeline": ("jobs", str(_one(list(w.jobs.list(name=JOB_NAME)), JOB_NAME).job_id))}
    for key, name in PIPELINES.items():
        found = [p for p in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'") if p.name == name]
        ids[key] = ("pipelines", _one(found, name).pipeline_id)
    ids["demand"] = ("serving-endpoints", w.serving_endpoints.get(ENDPOINT_NAME).id)
    dashboards = [d for d in w.lakeview.list() if d.display_name == DASHBOARD_NAME]
    ids["demand_monitor"] = ("dashboards", _one(dashboards, DASHBOARD_NAME).dashboard_id)
    return ids


def grant(w: WorkspaceClient, sp: str) -> None:
    """既存のリソースと実験にCAN_MANAGE、同期のパイプラインにCAN_VIEW、ウェアハウスにCAN_USE、
    Unity Catalogの権限を付け、モデルの所有者を移す。"""

    def acl(level: iam.PermissionLevel) -> list[iam.AccessControlRequest]:
        return [iam.AccessControlRequest(service_principal_name=sp, permission_level=level)]

    for key, (object_type, object_id) in find_ids(w).items():
        w.permissions.update(object_type, object_id, access_control_list=acl(iam.PermissionLevel.CAN_MANAGE))
        print("CAN_MANAGE", key, object_type, object_id)
    # publish_onlineが同期テーブルの状態を読むには、同期のパイプラインの閲覧の権限が要る(つまずき4)
    # オンラインストアを作り直すとパイプラインも新しく作られるので、そのあとでgrantを流し直す。見つからなければ何もしない
    for p in w.pipelines.list_pipelines(filter=f"name LIKE '{SYNCED_PIPELINE_PREFIX}%'"):
        w.permissions.update("pipelines", p.pipeline_id, access_control_list=acl(iam.PermissionLevel.CAN_VIEW))
        print("CAN_VIEW", p.name, p.pipeline_id)
    experiment = w.experiments.get_by_name(EXPERIMENT_PATH).experiment
    w.permissions.update(
        "experiments", experiment.experiment_id, access_control_list=acl(iam.PermissionLevel.CAN_MANAGE)
    )
    warehouse = _one([x for x in w.warehouses.list() if x.name == WAREHOUSE_NAME], WAREHOUSE_NAME)
    w.permissions.update("warehouses", warehouse.id, access_control_list=acl(iam.PermissionLevel.CAN_USE))
    for template in UC_GRANTS:
        sql = template.format(sp=sp)
        res = w.statement_execution.execute_statement(statement=sql, warehouse_id=warehouse.id, wait_timeout="30s")
        print(res.status.state, sql, res.status.error)
    # エイリアスの付け替えは登録モデルの所有者に限られるので、自分とサービスプリンシパルが入ったグループに移す
    info = w.registered_models.update(MODEL_NAME, owner=OWNER_GROUP)
    print("owner", info.owner)


def champion_version(w: WorkspaceClient) -> str:
    return str(w.model_versions.get_by_alias(MODEL_NAME, "champion").version)


def bind(w: WorkspaceClient) -> None:
    """既存のリソースをキーに結び付ける。ターゲットは環境変数DATABRICKS_BUNDLE_TARGETで決まる。"""
    for key, (object_type, object_id) in find_ids(w).items():
        # エンドポイントは名前、ダッシュボードはdashboard_idで通った(検証3)
        resource_id = ENDPOINT_NAME if object_type == "serving-endpoints" else object_id
        print("bind", key, resource_id, flush=True)
        subprocess.run(["databricks", "bundle", "deployment", "bind", key, resource_id, "--auto-approve"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ids")
    g = sub.add_parser("grant")
    g.add_argument("--sp", required=True, help="サービスプリンシパルのアプリケーションID")
    sub.add_parser("champion-version")
    sub.add_parser("bind")
    args = parser.parse_args()
    w = WorkspaceClient()
    if args.command == "ids":
        print(json.dumps(find_ids(w), indent=2))
    elif args.command == "grant":
        grant(w, args.sp)
    elif args.command == "champion-version":
        print(champion_version(w))
    else:
        bind(w)


if __name__ == "__main__":
    main()
