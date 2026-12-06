"""advent2026-whの作成と接続"""
from databricks import sql as dbsql
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import sql as sql_service

WAREHOUSE_NAME = "advent2026-wh"


def find_warehouse(w: WorkspaceClient):
    """名前が一致するウェアハウスを返す。なければNone。"""
    for wh in w.warehouses.list():
        if wh.name == WAREHOUSE_NAME:
            return wh
    return None


def create_warehouse(w: WorkspaceClient):
    existing = find_warehouse(w)
    if existing is not None:
        return w.warehouses.get(id=existing.id)
    return w.warehouses.create(
        name=WAREHOUSE_NAME,
        cluster_size="2X-Small",
        min_num_clusters=1,
        max_num_clusters=1,
        auto_stop_mins=5,  # 指定しないとAPIの既定の120分になる
        enable_serverless_compute=True,
        enable_photon=True,
        warehouse_type=sql_service.CreateWarehouseRequestWarehouseType.PRO,
        tags=sql_service.EndpointTags(
            custom_tags=[
                sql_service.EndpointTagPair(key="project", value="advent2026"),
                sql_service.EndpointTagPair(key="day", value="05"),
            ]
        ),
    ).result()  # RUNNINGになるまで待つ


def connect(w: WorkspaceClient, info, **kwargs):
    """w.warehouses.getの戻り値から接続を作る。"""
    return dbsql.connect(
        server_hostname=info.odbc_params.hostname,
        http_path=info.odbc_params.path,
        credentials_provider=lambda: w.config.authenticate,
        **kwargs,
    )


if __name__ == "__main__":
    w = WorkspaceClient()
    info = create_warehouse(w)
    print(info.id, info.state, info.cluster_size, info.auto_stop_mins, info.enable_serverless_compute)
