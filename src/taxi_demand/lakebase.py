"""Lakebaseのエンドポイントを探し、Databricksのアイデンティティ(OAuthトークン)で接続する"""
from __future__ import annotations

import time
from dataclasses import dataclass

import psycopg
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.postgres import EndpointType
from google.protobuf.duration_pb2 import Duration
from psycopg_pool import ConnectionPool

PROJECT_ID = "advent2026-app"
DATABASE = "demand_app"


@dataclass(frozen=True)
class LakebaseTarget:
    """接続先。endpoint_nameはトークンの発行に、hostは接続に使う"""

    endpoint_name: str  # projects/{project}/branches/{branch}/endpoints/{endpoint}
    host: str  # 直接接続のホスト名
    pooled_host: str | None  # 接続プーラーを通すホスト名
    user: str  # PostgreSQLのロール名。ユーザーのOAuthロールはメールアドレス
    database: str


def find_target(
    w: WorkspaceClient,
    project_id: str = PROJECT_ID,
    branch_id: str = "production",
    database: str = DATABASE,
    timeout: int = 900,
) -> LakebaseTarget:
    """ブランチの読み書きできるエンドポイント(プライマリのコンピュート)を探す。ホスト名が決まるまで待つ"""
    parent = f"projects/{project_id}/branches/{branch_id}"
    deadline = time.monotonic() + timeout
    while True:
        for ep in w.postgres.list_endpoints(parent=parent):
            st = ep.status
            if st and st.endpoint_type == EndpointType.ENDPOINT_TYPE_READ_WRITE and st.hosts and st.hosts.host:
                return LakebaseTarget(
                    endpoint_name=ep.name,
                    host=st.hosts.host,
                    pooled_host=st.hosts.read_write_pooled_host,
                    user=w.current_user.me().user_name,
                    database=database,
                )
        if time.monotonic() > deadline:
            raise TimeoutError(f"読み書きできるエンドポイントのホスト名が決まりません: {parent}")
        time.sleep(5)


def issue_token(w: WorkspaceClient, target: LakebaseTarget, ttl_seconds: int | None = None) -> tuple[str, int]:
    """データベース用のOAuthトークンを発行し、(トークン, 有効期限のUNIX秒)を返す"""
    kwargs = {}
    if ttl_seconds is not None:
        # ttlはSDKのdocstringにだけあり、300〜3600秒とされている
        kwargs["ttl"] = Duration(seconds=ttl_seconds)
    cred = w.postgres.generate_database_credential(endpoint=target.endpoint_name, **kwargs)
    return cred.token, cred.expire_time.seconds


def connect(
    w: WorkspaceClient,
    target: LakebaseTarget,
    *,
    pooled: bool = False,
    token: str | None = None,
    autocommit: bool = False,
) -> psycopg.Connection:
    """1本だけ接続する。tokenを渡さなければ、その場で発行する"""
    return psycopg.connect(
        host=target.pooled_host if pooled else target.host,
        port=5432,
        dbname=target.database,
        user=target.user,
        password=token if token is not None else issue_token(w, target)[0],
        sslmode="require",
        autocommit=autocommit,
    )


def make_pool(
    w: WorkspaceClient,
    target: LakebaseTarget,
    *,
    pooled: bool = False,
    min_size: int = 1,
    max_size: int = 4,
) -> ConnectionPool:
    """新しい接続を作るたびにトークンを発行する接続プール"""

    class OAuthConnection(psycopg.Connection):
        @classmethod
        def connect(cls, conninfo: str = "", **kwargs):
            kwargs["password"] = issue_token(w, target)[0]
            return super().connect(conninfo, **kwargs)

    host = target.pooled_host if pooled else target.host
    return ConnectionPool(
        conninfo=f"host={host} port=5432 dbname={target.database} user={target.user} sslmode=require",
        connection_class=OAuthConnection,
        min_size=min_size,
        max_size=max_size,
        open=True,
    )
