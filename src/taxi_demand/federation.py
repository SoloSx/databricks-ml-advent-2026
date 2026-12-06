"""7日目: Unity Catalogの接続 advent2026_ops_pg を作る。

  export PG_HOST=<rds-endpoint>
  export PG_READER_PASSWORD=...
  # 証明書の検証で失敗したときだけ設定する
  # curl -o ap-northeast-1-bundle.pem https://truststore.pki.rds.amazonaws.com/ap-northeast-1/ap-northeast-1-bundle.pem
  # export PG_SERVER_CERT_PEM=./ap-northeast-1-bundle.pem
  python -m taxi_demand.federation
"""
from __future__ import annotations

import os
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import catalog

CONNECTION_NAME = "advent2026_ops_pg"


def main() -> None:
    w = WorkspaceClient()  # ~/.databrickscfg のプロファイルか環境変数で認証する
    options = {
        "host": os.environ["PG_HOST"],
        "port": os.environ.get("PG_PORT", "5432"),
        "user": "databricks_reader",
        "password": os.environ["PG_READER_PASSWORD"],
    }
    cert_path = os.environ.get("PG_SERVER_CERT_PEM")
    if cert_path:
        options["userProvidedServerCertificate"] = Path(cert_path).read_text()

    info = w.connections.create(
        name=CONNECTION_NAME,
        connection_type=catalog.ConnectionType.POSTGRESQL,
        options=options,
        comment="advent2026 day07: taxi_ops on Amazon RDS for PostgreSQL",
    )
    print(info.name, info.connection_type, info.owner)


if __name__ == "__main__":
    main()
