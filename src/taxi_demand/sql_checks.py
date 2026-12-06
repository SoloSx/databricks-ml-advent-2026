"""notebooks/05_feature_checks.sqlの検証SQLをadvent2026-whで実行する。

python -m taxi_demand.sql_checks --training-version <学習に使ったバージョン>
"""
import argparse
import re
import time
from pathlib import Path

from databricks.sdk import WorkspaceClient

from taxi_demand.warehouse import WAREHOUSE_NAME, connect, find_warehouse

CHECKS_FILE = Path(__file__).resolve().parents[2] / "notebooks" / "05_feature_checks.sql"
DEMAND_TABLE = "advent2026.features.zone_hourly_demand"
TAGS = {"project": "advent2026", "day": "05"}


def load_checks(path: Path = CHECKS_FILE) -> dict[str, str]:
    """セルを「-- COMMAND ----------」で分け、「-- check: 名前」の付いたセルだけを返す。"""
    checks = {}
    for cell in path.read_text(encoding="utf-8").split("-- COMMAND ----------"):
        m = re.search(r"^-- check: (\w+)\s*$", cell, flags=re.MULTILINE)
        if m:
            checks[m.group(1)] = cell[m.end():].strip().rstrip(";")
    return checks


def version_diff_sql(version: int) -> str:
    v = int(version)  # VERSION AS OFのバージョンはリテラルと定義されているため、整数にしてから埋め込む
    return f"""
SELECT
  (SELECT count(*) FROM (
     SELECT * FROM {DEMAND_TABLE}
     EXCEPT ALL
     SELECT * FROM {DEMAND_TABLE} VERSION AS OF {v})) AS rows_only_in_current,
  (SELECT count(*) FROM (
     SELECT * FROM {DEMAND_TABLE} VERSION AS OF {v}
     EXCEPT ALL
     SELECT * FROM {DEMAND_TABLE})) AS rows_only_in_training_version
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-version", type=int, required=True)
    args = parser.parse_args()

    w = WorkspaceClient()
    wh = find_warehouse(w)
    if wh is None:
        raise SystemExit(f"{WAREHOUSE_NAME}がありません。先にpython -m taxi_demand.warehouseを実行してください")
    info = w.warehouses.get(id=wh.id)

    checks = load_checks()
    checks["version_diff"] = version_diff_sql(args.training_version)

    with connect(w, info) as conn, conn.cursor() as cur:
        cur.execute("SET use_cached_result = false")
        for name, statement in checks.items():
            t0 = time.perf_counter()
            cur.execute(statement, query_tags={**TAGS, "check": name})
            result = cur.fetchall_arrow().to_pandas()
            print(f"== {name}: {time.perf_counter() - t0:.1f}秒")
            print(result.to_string(index=False))


if __name__ == "__main__":
    main()
