"""比較用の2つのテーブルに同じクエリをadvent2026-whで流し、クエリタグを付けて記録する。

python -m taxi_demand.po_bench --phase t0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

from databricks.sdk import WorkspaceClient

from taxi_demand.warehouse import connect, find_warehouse

TABLES = {
    "po_on": "advent2026.raw.yellow_trips_po_on",
    "po_off": "advent2026.raw.yellow_trips_po_off",
}

QUERIES = {
    "training_set": """
WITH zones AS (
  SELECT explode(sequence(1, 263)) AS zone_id
),
hours AS (
  SELECT explode(sequence(
    TIMESTAMP '2025-01-01 00:00:00', TIMESTAMP '2025-03-31 23:00:00', INTERVAL 1 HOUR
  )) AS pickup_hour
),
trips AS (
  SELECT PULocationID AS zone_id,
         date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour,
         COUNT(*) AS pickup_count
  FROM {table}
  WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
    AND tpep_pickup_datetime < TIMESTAMP '2025-04-01 00:00:00'
    AND date_format(tpep_pickup_datetime, 'yyyy-MM') = source_month
    AND trip_distance >= 0
    AND tpep_pickup_datetime <= tpep_dropoff_datetime
    AND PULocationID BETWEEN 1 AND 263
  GROUP BY ALL
),
grid AS (
  SELECT z.zone_id, h.pickup_hour, coalesce(t.pickup_count, 0) AS pickup_count
  FROM zones AS z
  CROSS JOIN hours AS h
  LEFT JOIN trips AS t ON t.zone_id = z.zone_id AND t.pickup_hour = h.pickup_hour
),
features AS (
  SELECT
    pickup_hour,
    pickup_count AS label,
    lag(pickup_count, 1) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS pickups_1h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour
                            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING) AS pickups_avg_24h,
    avg(pickup_count) OVER (PARTITION BY zone_id ORDER BY pickup_hour
                            ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING) AS pickups_avg_168h,
    lag(pickup_count, 168) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS pickups_same_hour_1w
  FROM grid
)
SELECT COUNT(*) AS n_rows, SUM(label) AS sum_label, SUM(pickups_1h) AS sum_1h,
       SUM(pickups_avg_24h) AS sum_avg_24h, SUM(pickups_avg_168h) AS sum_avg_168h,
       SUM(pickups_same_hour_1w) AS sum_same_hour_1w
FROM features
WHERE pickup_hour >= TIMESTAMP '2025-01-08 00:00:00'
""",
    "zone_week": """
SELECT date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour, COUNT(*) AS n_trips
FROM {table}
WHERE PULocationID = 161
  AND tpep_pickup_datetime >= TIMESTAMP '2025-03-03 00:00:00'
  AND tpep_pickup_datetime < TIMESTAMP '2025-03-10 00:00:00'
GROUP BY ALL
""",
}


def digest(rows) -> str:
    """結果を並べ替えてハッシュにする。2つのテーブルで同じ結果になるかを比べるため。"""
    body = json.dumps(sorted([list(r) for r in rows], key=str), default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["t0", "t1", "t2", "workload"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tables", nargs="+", default=list(TABLES), choices=list(TABLES))
    args = parser.parse_args()

    w = WorkspaceClient()
    wh = find_warehouse(w)
    if wh is None:
        raise SystemExit("advent2026-whがありません")
    info = w.warehouses.get(id=wh.id)
    run_id = uuid.uuid4().hex[:8]
    base = {"project": "advent2026", "day": "10", "bench": "po", "phase": args.phase, "run_id": run_id}
    out = Path("bench_results") / f"po_bench_{args.phase}_{run_id}.jsonl"
    out.parent.mkdir(exist_ok=True)

    with connect(w, info) as conn, conn.cursor() as cur, out.open("w") as f:
        cur.execute("SET use_cached_result = false")
        for key in args.tables:
            cur.execute(f"SELECT COUNT(*) FROM {TABLES[key]}",
                        query_tags={**base, "table": key, "query": "warmup", "rep": "0"})
            cur.fetchall()
        for rep in range(1, args.repeat + 1):
            order = args.tables if rep % 2 else args.tables[::-1]  # 順番の影響を減らすため交互にする
            for qname, template in QUERIES.items():
                for key in order:
                    tags = {**base, "table": key, "query": qname, "rep": str(rep)}
                    t = time.perf_counter()
                    cur.execute(template.format(table=TABLES[key]), query_tags=tags)
                    rows = cur.fetchall()
                    rec = {**tags, "client_ms": round((time.perf_counter() - t) * 1000),
                           "n_rows": len(rows), "digest": digest(rows)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(rec)
    print("saved:", out)


if __name__ == "__main__":
    main()
