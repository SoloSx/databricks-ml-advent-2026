"""7日目: 外部テーブルとコピーしたテーブルで、同じクエリの時間を比べる。

  export DATABRICKS_SERVER_HOSTNAME=<workspace-url>
  export DATABRICKS_HTTP_PATH=/sql/1.0/warehouses/<warehouse-id>   # advent2026-wh
  # 認証は5日目と同じく、WorkspaceClientの設定(~/.databrickscfg か環境変数)を使う
  python -m taxi_demand.bench_federation --runs 5 --warmup 1
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from databricks import sql
from databricks.sdk import WorkspaceClient

SOURCES = {"federated": "advent2026_ops.public.zone_events", "copy": "advent2026.raw.zone_events_copy"}
TYPES_SQL = ", ".join(f"'{t}'" for t in (
    "Special Event", "Parade", "Street Festival", "Street Event", "Athletic Race / Tour",
    "Single Block Festival", "Block Party", "Plaza Event", "Plaza Partner Event",
    "Religious Event", "Open Street Partner Event"))
FILTER_SQL = ("start_time >= TIMESTAMP '2025-01-01 00:00:00' AND start_time < TIMESTAMP '2025-07-01 00:00:00' "
              f"AND event_type IN ({TYPES_SQL})")

QUERIES = {
    "q1_filter": f"SELECT * FROM {{events}} WHERE {FILTER_SQL}",
    "q2_aggregate": "SELECT borough, event_type, COUNT(*) AS n FROM {events} GROUP BY borough, event_type",
    "q3_join_demand": f"""
        WITH event_hours AS (
          SELECT event_row_id, location_id,
                 explode(sequence(date_trunc('HOUR', start_time),
                   greatest(date_trunc('HOUR', start_time), date_trunc('HOUR', end_time - INTERVAL 1 SECOND)),
                   INTERVAL 1 HOUR)) AS event_hour
          FROM {{events}}
          WHERE {FILTER_SQL} AND end_time > start_time AND end_time <= start_time + INTERVAL 7 DAYS
        ),
        zone_hour AS (
          SELECT location_id AS zone_id, event_hour, COUNT(DISTINCT event_row_id) AS events_in_zone
          FROM event_hours WHERE location_id IS NOT NULL GROUP BY location_id, event_hour
        )
        SELECT z.Borough AS borough, zh.events_in_zone IS NOT NULL AS has_zone_event,
               COUNT(*) AS zone_hours, AVG(d.pickup_count) AS avg_pickups
        FROM advent2026.features.zone_hourly_demand AS d
        JOIN advent2026.raw.taxi_zones AS z ON z.LocationID = d.zone_id
        LEFT JOIN zone_hour AS zh ON zh.zone_id = d.zone_id AND zh.event_hour = d.pickup_hour
        WHERE d.pickup_hour >= TIMESTAMP '2025-01-01 00:00:00' AND d.pickup_hour < TIMESTAMP '2025-04-01 00:00:00'
        GROUP BY z.Borough, zh.events_in_zone IS NOT NULL""",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    times: dict[tuple[str, str], list[float]] = {}
    rows: dict[tuple[str, str], int] = {}
    with sql.connect(
        server_hostname=os.environ["DATABRICKS_SERVER_HOSTNAME"],
        http_path=os.environ["DATABRICKS_HTTP_PATH"],
        credentials_provider=lambda: WorkspaceClient().config.authenticate,
    ) as conn, conn.cursor() as cur:
        cur.execute("SET use_cached_result = false")
        cur.execute("REFRESH FOREIGN SCHEMA advent2026_ops.public")
        for qname, template in QUERIES.items():
            for i in range(args.warmup + args.runs):
                for source, table in SOURCES.items():  # 外部テーブルとコピーを交互に流す
                    t0 = time.perf_counter()
                    # 先頭のコメントは、クエリ履歴でこのクエリを探すための目印
                    cur.execute(f"/* bench {qname} {source} {i} */ " + template.format(events=table))
                    result = cur.fetchall()
                    elapsed = time.perf_counter() - t0
                    if i >= args.warmup:
                        times.setdefault((qname, source), []).append(elapsed)
                        rows[(qname, source)] = len(result)

    print("query\tsource\tmedian_s\tmin_s\tmax_s\trows")
    for (qname, source), ts in times.items():
        print(f"{qname}\t{source}\t{statistics.median(ts):.3f}\t{min(ts):.3f}\t{max(ts):.3f}\t{rows[(qname, source)]}")


if __name__ == "__main__":
    main()
