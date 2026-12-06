"""advent2026-whの起動時間、結果キャッシュ、自動停止を測る。

python -m taxi_demand.warehouse_bench --repeat 3
python -m taxi_demand.warehouse_bench --autostop
"""
import argparse
import json
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import sql as sql_service

from taxi_demand.sql_checks import load_checks
from taxi_demand.warehouse import WAREHOUSE_NAME, connect, find_warehouse

PROBE_SQL = "SELECT count(*) AS n FROM advent2026.features.zone_hourly_demand"
TAGS = {"project": "advent2026", "day": "05"}


def emit(record: dict) -> dict:
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def wait_state(w, wh_id, target, timeout_s, interval_s=1.0):
    """interval_sごとに状態を確認し、targetになるまでの秒数を返す。"""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if w.warehouses.get(id=wh_id).state == target:
            return round(time.perf_counter() - t0, 1)
        time.sleep(interval_s)
    return None


def timed_query(conn, statement, label, use_cache):
    with conn.cursor() as cur:
        t0 = time.perf_counter()
        cur.execute(f"SET use_cached_result = {str(use_cache).lower()}",
                    query_tags={**TAGS, "bench": f"{label}_set"})
        t1 = time.perf_counter()
        cur.execute(statement, query_tags={**TAGS, "bench": label})
        cur.fetchall()
        t2 = time.perf_counter()
    return {"label": label, "set_ms": round((t1 - t0) * 1000), "query_ms": round((t2 - t1) * 1000)}


def measure_start(w, info, repeat):
    records = []
    for i in range(1, repeat + 1):
        # APIで開始してからRUNNINGになるまで(1秒ごとに確認)
        w.warehouses.stop_and_wait(id=info.id)
        w.warehouses.start(id=info.id)
        records.append(emit({"label": f"api_start_{i}",
                             "to_running_s": wait_state(w, info.id, sql_service.State.RUNNING, 600)}))
    for i in range(1, repeat + 1):
        # 止まった状態から、接続して最初の結果が返るまで
        w.warehouses.stop_and_wait(id=info.id)
        t0 = time.perf_counter()
        with connect(w, info) as conn:
            connect_ms = round((time.perf_counter() - t0) * 1000)
            r = timed_query(conn, PROBE_SQL, f"cold_{i}", use_cache=False)
        r.update(connect_ms=connect_ms, first_result_ms=connect_ms + r["set_ms"] + r["query_ms"])
        records.append(emit(r))
    with connect(w, info) as conn:
        for i in range(1, repeat + 1):
            records.append(emit(timed_query(conn, PROBE_SQL, f"warm_{i}", use_cache=False)))
    return records


def measure_cache(w, info, repeat):
    heavy = load_checks()["feature_leakage"]
    records = []
    with connect(w, info) as conn:
        for i in range(1, repeat + 1):
            records.append(emit(timed_query(conn, heavy, f"nocache_{i}", use_cache=False)))
        for i in range(1, repeat + 1):
            records.append(emit(timed_query(conn, heavy, f"cache_{i}", use_cache=True)))
    # 停止と再起動のあとに、リモートの結果キャッシュが使われるか
    w.warehouses.stop_and_wait(id=info.id)
    with connect(w, info) as conn:
        records.append(emit(timed_query(conn, heavy, "cache_after_restart", use_cache=True)))
    return records


def measure_autostop(w, info, keep_open, timeout_s=1800):
    """最後の結果からSTOPPEDになるまでの秒数。keep_openなら接続を閉じずに待つ。"""
    conn = connect(w, info)
    try:
        r = timed_query(conn, PROBE_SQL, "autostop_open" if keep_open else "autostop_closed", use_cache=False)
        if not keep_open:
            conn.close()
        r["to_stopped_s"] = wait_state(w, info.id, sql_service.State.STOPPED, timeout_s, interval_s=5)
        return [emit(r)]
    finally:
        if keep_open:
            conn.close()


def server_metrics(w, wh_id, start_ms, labels, timeout_s=300):
    """Query History APIから、benchタグの付いた文の指標を出す。待つのはlabelsの文だけ。"""
    seen, deadline = {}, time.time() + timeout_s
    while True:
        resp = w.query_history.list(
            filter_by=sql_service.QueryFilter(
                warehouse_ids=[wh_id],
                statuses=[sql_service.QueryStatus.FINISHED],
                query_start_time_range=sql_service.TimeRange(start_time_ms=start_ms,
                                                             end_time_ms=int(time.time() * 1000)),
            ),
            include_metrics=True,
            max_results=100,
        )
        for q in resp.res or []:
            tag = {t.key: t.value for t in q.query_tags or []}.get("bench")
            if tag and tag.removesuffix("_set") in labels and q.metrics is not None:
                seen[tag] = q
        if labels <= set(seen) or time.time() > deadline:
            break
        time.sleep(15)
    for tag, q in sorted(seen.items()):
        m = q.metrics
        wait_ms = None
        if m.provisioning_queue_start_timestamp and m.query_compilation_start_timestamp:
            wait_ms = m.query_compilation_start_timestamp - m.provisioning_queue_start_timestamp
        emit({"label": tag, "query_id": q.query_id, "duration_ms": q.duration, "provisioning_wait_ms": wait_ms,
              "execution_ms": m.execution_time_ms, "result_from_cache": m.result_from_cache,
              "read_bytes": m.read_bytes, "spill_to_disk_bytes": m.spill_to_disk_bytes})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--autostop", action="store_true", help="自動停止までの時間だけを測る")
    args = parser.parse_args()

    w = WorkspaceClient()
    wh = find_warehouse(w)
    if wh is None:
        raise SystemExit(f"{WAREHOUSE_NAME}がありません")
    info = w.warehouses.get(id=wh.id)
    start_ms = int(time.time() * 1000)

    if args.autostop:
        records = measure_autostop(w, info, keep_open=False) + measure_autostop(w, info, keep_open=True)
    else:
        records = measure_start(w, info, args.repeat) + measure_cache(w, info, args.repeat)
    server_metrics(w, info.id, start_ms, {r["label"] for r in records if "query_ms" in r})


if __name__ == "__main__":
    main()
