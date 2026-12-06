# Databricks notebook source
import json
import sys
from datetime import datetime, timezone

REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")
spark.conf.set("spark.sql.session.timeZone", "UTC")
for name, default in {"as_of_override": "", "replay_start": "2025-06-01 00:00:00",
                      "trigger_time": "", "fail_task": ""}.items():
    dbutils.widgets.text(name, default)
arg = dbutils.widgets.get

# COMMAND ----------

from taxi_demand.data import DEMAND_TABLE, ZONE_MAX, ZONE_MIN
from taxi_demand.retrain import SDP_DEMAND_TABLE, TRIPS_LIVE_TABLE, fmt_hour, maybe_fail, parse_hour

maybe_fail("features", arg("fail_task"))
if arg("as_of_override").strip():
    as_of = parse_hour(arg("as_of_override"), "as_of_override")
else:
    # 最新の乗車時刻を含む1時間は取り込みの途中かもしれないので、その1時間の始まりをas_ofにして含めない
    # collectしたTIMESTAMPはPythonのプロセスのタイムゾーンに変換されるので、セッションのタイムゾーン(UTC)の文字列で受け取る
    latest_hour = spark.sql(f"""
        SELECT date_format(date_trunc('HOUR', max(CAST(pickup_datetime AS TIMESTAMP))), 'yyyy-MM-dd HH:mm:ss') AS h
        FROM {TRIPS_LIVE_TABLE}
    """).first().h
    if latest_hour is None:
        raise RuntimeError(f"{TRIPS_LIVE_TABLE}に乗車記録がない")
    as_of = parse_hour(latest_hour, "as_of")
replay_start = parse_hour(arg("replay_start"), "replay_start")
if as_of <= replay_start:
    raise RuntimeError(f"as_of({as_of})が再生の開始({replay_start})以前になっている")
start_s, end_s = fmt_hour(replay_start), fmt_hour(as_of)

# COMMAND ----------

version_before = spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 1").first().version
spark.sql(f"""
    MERGE INTO {DEMAND_TABLE} AS t
    USING (
      WITH zones AS (SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id),
      hours AS (
        SELECT explode(sequence(TIMESTAMP '{start_s}', TIMESTAMP '{end_s}' - INTERVAL 1 HOUR,
                                INTERVAL 1 HOUR)) AS pickup_hour
      ),
      agg AS (
        SELECT CAST(zone_id AS INT) AS zone_id, pickup_hour, CAST(pickup_count AS INT) AS pickup_count
        FROM {SDP_DEMAND_TABLE}
        WHERE pickup_hour >= TIMESTAMP '{start_s}' AND pickup_hour < TIMESTAMP '{end_s}'
      )
      SELECT z.zone_id, h.pickup_hour, coalesce(a.pickup_count, 0) AS pickup_count
      FROM zones AS z
      CROSS JOIN hours AS h
      LEFT JOIN agg AS a ON a.zone_id = z.zone_id AND a.pickup_hour = h.pickup_hour
    ) AS s
    ON t.zone_id = s.zone_id AND t.pickup_hour = s.pickup_hour
    WHEN MATCHED AND t.pickup_count <> s.pickup_count THEN UPDATE SET pickup_count = s.pickup_count
    WHEN NOT MATCHED THEN
      INSERT (zone_id, pickup_hour, pickup_count) VALUES (s.zone_id, s.pickup_hour, s.pickup_count)
""")

merge_commit = (
    spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 10")
    .where(f"version > {version_before} AND operation = 'MERGE'")
    .selectExpr("version", "unix_millis(`timestamp`) AS commit_ms", "operationMetrics")
    .orderBy("version")
    .first()
)
values = {"as_of": end_s, "trigger_time": arg("trigger_time"), "source_commit_ts": "", "rows_changed": 0}
if merge_commit is not None:  # コミットが見つからなければ、変更なしとして扱う
    m = merge_commit.operationMetrics or {}
    values.update({
        "source_version": int(merge_commit.version),
        # エポックからのミリ秒で受け取り、Pythonのプロセスのタイムゾーンによらずに、UTCの時刻にする
        "source_commit_ts": datetime.fromtimestamp(merge_commit.commit_ms / 1000, tz=timezone.utc).isoformat(),
        "rows_changed": int(m.get("numTargetRowsInserted", "0")) + int(m.get("numTargetRowsUpdated", "0")),
    })
for key, value in values.items():
    dbutils.jobs.taskValues.set(key=key, value=value)
print(values)
dbutils.notebook.exit(json.dumps(values, ensure_ascii=False, default=str))  # 終了値はAPIで読める(Step.10)
