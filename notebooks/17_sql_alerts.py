# Databricks notebook source
# MAGIC %pip install --upgrade databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
from datetime import datetime, timedelta, timezone
from importlib.metadata import version as pkg_version

import pandas as pd
from databricks.sdk import WorkspaceClient

# リポジトリを置いたワークスペースのパス。21日目でGit Foldersに移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

from taxi_demand import alerts  # noqa: E402

spark.conf.set("spark.sql.session.timeZone", "UTC")
w = WorkspaceClient()

# 検証6を翌日に流し直すときは、検証2を始めた時刻をここに入れる
dbutils.widgets.text("verify_start", "", "検証を始めた時刻(UTC、ISO 8601)。空なら今の時刻")
_verify_start = dbutils.widgets.get("verify_start")
VERIFY_START = datetime.fromisoformat(_verify_start) if _verify_start else datetime.now(timezone.utc)
if VERIFY_START.tzinfo is None:
    VERIFY_START = VERIFY_START.replace(tzinfo=timezone.utc)
VERIFY_START = VERIFY_START.astimezone(timezone.utc)  # +09:00などで入れても、以降のSQLと日付はUTCで扱う

print("databricks-sdk", pkg_version("databricks-sdk"))
print("VERIFY_START", VERIFY_START.isoformat())

# COMMAND ----------

# 前日のDBU使用量のしきい値が空のままなら、アラートを1つも作らずに止める
assert alerts.DAILY_DBU_LIMIT is not None, "alerts.pyのDAILY_DBU_LIMITを決めてから実行する"

warehouse_id = alerts.find_warehouse_id(w)
email = w.current_user.me().user_name  # 通知先。出力には出さない
w.workspace.mkdirs(alerts.PARENT_PATH)

alert_ids = {}
for spec in alerts.ALERT_SPECS:
    created = alerts.upsert_alert(w, spec, warehouse_id, email)
    alert_ids[spec.name] = created.id
    print(
        spec.name,
        created.id,
        created.lifecycle_state,
        created.schedule.quartz_cron_schedule,
        created.schedule.pause_status,
        created.evaluation.state,
    )

# COMMAND ----------

for spec in alerts.ALERT_SPECS:
    print(spec.name)
    display(spark.sql(spec.query_text()))

# COMMAND ----------

# 最初の予定の時刻を過ぎてから実行する
for name, alert_id in alert_ids.items():
    print(name, alerts.observe(w, alert_id))

# COMMAND ----------

from databricks.sdk.errors import DatabricksError

CANDIDATES = [
    ("30秒ごと", "0/30 * * * * ?"),
    ("1分ごと", "0 * * * * ?"),
    ("2分ごと", "0 0/2 * * * ?"),
    ("5分ごと", "0 0/5 * * * ?"),
]
TEST_CRON = "0 0/5 * * * ?"

target_id = alert_ids["advent2026-freshness"]
schedule_results = []
for label, cron in CANDIDATES:
    try:
        updated = alerts.set_schedule(w, target_id, cron)
        schedule_results.append((label, cron, "受け付けた", updated.schedule.quartz_cron_schedule))
    except DatabricksError as e:
        schedule_results.append((label, cron, "拒否された", f"{type(e).__name__}: {e}"))

for row in schedule_results:
    print(*row, sep=" | ")

# COMMAND ----------

shortest = next(cron for _, cron, result, _ in schedule_results if result == "受け付けた")
alerts.set_schedule(w, target_id, shortest)
started = datetime.now(timezone.utc)
observations = alerts.watch_alert(w, target_id, since=started, timeout_s=600, interval_s=5)

evaluated = sorted({o.last_evaluated_at for o in observations if o.last_evaluated_at and o.last_evaluated_at > started})
intervals = [(b - a).total_seconds() for a, b in zip(evaluated, evaluated[1:])]
print("cron", shortest)
print("評価の時刻", [t.isoformat() for t in evaluated])
print("間隔(秒)", intervals)

# 検証3と4は5分ごとの評価で行う
alerts.set_schedule(w, target_id, TEST_CRON)

# COMMAND ----------

def next_fire(t: datetime, minutes: int = 5) -> datetime:
    """5分ごとのcronで、tの後に来る最初の予定の時刻"""
    base = t.replace(second=0, microsecond=0)
    return base + timedelta(minutes=minutes - base.minute % minutes)


cycle_rows = []
for spec in alerts.ALERT_SPECS:
    alert_id = alert_ids[spec.name]
    alerts.set_schedule(w, alert_id, TEST_CRON)
    before = alerts.observe(w, alert_id)

    # OKにそろえる
    settled_at = datetime.now(timezone.utc)
    alerts.force_ok(w, alert_id)
    settled = alerts.watch_alert(w, alert_id, since=settled_at, until_state=alerts.State.OK)

    # OKからTRIGGEREDへ
    forced_at = datetime.now(timezone.utc)
    alerts.force_trigger(w, alert_id)
    triggered = alerts.watch_alert(w, alert_id, since=forced_at, until_state=alerts.State.TRIGGERED)

    # TRIGGEREDからOKへ(検証4)
    released_at = datetime.now(timezone.utc)
    alerts.force_ok(w, alert_id)
    recovered = alerts.watch_alert(w, alert_id, since=released_at, until_state=alerts.State.OK)

    alerts.restore_evaluation(w, alert_id, spec, email)
    cycle_rows.append({
        "alert": spec.name,
        "state_before": before.state,
        "settled_state": settled[-1].state,
        "forced_at": forced_at,
        "fire_after_forced": next_fire(forced_at),
        "triggered_evaluated_at": triggered[-1].last_evaluated_at,
        "triggered_observed_at": triggered[-1].observed_at,
        "triggered_state": triggered[-1].state,
        "released_at": released_at,
        "fire_after_released": next_fire(released_at),
        "ok_evaluated_at": recovered[-1].last_evaluated_at,
        "ok_observed_at": recovered[-1].observed_at,
        "ok_state": recovered[-1].state,
    })

# 5分ごとの評価をやめ、検証6を待つあいだは後片付けと同じ状態にする
for spec in alerts.ALERT_SPECS:
    alerts.set_schedule(w, alert_ids[spec.name], spec.cron, paused=spec.name != "advent2026-cost")

cycles = pd.DataFrame(cycle_rows)
display(cycles)

# COMMAND ----------

# メールの受信時刻(UTC)をヘッダから写し、datetime(年, 月, 日, 時, 分, 秒, tzinfo=timezone.utc)の形で入れる
# (文字列のままだとseconds()で引き算できない)。届かなかったものはNoneのままにする
EMAIL_RECEIVED = {
    ("advent2026-freshness", "TRIGGERED"): None,  # TODO(検証): 受信時刻を入れる
    ("advent2026-freshness", "OK"): None,  # TODO(検証): 受信時刻を入れる
    ("advent2026-mae", "TRIGGERED"): None,  # TODO(検証): 受信時刻を入れる
    ("advent2026-mae", "OK"): None,  # TODO(検証): 受信時刻を入れる
    ("advent2026-cost", "TRIGGERED"): None,  # TODO(検証): 受信時刻を入れる
    ("advent2026-cost", "OK"): None,  # notify_on_ok=Falseなので届かない想定
}


def seconds(a, b):
    return None if a is None or b is None else (b - a).total_seconds()


latency = []
for row in cycle_rows:
    mail_trig = EMAIL_RECEIVED[(row["alert"], "TRIGGERED")]
    mail_ok = EMAIL_RECEIVED[(row["alert"], "OK")]
    latency.append({
        "alert": row["alert"],
        "forced_to_evaluated_s": seconds(row["forced_at"], row["triggered_evaluated_at"]),
        "fire_to_evaluated_s": seconds(row["fire_after_forced"], row["triggered_evaluated_at"]),
        "evaluated_to_mail_s": seconds(row["triggered_evaluated_at"], mail_trig),
        "released_to_evaluated_s": seconds(row["released_at"], row["ok_evaluated_at"]),
        "ok_evaluated_to_mail_s": seconds(row["ok_evaluated_at"], mail_ok),
    })
display(pd.DataFrame(latency))

# COMMAND ----------

# 翌日に流し直すときに備えて、IDを名前から引き直す
alert_ids = {spec.name: alerts.find_alert(w, spec.name).id for spec in alerts.ALERT_SPECS}
warehouse_id = alerts.find_warehouse_id(w)
since = VERIFY_START.strftime("%Y-%m-%d %H:%M:%S")
ids = ", ".join(f"'{i}'" for i in alert_ids.values())

display(spark.sql(f"""
  SELECT
    query_source.alert_id AS alert_id,
    count(*) AS n_statements,
    count_if(execution_status = 'FINISHED') AS n_finished,
    min(start_time) AS first_start,
    max(start_time) AS last_start,
    percentile(total_duration_ms, 0.5) AS p50_total_ms,
    max(total_duration_ms) AS max_total_ms,
    max(waiting_for_compute_duration_ms) AS max_wait_compute_ms
  FROM system.query.history
  WHERE query_source.alert_id IN ({ids})
    AND start_time >= TIMESTAMP '{since}'
  GROUP BY ALL
  ORDER BY alert_id
"""))

# COMMAND ----------

day_from = VERIFY_START.date().isoformat()
day_to = (VERIFY_START + timedelta(days=1)).date().isoformat()

display(spark.sql(f"""
  SELECT
    u.usage_date,
    u.sku_name,
    u.custom_tags['day'] AS day_tag,
    sum(u.usage_quantity) AS dbu
  FROM system.billing.usage AS u
  WHERE u.billing_origin_product = 'SQL'
    AND u.usage_metadata.warehouse_id = '{warehouse_id}'
    AND u.usage_unit = 'DBU'
    AND u.usage_date BETWEEN DATE '{day_from}' AND DATE '{day_to}'
  GROUP BY ALL
  ORDER BY u.usage_date
"""))

# COMMAND ----------

alerts.set_schedule(w, alert_ids["advent2026-freshness"], alerts.CRON_HOURLY_AT_50, paused=True)
alerts.set_schedule(w, alert_ids["advent2026-mae"], alerts.CRON_HOURLY_AT_50, paused=True)
alerts.set_schedule(w, alert_ids["advent2026-cost"], alerts.CRON_DAILY_AT_12)

for name, alert_id in alert_ids.items():
    a = w.alerts_v2.get_alert(alert_id)
    print(name, a.schedule.quartz_cron_schedule, a.schedule.pause_status, a.evaluation.state)
print("warehouse", w.warehouses.get(id=warehouse_id).state)
