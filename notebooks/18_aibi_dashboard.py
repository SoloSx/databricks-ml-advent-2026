# Databricks notebook source
# MAGIC %pip install "databricks-sdk>=0.90.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# create_schedule(dashboard_id, schedule: Schedule)の形は0.37.0から、Subscription.skip_notifyは0.90.0から
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import dashboards as d
from databricks.sdk.service import sql as dbsql


# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------


from taxi_demand import dashboard as dash

WAREHOUSE_NAME = "advent2026-wh"
PARENT_PATH = "/Shared/advent2026"  # /Workspaceを付けずに渡せた(返るpathにも/Workspaceは付かない)
LVDASH_PATH = f"{REPO_ROOT}/dashboards/advent2026_demand_monitor.lvdash.json"

# 15日目と同じく、CAST(pickup_hour AS DATE)の日付の区切りをUTCにそろえる
spark.conf.set("spark.sql.session.timeZone", "UTC")

w = WorkspaceClient()
wh = next(x for x in w.warehouses.list() if x.name == WAREHOUSE_NAME)

print("databricks-sdk", pkg_version("databricks-sdk"))
print(wh.id, w.warehouses.get(id=wh.id).state)

# COMMAND ----------


def render(sql: str) -> str:
    """ダッシュボードのパラメータを既定値のリテラルに置き換え、ノートブックで流せるSQLにする。"""
    start, end = dash.DEFAULT_PERIOD
    return (
        sql.replace(":period.min", f"DATE '{start}'")
        .replace(":period.max", f"DATE '{end}'")
        .replace(":zone", f"'{dash.DEFAULT_ZONE}'")
    )


rows = []
for name, sql in dash.SQL.items():
    t0 = time.perf_counter()
    n = spark.sql(render(sql)).count()
    rows.append((name, n, round(time.perf_counter() - t0, 1)))
display(spark.createDataFrame(rows, "dataset STRING, n_rows LONG, seconds DOUBLE"))

# パラメータzoneの既定値が、フィルタの選択肢と一致すること
labels = [r.zone_label for r in spark.sql(dash.SQL["zone_options"]).collect()]
assert labels.count(dash.DEFAULT_ZONE) == 1, f"{dash.DEFAULT_ZONE}がzone_optionsの選択肢にない"

# ゾーンをパラメータで絞らず、全ゾーンを1つのデータセットに入れた場合の予測の行数
display(spark.sql(f"""
  SELECT count(*) AS all_zone_rows
  FROM {dash.PREDICTIONS}
  WHERE CAST(pickup_hour AS DATE) BETWEEN DATE '2025-06-01' AND DATE '2025-06-30'
"""))

# COMMAND ----------

body = dash.serialized_dashboard()
# .lvdash.jsonの名前で書くと、ワークスペースではファイルではなくダッシュボード(object_typeがDASHBOARD)として登録される
os.makedirs(os.path.dirname(LVDASH_PATH), exist_ok=True)
with open(LVDASH_PATH, "w", encoding="utf-8") as f:
    f.write(body)

w.workspace.mkdirs(PARENT_PATH)
existing = [x for x in w.lakeview.list() if x.display_name == dash.DISPLAY_NAME]
if existing:
    dashboard = w.lakeview.update(
        existing[0].dashboard_id,
        d.Dashboard(display_name=dash.DISPLAY_NAME, warehouse_id=wh.id, serialized_dashboard=body),
    )
else:
    dashboard = w.lakeview.create(
        d.Dashboard(
            display_name=dash.DISPLAY_NAME,
            warehouse_id=wh.id,
            parent_path=PARENT_PATH,
            serialized_dashboard=body,
        )
    )

DASHBOARD_ID = dashboard.dashboard_id
print(DASHBOARD_ID, dashboard.path, dashboard.lifecycle_state)

# COMMAND ----------

published = w.lakeview.publish(DASHBOARD_ID, embed_credentials=True, warehouse_id=wh.id)
print(published.embed_credentials, published.warehouse_id, published.revision_create_time)

# COMMAND ----------

# ダッシュボードの権限を読む。置き場所のフォルダから継承した権限は、inheritedとinherited_from_objectで分かる
acl = w.permissions.get(
    request_object_type="dashboards",  # AI/BIダッシュボードは"dashboards"("dbsql-dashboards"は従来のダッシュボード)
    request_object_id=DASHBOARD_ID,
)
for a in acl.access_control_list:
    print(
        a.user_name or a.group_name or a.service_principal_name,
        [(p.permission_level, p.inherited, p.inherited_from_object) for p in a.all_permissions],
    )

# COMMAND ----------

schedule = w.lakeview.create_schedule(
    DASHBOARD_ID,
    d.Schedule(
        display_name="advent2026 daily 09:00 JST",
        cron_schedule=d.CronSchedule(quartz_cron_expression="0 0 9 * * ?", timezone_id="Asia/Tokyo"),
        pause_status=d.SchedulePauseStatus.UNPAUSED,
        warehouse_id=wh.id,
    ),
)
SCHEDULE_ID = schedule.schedule_id

me = w.current_user.me()
subscription = w.lakeview.create_subscription(
    DASHBOARD_ID,
    SCHEDULE_ID,
    d.Subscription(subscriber=d.Subscriber(user_subscriber=d.SubscriptionSubscriberUser(user_id=int(me.id)))),
)
print(SCHEDULE_ID, schedule.pause_status, subscription.subscription_id)

# COMMAND ----------


def warehouse_state(label: str) -> datetime:
    now = datetime.now(timezone.utc)
    print(label, now.isoformat(), w.warehouses.get(id=wh.id).state)
    return now


def stop_warehouse() -> None:
    w.warehouses.stop_and_wait(id=wh.id)
    warehouse_state("stopped")


def dashboard_queries(since: datetime) -> None:
    """sinceより後に、このダッシュボードからadvent2026-whで流れたクエリをQuery History APIで読む。"""
    res = w.query_history.list(
        filter_by=dbsql.QueryFilter(
            query_start_time_range=dbsql.TimeRange(start_time_ms=int(since.timestamp() * 1000)),
            warehouse_ids=[wh.id],
        ),
        include_metrics=True,
        max_results=1000,
    )
    for q in sorted(res.res or [], key=lambda x: x.query_start_time_ms):
        if q.query_source is None or q.query_source.dashboard_id != DASHBOARD_ID:
            continue
        print(
            datetime.fromtimestamp(q.query_start_time_ms / 1000, timezone.utc).isoformat(timespec="seconds"),
            q.status.value,
            q.client_application,
            "executed_as=me" if q.executed_as_user_name == me.user_name else "executed_as=other",
            "from_cache" if q.metrics.result_from_cache else "computed",
            "waited_for_start" if q.metrics.provisioning_queue_start_timestamp else "-",
            f"{q.duration}ms",
            f"{q.rows_produced}rows",
        )


SINCE = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
stop_warehouse()

# COMMAND ----------

display(spark.sql("""
  SELECT
    start_time,
    executed_by,
    executed_as,
    from_result_cache,
    total_duration_ms,
    waiting_for_compute_duration_ms,
    execution_duration_ms,
    produced_rows,
    left(statement_text, 120) AS statement_head
  FROM system.query.history
  WHERE query_source.dashboard_id = :dashboard_id
    AND start_time >= CAST(:since AS TIMESTAMP)
  ORDER BY start_time
""", args={"dashboard_id": DASHBOARD_ID, "since": SINCE}))
# query_source.dashboard_idには、Lakeview APIのdashboard_idと同じ値が入っていた

# COMMAND ----------

# Run nowを押す直前に実行する
RUN_NOW_AT = warehouse_state("Run now前")

# COMMAND ----------

# Run nowのあと、8つのデータセットのクエリが終わってから実行する
dashboard_queries(RUN_NOW_AT)
warehouse_state("Run now後")

s = w.lakeview.get_schedule(DASHBOARD_ID, SCHEDULE_ID)
print(s.display_name, s.pause_status, s.update_time)
for sub in w.lakeview.list_subscriptions(DASHBOARD_ID, SCHEDULE_ID):
    print(sub.subscriber.user_subscriber.user_id == int(me.id), sub.skip_notify, sub.create_time)

# COMMAND ----------

# スケジュールを一時停止する。update_scheduleで置き換えると、UIで設定した添付は消えた
s = w.lakeview.get_schedule(DASHBOARD_ID, SCHEDULE_ID)
s.pause_status = d.SchedulePauseStatus.PAUSED
w.lakeview.update_schedule(DASHBOARD_ID, SCHEDULE_ID, s)

# 個別のデータ権限で公開し直す。このセルのあと購読は0件になっていた。公開し直しで消えたと推定している
published = w.lakeview.publish(DASHBOARD_ID, embed_credentials=False, warehouse_id=wh.id)
print(published.embed_credentials, w.lakeview.get_schedule(DASHBOARD_ID, SCHEDULE_ID).pause_status)
