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
from databricks.sdk.service import iam

# リポジトリを置いたワークスペースのパス。21日目でGit Foldersに移す
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
sys.path.append(f"{REPO_ROOT}/src")

from taxi_demand import dashboard as dash

WAREHOUSE_NAME = "advent2026-wh"
PARENT_PATH = "/Shared/advent2026"  # TODO(確認): parent_pathに/Workspaceを付けるか
LVDASH_PATH = f"{REPO_ROOT}/dashboards/advent2026_demand_monitor.lvdash.json"
READERS = "advent2026-readers"
READER_USER = "<reader-user-name>"  # advent2026-readersに入れた検証用のユーザー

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
# TODO(確認): .lvdash.jsonの名前でワークスペースのファイルシステムに書いたものが、ファイルとダッシュボードのどちらになるか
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

acl = w.permissions.update(
    request_object_type="dashboards",  # TODO(確認): AI/BIダッシュボードは"dashboards"("dbsql-dashboards"は従来のダッシュボード)
    request_object_id=DASHBOARD_ID,
    access_control_list=[
        iam.AccessControlRequest(group_name=READERS, permission_level=iam.PermissionLevel.CAN_RUN),
    ],
)
for a in acl.access_control_list:
    print(a.user_name or a.group_name or a.service_principal_name, [p.permission_level for p in a.all_permissions])

# COMMAND ----------

GRANTS = [
    "GRANT USE CATALOG ON CATALOG advent2026 TO `advent2026-readers`",
    "GRANT USE SCHEMA ON SCHEMA advent2026.ml TO `advent2026-readers`",
    "GRANT USE SCHEMA ON SCHEMA advent2026.raw TO `advent2026-readers`",
    "GRANT SELECT ON TABLE advent2026.ml.inference_log TO `advent2026-readers`",
    "GRANT SELECT ON TABLE advent2026.ml.predictions_batch TO `advent2026-readers`",
    "GRANT SELECT ON TABLE advent2026.raw.taxi_zones TO `advent2026-readers`",
]
for stmt in GRANTS:
    spark.sql(stmt)

display(spark.sql("SHOW GRANTS `advent2026-readers` ON SCHEMA advent2026.ops"))
display(spark.sql("SHOW GRANTS `advent2026-readers` ON TABLE advent2026.ops.cost_daily"))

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


def warehouse_state(label: str) -> None:
    print(label, datetime.now(timezone.utc).isoformat(), w.warehouses.get(id=wh.id).state)


def stop_warehouse() -> None:
    w.warehouses.stop_and_wait(id=wh.id)
    warehouse_state("stopped")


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
# TODO(確認): query_source.dashboard_idに、Lakeview APIのdashboard_idと同じ値が入るか
# (ドキュメントの例の値は887406461287882のような数字)。一致しない場合は、
# query_source.dashboard_id IS NOT NULLと時間帯で絞る

# COMMAND ----------

published = w.lakeview.publish(DASHBOARD_ID, embed_credentials=False, warehouse_id=wh.id)
print(published.embed_credentials, published.revision_create_time)

# COMMAND ----------

reader = next(iter(w.users.list(filter=f'userName eq "{READER_USER}"')))
try:
    other = w.lakeview.create_subscription(
        DASHBOARD_ID,
        SCHEDULE_ID,
        d.Subscription(subscriber=d.Subscriber(user_subscriber=d.SubscriptionSubscriberUser(user_id=int(reader.id)))),
    )
    print("created", other.subscription_id)
except Exception as e:  # 応答の種類を記録する
    print(type(e).__name__, e)

for s in w.lakeview.list_subscriptions(DASHBOARD_ID, SCHEDULE_ID):
    print(s.subscription_id, s.subscriber, s.skip_notify)

# COMMAND ----------

# スケジュールを一時停止する(購読者の設定は残る)
s = w.lakeview.get_schedule(DASHBOARD_ID, SCHEDULE_ID)
s.pause_status = d.SchedulePauseStatus.PAUSED
w.lakeview.update_schedule(DASHBOARD_ID, SCHEDULE_ID, s)

# readersに付けたテーブルの権限を外す
for stmt in reversed(GRANTS):
    spark.sql(stmt.replace("GRANT", "REVOKE", 1).replace(" TO ", " FROM "))

w.lakeview.publish(DASHBOARD_ID, embed_credentials=False, warehouse_id=wh.id)
print(w.lakeview.get_schedule(DASHBOARD_ID, SCHEDULE_ID).pause_status)
