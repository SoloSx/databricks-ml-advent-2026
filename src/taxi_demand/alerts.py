"""Databricks SQLのアラート3つ(advent2026-freshness、advent2026-mae、advent2026-cost)の定義と操作。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import sql as sql_service

SQL_DIR = Path(__file__).parent / "sql"
WAREHOUSE_NAME = "advent2026-wh"
# TODO(確認): parent_pathに/Workspaceの接頭辞が要るか(APIの例は/Users/<user-email>の形)
PARENT_PATH = "/Shared/advent2026/alerts"
TIMEZONE_ID = "UTC"

# 14日目のジョブは毎時5分(UTC)に動くので、終わったころの毎時50分に評価する
CRON_HOURLY_AT_50 = "0 50 * * * ?"
# system.billing.usageの記録は通常12時間以内に入るので、前日が終わって12時間後に評価する
CRON_DAILY_AT_12 = "0 0 12 * * ?"

# 前日のDBU使用量のしきい値。16日目の検証2で出した、使用の日付ごとのDBUを見て決める
DAILY_DBU_LIMIT: float | None = None  # TODO(検証): 16日目の使用の日付ごとのDBUを見て値を入れる

Op = sql_service.ComparisonOperator
State = sql_service.AlertEvaluationState

CUSTOM_SUMMARY = "[advent2026] {{ALERT_NAME}}が{{ALERT_STATUS}}になりました"
CUSTOM_DESCRIPTION = """<h3>{{ALERT_NAME}}: {{ALERT_STATUS}}</h3>
<p>{{ALERT_COLUMN}}の値は{{QUERY_RESULT_VALUE}}です(条件: {{ALERT_CONDITION}} {{ALERT_THRESHOLD}})。</p>
{{QUERY_RESULT_TABLE}}
<p><a href="{{ALERT_URL}}">アラートを開く</a></p>"""

# get_alertで得た定義を更新するときに送る項目。parent_pathは作成時だけ指定できる
UPDATE_MASK = "display_name,query_text,warehouse_id,evaluation,schedule,custom_summary,custom_description"


def static_value(value: float) -> sql_service.AlertV2Operand:
    return sql_service.AlertV2Operand(value=sql_service.AlertV2OperandValue(double_value=value))


def column_value(name: str, display: str) -> sql_service.AlertV2Operand:
    return sql_service.AlertV2Operand(
        column=sql_service.AlertV2OperandColumn(name=name, display=display)
    )


@dataclass(frozen=True)
class AlertSpec:
    name: str
    sql_file: str
    source_column: str
    source_display: str
    operator: sql_service.ComparisonOperator
    threshold: sql_service.AlertV2Operand
    cron: str
    notify_on_ok: bool
    empty_result_state: sql_service.AlertEvaluationState
    custom_summary: str | None = None
    custom_description: str | None = None

    def query_text(self) -> str:
        return (SQL_DIR / self.sql_file).read_text(encoding="utf-8")


FRESHNESS = AlertSpec(
    name="advent2026-freshness",
    sql_file="alert_freshness.sql",
    source_column="missing_hours",
    source_display="予測が足りない時間数",
    operator=Op.GREATER_THAN,
    threshold=static_value(0),
    cron=CRON_HOURLY_AT_50,
    notify_on_ok=True,
    empty_result_state=State.ERROR,  # 集計だけのクエリなので常に1行返る
    custom_summary=CUSTOM_SUMMARY,
    custom_description=CUSTOM_DESCRIPTION,
)

MAE = AlertSpec(
    name="advent2026-mae",
    sql_file="alert_mae.sql",
    source_column="mae",
    source_display="直近24時間のMAE",
    operator=Op.GREATER_THAN,
    threshold=column_value("mae_limit", "検証期間のMAEの1.5倍"),
    cron=CRON_HOURLY_AT_50,
    notify_on_ok=True,
    empty_result_state=State.TRIGGERED,  # 実績つきの予測が1件もないときも知らせる
    custom_summary=CUSTOM_SUMMARY,
    custom_description=CUSTOM_DESCRIPTION,
)

COST = AlertSpec(
    name="advent2026-cost",
    sql_file="alert_cost.sql",
    source_column="daily_dbu",
    source_display="前日のDBU使用量",
    operator=Op.GREATER_THAN,
    threshold=static_value(DAILY_DBU_LIMIT),
    cron=CRON_DAILY_AT_12,
    notify_on_ok=False,  # 翌日に下がったことは知らせない
    empty_result_state=State.ERROR,  # 集計だけのクエリなので常に1行返る
    # テンプレートは指定せず、既定のテンプレートと比べる
)

ALERT_SPECS = [FRESHNESS, MAE, COST]


def find_warehouse_id(w: WorkspaceClient, name: str = WAREHOUSE_NAME) -> str:
    for wh in w.warehouses.list():
        if wh.name == name:
            return wh.id
    raise LookupError(f"SQL warehouse {name}が見つかりません")


def build_evaluation(spec: AlertSpec, email: str) -> sql_service.AlertV2Evaluation:
    return sql_service.AlertV2Evaluation(
        source=sql_service.AlertV2OperandColumn(name=spec.source_column, display=spec.source_display),
        comparison_operator=spec.operator,
        threshold=spec.threshold,
        empty_result_state=spec.empty_result_state,
        notification=sql_service.AlertV2Notification(
            subscriptions=[sql_service.AlertV2Subscription(user_email=email)],
            notify_on_ok=spec.notify_on_ok,
            retrigger_seconds=0,  # 条件を満たしたときの1回だけ通知する
        ),
    )


def cron_schedule(cron: str, paused: bool = False) -> sql_service.CronSchedule:
    return sql_service.CronSchedule(
        quartz_cron_schedule=cron,
        timezone_id=TIMEZONE_ID,
        pause_status=(
            sql_service.SchedulePauseStatus.PAUSED if paused else sql_service.SchedulePauseStatus.UNPAUSED
        ),
    )


def build_alert(spec: AlertSpec, warehouse_id: str, email: str) -> sql_service.AlertV2:
    return sql_service.AlertV2(
        display_name=spec.name,
        query_text=spec.query_text(),
        warehouse_id=warehouse_id,
        parent_path=PARENT_PATH,
        evaluation=build_evaluation(spec, email),
        schedule=cron_schedule(spec.cron),
        custom_summary=spec.custom_summary,
        custom_description=spec.custom_description,
    )


def find_alert(w: WorkspaceClient, name: str) -> sql_service.AlertV2 | None:
    for alert in w.alerts_v2.list_alerts():
        if alert.display_name == name and alert.lifecycle_state != sql_service.AlertLifecycleState.DELETED:
            return alert
    return None


def upsert_alert(w: WorkspaceClient, spec: AlertSpec, warehouse_id: str, email: str) -> sql_service.AlertV2:
    alert = build_alert(spec, warehouse_id, email)
    current = find_alert(w, spec.name)
    if current is None:
        return w.alerts_v2.create_alert(alert)
    alert.parent_path = None
    return w.alerts_v2.update_alert(id=current.id, alert=alert, update_mask=UPDATE_MASK)


def _update(w: WorkspaceClient, alert: sql_service.AlertV2, update_mask: str) -> sql_service.AlertV2:
    # TODO(確認): get_alertで得た出力専用の項目(evaluation.stateやlast_evaluated_atなど)を含めて送っても無視されるか
    # update_maskには"schedule.pause_status"のような入れ子の項目名も書けるが、ここでは最上位の項目で丸ごと置き換える
    alert.parent_path = None
    return w.alerts_v2.update_alert(id=alert.id, alert=alert, update_mask=update_mask)


def set_schedule(w: WorkspaceClient, alert_id: str, cron: str, paused: bool = False) -> sql_service.AlertV2:
    alert = w.alerts_v2.get_alert(alert_id)
    alert.schedule = cron_schedule(cron, paused)
    return _update(w, alert, "schedule")


def force_trigger(w: WorkspaceClient, alert_id: str) -> sql_service.AlertV2:
    """比較演算子をIS_NOT_NULLにして、比べる列に値があれば必ずTRIGGEREDになるようにする。"""
    alert = w.alerts_v2.get_alert(alert_id)
    alert.evaluation.comparison_operator = Op.IS_NOT_NULL
    alert.evaluation.threshold = None  # IS_NULLとIS_NOT_NULLはしきい値を取らない
    return _update(w, alert, "evaluation")


def force_ok(w: WorkspaceClient, alert_id: str) -> sql_service.AlertV2:
    """比較演算子をIS_NULLにして、比べる列に値があれば必ずOKになるようにする。"""
    alert = w.alerts_v2.get_alert(alert_id)
    alert.evaluation.comparison_operator = Op.IS_NULL
    alert.evaluation.threshold = None
    return _update(w, alert, "evaluation")


def restore_evaluation(w: WorkspaceClient, alert_id: str, spec: AlertSpec, email: str) -> sql_service.AlertV2:
    alert = w.alerts_v2.get_alert(alert_id)
    alert.evaluation = build_evaluation(spec, email)
    return _update(w, alert, "evaluation")


@dataclass
class Observation:
    observed_at: datetime
    state: str | None
    last_evaluated_at: datetime | None


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def observe(w: WorkspaceClient, alert_id: str) -> Observation:
    evaluation = w.alerts_v2.get_alert(alert_id).evaluation
    return Observation(
        observed_at=datetime.now(timezone.utc),
        state=evaluation.state.value if evaluation and evaluation.state else None,
        last_evaluated_at=parse_ts(evaluation.last_evaluated_at if evaluation else None),
    )


def watch_alert(
    w: WorkspaceClient,
    alert_id: str,
    *,
    since: datetime,
    until_state: sql_service.AlertEvaluationState | None = None,
    timeout_s: int = 1200,
    interval_s: int = 10,
) -> list[Observation]:
    """状態か最後の評価の時刻が変わるたびに記録する。since以降の評価でuntil_stateになったら止める。"""
    seen: list[Observation] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        obs = observe(w, alert_id)
        if not seen or (obs.state, obs.last_evaluated_at) != (seen[-1].state, seen[-1].last_evaluated_at):
            seen.append(obs)
        if (
            until_state is not None
            and obs.state == until_state.value
            and obs.last_evaluated_at is not None
            and obs.last_evaluated_at > since
        ):
            break
        time.sleep(interval_s)
    return seen
