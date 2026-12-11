"""AI/BIダッシュボード「advent2026 需要予測モニタ」の定義を組み立てる。

組み立てた辞書をJSONにしたものが、.lvdash.jsonとLakeview APIのserialized_dashboardの中身になる。
JSONのスキーマはドキュメントにないため、databricks/bundle-examplesにあるエクスポートされたファイルの形に合わせている。
"""
from __future__ import annotations

import json
from typing import Any

DISPLAY_NAME = "advent2026 需要予測モニタ"
INFERENCE_LOG = "advent2026.ml.inference_log"
PREDICTIONS = "advent2026.ml.predictions_batch"
ZONES = "advent2026.raw.taxi_zones"
COST = "advent2026.ops.cost_daily"

# パラメータの既定値。ゾーンはzone_optionsのzone_labelと同じ書式にする
DEFAULT_ZONE = "132: JFK Airport (Queens)"
DEFAULT_PERIOD = ("2025-06-01", "2025-06-30")

# 推論ログのうちバッチ推論の行を、(zone_id, pickup_hour)ごとに最後に推論した1行に絞る
_LATEST_BATCH_LOG = f"""WITH log AS (
  SELECT zone_id, pickup_hour, prediction, label
  FROM {INFERENCE_LOG}
  WHERE source = 'batch'
    AND CAST(pickup_hour AS DATE) BETWEEN :period.min AND :period.max
  QUALIFY row_number() OVER (PARTITION BY zone_id, pickup_hour ORDER BY request_time DESC) = 1
)"""

SQL: dict[str, str] = {
    "zone_options": f"""
SELECT concat(lpad(CAST(LocationID AS STRING), 3, '0'), ': ', Zone, ' (', Borough, ')') AS zone_label
FROM {ZONES}
WHERE LocationID BETWEEN 1 AND 263
""",
    "zone_hourly": f"""
WITH pred AS (
  SELECT pickup_hour, prediction
  FROM {PREDICTIONS}
  WHERE zone_id = CAST(split_part(:zone, ':', 1) AS INT)
    AND CAST(pickup_hour AS DATE) BETWEEN :period.min AND :period.max
  QUALIFY row_number() OVER (PARTITION BY pickup_hour ORDER BY scored_at DESC) = 1
),
actual AS (
  SELECT pickup_hour, max(label) AS label
  FROM {INFERENCE_LOG}
  WHERE zone_id = CAST(split_part(:zone, ':', 1) AS INT)
    AND CAST(pickup_hour AS DATE) BETWEEN :period.min AND :period.max
  GROUP BY pickup_hour
)
SELECT pickup_hour, '予測' AS series, prediction AS pickups FROM pred
UNION ALL
SELECT pickup_hour, '実績' AS series, label AS pickups FROM actual
""",
    "overall_metrics": f"""
{_LATEST_BATCH_LOG}
SELECT
  count(*) AS n_rows,
  round(avg(abs(prediction - label)), 3) AS mae,
  round(sqrt(avg(pow(prediction - label, 2))), 3) AS rmse,
  round(try_divide(sum(abs(prediction - label)), sum(label)), 4) AS wape
FROM log
""",
    "borough_metrics": f"""
{_LATEST_BATCH_LOG}
SELECT
  z.Borough AS borough,
  count(*) AS n_rows,
  round(avg(abs(l.prediction - l.label)), 3) AS mae,
  round(try_divide(sum(abs(l.prediction - l.label)), sum(l.label)), 4) AS wape
FROM log AS l
JOIN {ZONES} AS z ON z.LocationID = l.zone_id
GROUP BY z.Borough
""",
    "zone_ranking": f"""
{_LATEST_BATCH_LOG}
SELECT
  l.zone_id,
  z.Zone AS zone,
  z.Borough AS borough,
  count(*) AS n_hours,
  sum(l.label) AS actual_pickups,
  round(avg(abs(l.prediction - l.label)), 2) AS mae,
  round(try_divide(sum(abs(l.prediction - l.label)), sum(l.label)), 3) AS wape,
  round(avg(l.prediction - l.label), 2) AS bias
FROM log AS l
JOIN {ZONES} AS z ON z.LocationID = l.zone_id
GROUP BY l.zone_id, z.Zone, z.Borough
ORDER BY mae DESC
LIMIT 20
""",
    "freshness": f"""
SELECT
  max(pickup_hour) AS latest_pickup_hour,
  max(scored_at) AS latest_scored_at,
  timestampdiff(MINUTE, max(scored_at), current_timestamp()) AS minutes_since_scored,
  current_timestamp() AS queried_at
FROM {PREDICTIONS}
""",
    "dbu_by_day": f"""
SELECT
  usage_date,
  coalesce(feature, '(未割り当て)') AS feature,
  sum(dbu) AS dbu
FROM {COST}
WHERE dbu IS NOT NULL
GROUP BY usage_date, coalesce(feature, '(未割り当て)')
""",
    "dbu_total": f"""
SELECT
  sum(dbu) AS total_dbu,
  max(refreshed_at) AS refreshed_at
FROM {COST}
""",
}

DISPLAY = {
    "zone_options": "ゾーンの選択肢",
    "zone_hourly": "選んだゾーンの実績と予測",
    "overall_metrics": "期間全体の誤差",
    "borough_metrics": "行政区別の誤差",
    "zone_ranking": "誤差の大きいゾーン",
    "freshness": "予測の鮮度",
    "dbu_by_day": "日別のDBU",
    "dbu_total": "累計のDBU",
}


# 以下のJSONの項目名、specのversion、フィルタのクエリ名は、エクスポートされたファイルから写したもので、
# ドキュメントにスキーマはない。下書きをUIで開き、13個のウィジェットがすべて表示されることを確かめた


def _string_param(keyword: str, default: str) -> dict[str, Any]:
    return {
        "displayName": keyword,
        "keyword": keyword,
        "dataType": "STRING",
        "defaultSelection": {"values": {"dataType": "STRING", "values": [{"value": default}]}},
    }


def _date_range_param(keyword: str, start: str, end: str) -> dict[str, Any]:
    # DATEの範囲の既定値には日付の文字列をそのまま書けた(例にはDATETIMEと相対指定しかない)
    return {
        "displayName": keyword,
        "keyword": keyword,
        "dataType": "DATE",
        "complexType": "RANGE",
        "defaultSelection": {
            "range": {"dataType": "DATE", "min": {"value": start}, "max": {"value": end}}
        },
    }


PARAMS: dict[str, list[dict[str, Any]]] = {
    "zone_hourly": [_string_param("zone", DEFAULT_ZONE), _date_range_param("period", *DEFAULT_PERIOD)],
    "overall_metrics": [_date_range_param("period", *DEFAULT_PERIOD)],
    "borough_metrics": [_date_range_param("period", *DEFAULT_PERIOD)],
    "zone_ranking": [_date_range_param("period", *DEFAULT_PERIOD)],
}


def datasets() -> list[dict[str, Any]]:
    out = []
    for name, sql in SQL.items():
        ds: dict[str, Any] = {
            "name": name,
            "displayName": DISPLAY[name],
            "queryLines": sql.strip().splitlines(keepends=True),
        }
        if name in PARAMS:
            ds["parameters"] = PARAMS[name]
        out.append(ds)
    return out


def _field(name: str, expression: str) -> dict[str, str]:
    return {"name": name, "expression": expression}


def _main_query(dataset: str, fields: list[dict[str, str]], disaggregated: bool) -> dict[str, Any]:
    return {
        "name": "main_query",
        "query": {"datasetName": dataset, "fields": fields, "disaggregated": disaggregated},
    }


def _frame(title: str) -> dict[str, Any]:
    return {"showTitle": True, "title": title}


def _place(widget: dict[str, Any], x: int, y: int, width: int, height: int) -> dict[str, Any]:
    return {"widget": widget, "position": {"x": x, "y": y, "width": width, "height": height}}


def text(name: str, markdown: str) -> dict[str, Any]:
    return {"name": name, "textbox_spec": markdown}


def counter(name: str, dataset: str, column: str, title: str) -> dict[str, Any]:
    return {
        "name": name,
        "queries": [_main_query(dataset, [_field(column, f"`{column}`")], disaggregated=True)],
        "spec": {
            "version": 2,
            "widgetType": "counter",
            "encodings": {"value": {"fieldName": column, "displayName": title}},
            "frame": _frame(title),
        },
    }


def chart(
    name: str,
    widget_type: str,
    dataset: str,
    x: str,
    x_scale: str,
    y: str,
    title: str,
    color: str | None = None,
) -> dict[str, Any]:
    """xごと(colorがあればxとcolorごと)にyを合計した折れ線か棒のグラフ。"""
    y_name = f"sum({y})"
    fields = [_field(x, f"`{x}`"), _field(y_name, f"SUM(`{y}`)")]
    encodings: dict[str, Any] = {
        "x": {"fieldName": x, "scale": {"type": x_scale}, "displayName": x},
        "y": {"fieldName": y_name, "scale": {"type": "quantitative"}, "displayName": y},
    }
    if color:
        fields.append(_field(color, f"`{color}`"))
        encodings["color"] = {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color}
    return {
        "name": name,
        "queries": [_main_query(dataset, fields, disaggregated=False)],
        "spec": {"version": 3, "widgetType": widget_type, "encodings": encodings, "frame": _frame(title)},
    }


# 表(specのversion 1)の列の表示の項目。エクスポートされたファイルの値を写した。
# specのallowHTMLByDefaultなどが欠けると、UIで「Invalid widget definition is imported」になる
_TABLE_COLUMN_DEFAULTS: dict[str, Any] = {
    "booleanValues": ["false", "true"],
    "imageUrlTemplate": "{{ @ }}",
    "imageTitleTemplate": "{{ @ }}",
    "imageWidth": "",
    "imageHeight": "",
    "linkUrlTemplate": "{{ @ }}",
    "linkTextTemplate": "{{ @ }}",
    "linkTitleTemplate": "{{ @ }}",
    "linkOpenInNewTab": True,
    "allowSearch": False,
    "allowHTML": False,
    "highlightLinks": False,
    "useMonospaceFont": False,
    "preserveWhitespace": False,
}


def table(name: str, dataset: str, columns: list[tuple[str, str, str]], title: str) -> dict[str, Any]:
    """columnsは(列名, 型, 見出し)。型はstring、integer、float、datetimeのどれか。"""
    display_as = {"string": "string", "integer": "number", "float": "number", "datetime": "datetime"}
    return {
        "name": name,
        "queries": [_main_query(dataset, [_field(c, f"`{c}`") for c, _, _ in columns], disaggregated=True)],
        "spec": {
            "version": 1,
            "widgetType": "table",
            "encodings": {
                "columns": [
                    {
                        **_TABLE_COLUMN_DEFAULTS,
                        "fieldName": c,
                        "type": t,
                        "displayAs": display_as[t],
                        "alignContent": "left" if t == "string" else "right",
                        "title": label,
                        "displayName": label,
                        "visible": True,
                        "order": 100000 + i,
                    }
                    for i, (c, t, label) in enumerate(columns)
                ]
            },
            "invisibleColumns": [],
            "allowHTMLByDefault": False,
            "itemsPerPage": 25,
            "paginationSize": "default",
            "condensed": True,
            "withRowNumber": False,
            "frame": _frame(title),
        },
    }


def _param_queries(keyword: str, targets: list[str]) -> tuple[list[dict], list[dict]]:
    queries, fields = [], []
    for ds in targets:
        query_name = f"parameter_{ds}_{keyword}"
        queries.append({
            "name": query_name,
            "query": {"datasetName": ds, "parameters": [{"name": keyword, "keyword": keyword}], "disaggregated": False},
        })
        fields.append({"parameterName": keyword, "queryName": query_name})
    return queries, fields


def zone_filter(name: str, targets: list[str]) -> dict[str, Any]:
    """選択肢はzone_optionsのzone_label、選んだ値はパラメータzoneに入る単一選択のフィルタ。"""
    option_query = "zone_options_zone_label"
    queries = [{
        "name": option_query,
        "query": {
            "datasetName": "zone_options",
            "fields": [
                _field("zone_label", "`zone_label`"),
                _field("zone_label_associativity", "COUNT_IF(`associative_filter_predicate_group`)"),
            ],
            "disaggregated": False,
        },
    }]
    fields = [{"fieldName": "zone_label", "queryName": option_query}]
    param_queries, param_fields = _param_queries("zone", targets)
    return {
        "name": name,
        "queries": queries + param_queries,
        "spec": {
            "version": 2,
            "widgetType": "filter-single-select",
            "encodings": {"fields": fields + param_fields},
            "frame": _frame("ゾーン"),
        },
    }


def period_filter(name: str, targets: list[str]) -> dict[str, Any]:
    """パラメータperiodに入る日付の範囲のフィルタ。"""
    queries, fields = _param_queries("period", targets)
    return {
        "name": name,
        "queries": queries,
        "spec": {
            "version": 2,
            "widgetType": "filter-date-range-picker",
            "encodings": {"fields": fields},
            "frame": _frame("期間(pickup_hourの日付)"),
        },
    }


def pages() -> list[dict[str, Any]]:
    period_targets = ["zone_hourly", "overall_metrics", "borough_metrics", "zone_ranking"]
    demand = [
        _place(text("title", f"# {DISPLAY_NAME}\nバッチ推論(14日目)と推論ログ(15日目)から、実績と予測、誤差を表示する"), 0, 0, 6, 1),
        _place(zone_filter("f_zone", ["zone_hourly"]), 0, 1, 3, 1),
        _place(period_filter("f_period", period_targets), 3, 1, 3, 1),
        _place(counter("c_mae", "overall_metrics", "mae", "MAE"), 0, 2, 2, 2),
        _place(counter("c_rmse", "overall_metrics", "rmse", "RMSE"), 2, 2, 2, 2),
        _place(counter("c_wape", "overall_metrics", "wape", "WAPE"), 4, 2, 2, 2),
        _place(chart("zone_line", "line", "zone_hourly", "pickup_hour", "temporal", "pickups",
                     "選んだゾーンの実績と予測(1時間ごと)", color="series"), 0, 4, 6, 6),
        _place(chart("borough_bar", "bar", "borough_metrics", "borough", "categorical", "mae",
                     "行政区別のMAE"), 0, 10, 3, 6),
        _place(table("ranking", "zone_ranking", [
            ("zone_id", "integer", "ゾーン"),
            ("zone", "string", "名前"),
            ("borough", "string", "行政区"),
            ("mae", "float", "MAE"),
            ("wape", "float", "WAPE"),
            ("bias", "float", "予測-実績"),
            ("actual_pickups", "float", "実績の合計"),
        ], "MAEの大きいゾーン(上位20)"), 3, 10, 3, 6),
    ]
    ops = [
        _place(counter("c_minutes", "freshness", "minutes_since_scored", "最新の予測からの経過(分)"), 0, 0, 3, 2),
        _place(counter("c_dbu", "dbu_total", "total_dbu", "累計のDBU"), 3, 0, 3, 2),
        _place(table("freshness_table", "freshness", [
            ("latest_pickup_hour", "datetime", "予測済みの最新の時刻"),
            ("latest_scored_at", "datetime", "最後に推論した時刻"),
            ("minutes_since_scored", "integer", "経過(分)"),
            ("queried_at", "datetime", "クエリを流した時刻"),
        ], "予測の鮮度"), 0, 2, 6, 2),
        _place(chart("dbu_bar", "bar", "dbu_by_day", "usage_date", "temporal", "dbu",
                     "日別、機能別のDBU", color="feature"), 0, 4, 6, 6),
    ]
    return [
        {"name": "demand", "displayName": "需要と誤差", "pageType": "PAGE_TYPE_CANVAS", "layout": demand},
        {"name": "ops", "displayName": "鮮度と使用量", "pageType": "PAGE_TYPE_CANVAS", "layout": ops},
    ]


def serialized_dashboard() -> str:
    return json.dumps({"datasets": datasets(), "pages": pages()}, ensure_ascii=False, indent=2)
