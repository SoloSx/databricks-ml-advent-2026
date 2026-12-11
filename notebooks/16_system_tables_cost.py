# Databricks notebook source
# MAGIC %md
# MAGIC # 16日目 System Tablesで連載の使用量を集計する
# MAGIC 使用ポリシー`advent2026-day16`を選んだサーバーレスのノートブックで実行する

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import datetime as dt

from databricks.sdk import WorkspaceClient
from pyspark.sql import Window
from pyspark.sql import functions as F

dbutils.widgets.text("start_date", "", "集計の開始日(YYYY-MM-DD)")
dbutils.widgets.text("end_date", "", "集計の終了日(YYYY-MM-DD、空なら今日)")

START_DATE = dt.date.fromisoformat(dbutils.widgets.get("start_date"))  # 空のままなら例外で止める
END_DATE = dt.date.fromisoformat(dbutils.widgets.get("end_date") or dt.date.today().isoformat())

w = WorkspaceClient()
WORKSPACE_ID = str(w.get_workspace_id())

PARAMS = {
    "workspace_id": WORKSPACE_ID,
    "start_date": START_DATE.isoformat(),
    "end_date": END_DATE.isoformat(),
}


def run_sql(query: str):
    """クエリに出てくる名前付きパラメータマーカーだけを渡して実行する"""
    args = {k: v for k, v in PARAMS.items() if f":{k}" in query}
    return spark.sql(query, args=args)


print(START_DATE, END_DATE)

# COMMAND ----------

spark.sql("""
CREATE SCHEMA IF NOT EXISTS advent2026.ops
COMMENT '監視と使用量の集計の結果(16日目〜)'
""")

spark.sql("""
CREATE TABLE IF NOT EXISTS advent2026.ops.cost_daily (
  usage_date DATE COMMENT 'system.billing.usageのusage_date',
  day STRING COMMENT '連載の日(01〜25)。割り当てられなければNULL',
  feature STRING COMMENT '機能の名前',
  resource_name STRING COMMENT 'リソースやノートブックの名前',
  attribution STRING COMMENT 'tag、resource、untrackedのどれか',
  billing_origin_product STRING,
  sku_name STRING,
  usage_unit STRING,
  usage_quantity DECIMAL(38, 6) COMMENT 'usage_unitの単位での使用量の合計',
  dbu DECIMAL(38, 6) COMMENT 'usage_unitがDBUの行のusage_quantity。ほかの単位の行はNULL',
  refreshed_at TIMESTAMP
)
COMMENT '日別、機能別の使用量(16日目で作成)'
""")

# COMMAND ----------

# (kind, リソースの名前, 作った日, 機能の名前)
RESOURCES = [
    ("warehouse", "advent2026-wh", "05", "SQL Warehouse"),
    ("pipeline", "advent2026-ops-ingest", "08", "Lakeflow Connect"),
    ("pipeline", "advent2026-demand-sdp", "09", "Lakeflow Spark Declarative Pipelines"),
    ("lakebase_project", "advent2026-online", "11", "Online Feature Store"),
    ("endpoint", "advent2026-demand", "12", "Model Serving"),
    ("lakebase_project", "advent2026-app", "13", "Lakebase"),
    ("job", "advent2026-demand-pipeline", "14", "Lakeflow Jobs"),
    ("table", "advent2026.ml.inference_log", "15", "Data Profiling"),
]
RESOURCE_SCHEMA = "resource_id STRING, resource_name STRING, kind STRING, day STRING, feature STRING"
resource_names = spark.createDataFrame(
    [(name, kind, day, feature) for kind, name, day, feature in RESOURCES],
    "resource_name STRING, kind STRING, day STRING, feature STRING",
)


def ids_from_scd2(table: str, id_col: str, name_col: str, kind: str):
    """SCD2のシステムテーブルからIDごとに最新の行を取り、名前でリソースの一覧と結合する"""
    latest = Window.partitionBy("workspace_id", id_col).orderBy(F.col("change_time").desc())
    return (
        spark.table(table)
        .where(F.col("workspace_id") == WORKSPACE_ID)
        .withColumn("rn", F.row_number().over(latest))
        .where("rn = 1")
        .select(
            F.col(id_col).cast("string").alias("resource_id"),
            F.col(name_col).alias("resource_name"),
        )
        .join(resource_names.where(F.col("kind") == kind), "resource_name")
        .select("resource_id", "resource_name", "kind", "day", "feature")
    )


parts = [
    ids_from_scd2("system.compute.warehouses", "warehouse_id", "warehouse_name", "warehouse"),
    ids_from_scd2("system.lakeflow.jobs", "job_id", "name", "job"),
    ids_from_scd2("system.lakeflow.pipelines", "pipeline_id", "name", "pipeline"),
    # Model Servingはusage_metadata.endpoint_nameに名前が入るので、名前をそのままIDにする
    resource_names.where("kind = 'endpoint'")
    .withColumn("resource_id", F.col("resource_name"))
    .select("resource_id", "resource_name", "kind", "day", "feature"),
]

# Lakebaseのプロジェクトの使用量は、usage_metadata.project_idにプロジェクトのIDが入る。
# 11日目のオンラインストアは消してあり、SDKでは一覧できないので、
# タグproject=advent2026の付いた使用量から、project_idとタグdayの組を取る
parts.append(
    spark.table("system.billing.usage")
    .where(
        (F.col("workspace_id") == WORKSPACE_ID)
        & (F.col("billing_origin_product") == "LAKEBASE")
        & (F.col("custom_tags")["project"] == "advent2026")
        & F.col("usage_metadata.project_id").isNotNull()
    )
    .select(F.col("usage_metadata.project_id").alias("resource_id"), F.col("custom_tags")["day"].alias("day"))
    .distinct()
    .join(resource_names.where(F.col("kind") == "lakebase_project"), "day")
    .select("resource_id", "resource_name", "kind", "day", "feature")
)

# タグのない使用量だけのリソースは、検証1の出力でIDを確かめてから、(ID, 名前, kind, day, feature)の形でここに足す
MANUAL_RESOURCE_IDS = [
    # 14日目のpublish_onlineのために作り直したオンラインストア(消してあり、タグも付いていない)
    ("<14日目に作り直したストアのproject_id>", "advent2026-online", "lakebase_project", "14", "Online Feature Store"),
    # 14日目にマテリアライズを作り直したときに、もう一度作り直したオンラインストア(同上)
    ("<14日目に2回目に作り直したストアのproject_id>", "advent2026-online", "lakebase_project", "14", "Online Feature Store"),
]
sdk_rows = list(MANUAL_RESOURCE_IDS)

for kind, name, day, feature in RESOURCES:
    if kind == "table":
        table_info = w.tables.get(full_name=name)
        # TableInfo.table_idは、Data Profilingの使用量のusage_metadata.table_idと同じ値が入る
        sdk_rows.append((table_info.table_id, name, kind, day, feature))

parts.append(spark.createDataFrame(sdk_rows, RESOURCE_SCHEMA))

advent_resources = parts[0]
for part in parts[1:]:
    advent_resources = advent_resources.unionByName(part)
advent_resources = advent_resources.dropDuplicates(["kind", "resource_id"])
advent_resources.createOrReplaceTempView("advent_resources")
display(advent_resources.orderBy("day", "kind"))

# COMMAND ----------

CLASSIFIED_CTE = """
WITH usage_in_range AS (
  SELECT *
  FROM system.billing.usage
  WHERE workspace_id = :workspace_id
    AND usage_date BETWEEN CAST(:start_date AS DATE) AND CAST(:end_date AS DATE)
),
matched AS (
  SELECT
    u.*,
    COALESCE(rp.resource_name, re.resource_name, rd.resource_name,
             rt.resource_name, rw.resource_name, rj.resource_name) AS matched_name,
    COALESCE(rp.day, re.day, rd.day, rt.day, rw.day, rj.day) AS matched_day,
    COALESCE(rp.feature, re.feature, rd.feature, rt.feature, rw.feature, rj.feature) AS matched_feature,
    NULLIF(regexp_extract(u.usage_metadata.notebook_path, '/notebooks/([0-9]{2})_', 1), '') AS notebook_day,
    NULLIF(regexp_extract(u.usage_metadata.notebook_path, '([^/]+)$', 1), '') AS notebook_name
  FROM usage_in_range u
  LEFT JOIN advent_resources rp
    ON rp.kind = 'pipeline' AND rp.resource_id = u.usage_metadata.dlt_pipeline_id
  LEFT JOIN advent_resources re
    ON re.kind = 'endpoint' AND re.resource_id = u.usage_metadata.endpoint_name
  LEFT JOIN advent_resources rd
    ON rd.kind = 'lakebase_project' AND rd.resource_id = u.usage_metadata.project_id
  LEFT JOIN advent_resources rt
    ON rt.kind = 'table' AND rt.resource_id = u.usage_metadata.table_id
  LEFT JOIN advent_resources rw
    ON rw.kind = 'warehouse' AND rw.resource_id = u.usage_metadata.warehouse_id
  LEFT JOIN advent_resources rj
    ON rj.kind = 'job' AND rj.resource_id = u.usage_metadata.job_id
),
classified AS (
  SELECT
    m.usage_date,
    m.usage_start_time,
    m.usage_end_time,
    m.record_type,
    m.billing_origin_product,
    m.sku_name,
    m.usage_unit,
    m.usage_quantity,
    CASE WHEN m.usage_unit = 'DBU' THEN m.usage_quantity END AS dbu,
    m.usage_metadata,
    m.custom_tags,
    CASE
      WHEN m.custom_tags['project'] = 'advent2026' THEN 'tag'
      WHEN m.matched_name IS NOT NULL OR m.notebook_day IS NOT NULL THEN 'resource'
      ELSE 'untracked'
    END AS attribution,
    CASE WHEN m.custom_tags['project'] = 'advent2026' THEN m.custom_tags['day'] END AS tag_day,
    -- 使用ポリシーの選び忘れで別の日のタグが付くことがあるので、リソースとノートブックのパスから分かる日を先に使う
    COALESCE(
      m.matched_day,
      m.notebook_day,
      CASE WHEN m.custom_tags['project'] = 'advent2026' THEN m.custom_tags['day'] END
    ) AS day,
    COALESCE(
      m.matched_feature,
      CASE
        WHEN m.billing_origin_product = 'INTERACTIVE' THEN 'サーバーレスのノートブック'
        WHEN m.billing_origin_product = 'JOBS' THEN 'Lakeflow Jobs'
        WHEN m.billing_origin_product = 'SQL' AND m.usage_metadata.warehouse_id IS NOT NULL THEN 'SQL Warehouse'
        WHEN m.billing_origin_product = 'SQL' THEN 'マテリアライズドビュー'
        WHEN m.billing_origin_product = 'DLT' THEN 'Lakeflow Spark Declarative Pipelines'
        WHEN m.billing_origin_product = 'LAKEFLOW_CONNECT' THEN 'Lakeflow Connect'
        WHEN m.billing_origin_product = 'MODEL_SERVING' THEN 'Model Serving'
        WHEN m.billing_origin_product = 'AI_GATEWAY' THEN 'AI Gateway'
        WHEN m.billing_origin_product = 'FEATURE_STORE' THEN 'Feature Storeのマテリアライズ'
        WHEN m.billing_origin_product IN ('DATABASE', 'LAKEBASE') THEN 'Lakebase'
        WHEN m.billing_origin_product IN ('DATA_QUALITY_MONITORING', 'LAKEHOUSE_MONITORING') THEN 'Data Profiling'
        WHEN m.billing_origin_product = 'PREDICTIVE_OPTIMIZATION' THEN 'Predictive Optimization'
        WHEN m.billing_origin_product = 'NETWORKING' THEN 'ネットワーク'
        ELSE m.billing_origin_product
      END
    ) AS feature,
    COALESCE(m.matched_name, m.notebook_name) AS resource_name
  FROM matched m
)
"""

daily = run_sql(CLASSIFIED_CTE + """
SELECT
  usage_date, day, feature, resource_name, attribution,
  billing_origin_product, sku_name, usage_unit,
  CAST(SUM(usage_quantity) AS DECIMAL(38, 6)) AS usage_quantity,
  CAST(SUM(dbu) AS DECIMAL(38, 6)) AS dbu,
  current_timestamp() AS refreshed_at
FROM classified
GROUP BY usage_date, day, feature, resource_name, attribution,
         billing_origin_product, sku_name, usage_unit
HAVING SUM(usage_quantity) <> 0
""")
daily.createOrReplaceTempView("cost_daily_new")
display(daily.orderBy("usage_date", "day", "feature"))

# COMMAND ----------

# REPLACE WHEREの述語に書ける関数は限られ、CASTは含まれないので、比較演算子だけで書く
# REPLACE WHEREの述語のパラメータマーカーは、サーバーレスの環境バージョン6で使えた
run_sql("""
INSERT INTO advent2026.ops.cost_daily
REPLACE WHERE usage_date >= :start_date AND usage_date <= :end_date
SELECT
  usage_date, day, feature, resource_name, attribution,
  billing_origin_product, sku_name, usage_unit,
  usage_quantity, dbu, refreshed_at
FROM cost_daily_new
""")

display(run_sql("""
SELECT COUNT(*) AS row_count, MIN(usage_date) AS first_date, MAX(usage_date) AS last_date,
       SUM(dbu) AS dbu, COUNT_IF(dbu IS NULL) AS non_dbu_rows
FROM advent2026.ops.cost_daily
WHERE usage_date BETWEEN CAST(:start_date AS DATE) AND CAST(:end_date AS DATE)
"""))

# COMMAND ----------

display(run_sql("""
SELECT
  attribution,
  usage_unit,
  SUM(usage_quantity) AS usage_quantity,
  ROUND(SUM(usage_quantity) / SUM(SUM(usage_quantity)) OVER (PARTITION BY usage_unit) * 100, 1) AS share_pct
FROM advent2026.ops.cost_daily
WHERE usage_date BETWEEN CAST(:start_date AS DATE) AND CAST(:end_date AS DATE)
GROUP BY attribution, usage_unit
ORDER BY usage_unit, attribution
"""))

# COMMAND ----------

display(run_sql(CLASSIFIED_CTE + """
SELECT
  billing_origin_product,
  sku_name,
  usage_unit,
  usage_metadata.notebook_path,
  usage_metadata.job_name,
  usage_metadata.warehouse_id,
  usage_metadata.dlt_pipeline_id,
  usage_metadata.endpoint_name,
  usage_metadata.project_id,
  usage_metadata.table_id,
  to_json(custom_tags) AS custom_tags_json,
  SUM(usage_quantity) AS usage_quantity,
  SUM(dbu) AS dbu
FROM classified
WHERE attribution = 'untracked'
   OR (attribution = 'tag' AND day IS NULL)
GROUP BY ALL
ORDER BY dbu DESC NULLS LAST, usage_quantity DESC
"""))

# タグのdayと、リソースやノートブックのパスから分かる日が食い違った使用量
display(run_sql(CLASSIFIED_CTE + """
SELECT
  tag_day,
  day,
  feature,
  resource_name,
  billing_origin_product,
  SUM(dbu) AS dbu
FROM classified
WHERE tag_day IS NOT NULL AND tag_day <> day
GROUP BY ALL
ORDER BY dbu DESC NULLS LAST
"""))

# COMMAND ----------

for group_col in ["feature", "day", "usage_date"]:
    display(run_sql(f"""
    SELECT
      {group_col},
      SUM(dbu) AS dbu,
      ROUND(SUM(dbu) / SUM(SUM(dbu)) OVER () * 100, 1) AS share_pct
    FROM advent2026.ops.cost_daily
    WHERE usage_date BETWEEN CAST(:start_date AS DATE) AND CAST(:end_date AS DATE)
    GROUP BY {group_col}
    ORDER BY {group_col}
    """))

# COMMAND ----------

display(run_sql(CLASSIFIED_CTE + """
, demand_job AS (
  SELECT job_id
  FROM (
    SELECT job_id, name, delete_time,
           ROW_NUMBER() OVER (PARTITION BY workspace_id, job_id ORDER BY change_time DESC) AS rn
    FROM system.lakeflow.jobs
    WHERE workspace_id = :workspace_id
  )
  WHERE rn = 1 AND name = 'advent2026-demand-pipeline'
),
runs AS (
  SELECT
    t.run_id,
    MAX(t.trigger_type) AS trigger_type,
    MAX(t.result_state) AS result_state,
    MIN(t.period_start_time) AS run_start,
    MAX(t.period_end_time) AS run_end
  FROM system.lakeflow.job_run_timeline t
  JOIN demand_job j ON t.job_id = j.job_id
  WHERE t.workspace_id = :workspace_id
    AND t.period_start_time >= CAST(:start_date AS TIMESTAMP)
    AND t.period_start_time < CAST(:end_date AS TIMESTAMP) + INTERVAL 1 DAY
  GROUP BY t.run_id
),
run_usage AS (
  SELECT
    usage_metadata.job_run_id AS run_id,
    SUM(dbu) AS dbu
  FROM classified
  WHERE usage_metadata.job_id IN (SELECT job_id FROM demand_job)
  GROUP BY usage_metadata.job_run_id
)
SELECT
  r.run_id, r.trigger_type, r.result_state, r.run_start, r.run_end,
  timestampdiff(SECOND, r.run_start, r.run_end) AS run_seconds,
  u.dbu
FROM runs r
LEFT JOIN run_usage u ON u.run_id = r.run_id
ORDER BY r.run_start
"""))

# COMMAND ----------

display(run_sql("""
SELECT
  catalog_name,
  operation_type,
  usage_unit,
  SUM(usage_quantity) AS usage_quantity,
  COUNT(*) AS operations
FROM system.storage.predictive_optimization_operations_history
WHERE workspace_id = :workspace_id
  AND start_time >= CAST(:start_date AS TIMESTAMP)
  AND start_time < CAST(:end_date AS TIMESTAMP) + INTERVAL 1 DAY
GROUP BY ALL
ORDER BY catalog_name, operation_type
"""))
