# Databricks notebook source
import json
import sys
import time

import pandas as pd
from pyspark.sql import functions as F


# COMMAND ----------

# MAGIC %run ./_bootstrap

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "UTC")

from taxi_demand.maintenance import (  # noqa: E402
    BENCH_OFF, BENCH_ON, CATALOG, SERIES_TABLES, SOURCE_TABLE,
    create_bench_tables, history_by_operation, load_bench_tables,
    po_evaluations, po_setting, table_layout,
)

# COMMAND ----------

TARGETS = [("CATALOG", CATALOG)] + [("SCHEMA", f"{CATALOG}.{s}") for s in ["raw", "features", "ml", "sdp"]]
for kind, name in TARGETS:
    print(kind, name, "->", po_setting(spark, kind, name))

# COMMAND ----------

spark.sql(f"ALTER CATALOG {CATALOG} ENABLE PREDICTIVE OPTIMIZATION")
for kind, name in TARGETS:
    print(kind, name, "->", po_setting(spark, kind, name))

# COMMAND ----------

CATALOG_WAS_DISABLED = False  # 1回目の出力を見て設定する
if CATALOG_WAS_DISABLED:
    for t in [SOURCE_TABLE, f"{CATALOG}.features.zone_hourly_demand"]:
        spark.sql(f"VACUUM {t}")

# COMMAND ----------

display(pd.DataFrame([table_layout(spark, t) for t in SERIES_TABLES]))

for t in SERIES_TABLES:
    try:
        print(t)
        display(history_by_operation(spark, t))
    except Exception as e:
        print(t, type(e).__name__, str(e)[:200])

# COMMAND ----------

if table_layout(spark, SOURCE_TABLE).get("cluster_by_auto") != "true":
    spark.sql(f"ALTER TABLE {SOURCE_TABLE} CLUSTER BY AUTO")
display(pd.DataFrame([table_layout(spark, SOURCE_TABLE)]))

# COMMAND ----------

t0 = time.time()
create_bench_tables(spark)
load_bench_tables(spark)
print(f"作成と追記: {time.time() - t0:.0f}秒")
display(pd.DataFrame([table_layout(spark, t) for t in (BENCH_ON, BENCH_OFF)]))

# COMMAND ----------

spark.sql(f"ALTER TABLE {BENCH_ON} ENABLE PREDICTIVE OPTIMIZATION")
spark.sql(f"VACUUM {BENCH_ON}")
print("enabled_at(UTC):", spark.sql("SELECT current_timestamp()").first()[0])
spark.sql(f"""
ALTER TABLE {BENCH_ON}
SET TBLPROPERTIES ('delta.deletedFileRetentionDuration' = 'interval 1 day')
""")
display(pd.DataFrame([table_layout(spark, t) for t in (BENCH_ON, BENCH_OFF)]))

# COMMAND ----------

display(pd.DataFrame([table_layout(spark, t) for t in (BENCH_ON, BENCH_OFF)]))
display(history_by_operation(spark, BENCH_ON))
display(history_by_operation(spark, BENCH_OFF))
try:
    print(json.dumps(po_evaluations(spark, BENCH_ON), indent=2, ensure_ascii=False, default=str))
except Exception as e:  # Databricks Runtime 18 LTSより前などで取れない場合も、下のセルは続ける
    print("predictive_optimization_evaluations:", type(e).__name__, str(e)[:200])

# 有効にした時刻は、Step.7で実行したVACUUMの履歴から取る。取れない場合はENABLED_ATを使う
# VACUUMは、DESCRIBE HISTORYにVACUUM STARTとVACUUM ENDの2つの操作として残る
ENABLED_AT = None  # Step.7で表示された時刻を"YYYY-MM-DD hh:mm:ss"の形の文字列で入れる
enabled_at = (
    spark.sql(f"DESCRIBE HISTORY {BENCH_ON}")
    .where(F.col("operation").startswith("VACUUM"))
    .agg(F.min("timestamp"))
    .first()[0]
) or ENABLED_AT
if enabled_at is None:
    raise ValueError("ENABLED_ATにStep.7で表示された時刻を入れてください")
# table_nameはテーブル名だけで、カタログとスキーマは別の列に入る
display(spark.sql(f"""
SELECT operation_type, operation_status, start_time, end_time,
       timestampdiff(MINUTE, TIMESTAMP '{enabled_at}', start_time) AS minutes_after_enable,
       operation_metrics, usage_quantity
FROM system.storage.predictive_optimization_operations_history
WHERE catalog_name = '{CATALOG}' AND schema_name = 'raw' AND table_name = 'yellow_trips_po_on'
ORDER BY start_time
"""))

# COMMAND ----------

display(spark.sql(f"""
SELECT schema_name, table_name, operation_type, operation_status,
       COUNT(*) AS n_ops, MIN(start_time) AS first_start, MAX(end_time) AS last_end,
       SUM(usage_quantity) AS estimated_dbu
FROM system.storage.predictive_optimization_operations_history
WHERE catalog_name = '{CATALOG}' AND start_time >= TIMESTAMP '2026-12-01 00:00:00'
GROUP BY ALL
ORDER BY schema_name, table_name, operation_type, operation_status
"""))

# COMMAND ----------

display(spark.sql("""
SELECT query_tags['query'] AS query, query_tags['table'] AS table_key, query_tags['phase'] AS phase,
       COUNT(*) AS n_runs,
       median(total_duration_ms) AS median_total_ms,
       median(execution_duration_ms) AS median_exec_ms,
       median(read_files) AS median_read_files,
       median(pruned_files) AS median_pruned_files,
       median(read_bytes) AS median_read_bytes,
       max(CAST(from_result_cache AS INT)) AS any_from_cache
FROM system.query.history
WHERE query_tags['bench'] = 'po' AND query_tags['day'] = '10'
  AND query_tags['phase'] IN ('t0', 't1', 't2')
  AND query_tags['query'] <> 'warmup'
  AND execution_status = 'FINISHED'
GROUP BY ALL
ORDER BY query, table_key, phase
"""))

# COMMAND ----------

# 金額は出さず、DBUを日別に集計する。テーブルの列と使用ポリシーのタグに値が入るかも見る
display(spark.sql("""
SELECT usage_date, sku_name,
       usage_metadata.uc_table_catalog AS catalog_name,
       usage_metadata.uc_table_schema AS schema_name,
       usage_metadata.uc_table_name AS table_name,
       custom_tags['project'] AS tag_project,
       custom_tags['day'] AS tag_day,
       SUM(usage_quantity) AS dbu
FROM system.billing.usage
WHERE billing_origin_product = 'PREDICTIVE_OPTIMIZATION'
  AND usage_date >= DATE '2026-12-01'
GROUP BY ALL
ORDER BY usage_date, catalog_name, schema_name, table_name
"""))

# COMMAND ----------

for t in (BENCH_ON, BENCH_OFF):
    spark.sql(f"DROP TABLE IF EXISTS {t}")
