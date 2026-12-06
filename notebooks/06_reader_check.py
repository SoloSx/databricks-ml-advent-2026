# Databricks notebook source
# 6日目: サービスプリンシパルの権限で、共有カタログの見え方と読み取りを確かめる
import json

dbutils.widgets.text("table", "")
TABLE = dbutils.widgets.get("table")
catalog = TABLE.split(".")[0]

result = {"catalog_visible": catalog in [row[0] for row in spark.sql("SHOW CATALOGS").collect()]}
try:
    # 共有テーブル全体を読まないよう、1行だけ読む
    result["rows"] = len(spark.sql(f"SELECT lat, lng, year, month FROM {TABLE} LIMIT 1").collect())
except Exception as e:  # 読めないときはエラーの種類と冒頭を返す
    result["error"] = f"{type(e).__name__}: {str(e)[:300]}"

dbutils.notebook.exit(json.dumps(result))
