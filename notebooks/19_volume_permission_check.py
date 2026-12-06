# Databricks notebook source
import json
import os
import uuid

import pandas as pd

LANDING = "/Volumes/advent2026/raw/landing"
ARTIFACTS = "/Volumes/advent2026/ml/artifacts"

# 所有者のノートブックのジョブが、Step.6のout_dirを渡す
dbutils.widgets.text("report_dir", "")
REPORT_DIR = dbutils.widgets.get("report_dir")
PROBE = f"{ARTIFACTS}/permission_check/{uuid.uuid4().hex}.txt"


def write_probe() -> str:
    os.makedirs(os.path.dirname(PROBE), exist_ok=True)
    with open(PROBE, "w") as f:
        f.write("written by the permission check service principal\n")
    return PROBE


checks = {
    "information_schema.volumes": lambda: [
        (r.volume_schema, r.volume_name)
        for r in spark.sql(
            "SELECT volume_schema, volume_name FROM advent2026.information_schema.volumes ORDER BY 1, 2"
        ).collect()
    ],
    # ドキュメントの列名volumeNameでは読めなかったので、返った列名ごと出す
    "SHOW VOLUMES IN advent2026.ml": lambda: [
        r.asDict() for r in spark.sql("SHOW VOLUMES IN advent2026.ml").collect()
    ],
    "os.listdir(artifacts)": lambda: sorted(os.listdir(REPORT_DIR)),
    "dbutils.fs.ls(artifacts)": lambda: [f.name for f in dbutils.fs.ls(REPORT_DIR)],
    "pandas.read_csv(artifacts)": lambda: len(pd.read_csv(f"{REPORT_DIR}/zone_errors.csv")),
    "spark.read.csv(artifacts)": lambda: spark.read.option("header", True)
    .csv(f"{REPORT_DIR}/zone_errors.csv")
    .count(),
    "write(artifacts)": write_probe,
    "remove(artifacts)": lambda: os.remove(PROBE) or "removed",
    "os.listdir(landing)": lambda: sorted(os.listdir(f"{LANDING}/tlc/yellow")),
    "spark.read.parquet(landing)": lambda: spark.read.parquet(
        f"{LANDING}/tlc/yellow/yellow_tripdata_2025-01.parquet"
    ).count(),
}

results = {}
for name, check in checks.items():
    try:
        results[name] = f"OK  {check()}"
    except Exception as e:
        message = str(e).splitlines()[0] if str(e) else ""
        results[name] = f"NG  {type(e).__name__}: {message[:200]}"
    print(name, results[name])

# 所有者のノートブックが、ジョブの実行の出力として読む
dbutils.notebook.exit(json.dumps(results, ensure_ascii=False, default=str))
