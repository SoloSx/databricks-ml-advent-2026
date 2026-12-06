# Databricks notebook source
import json
import os
from datetime import datetime, timezone

dbutils.widgets.text("arrivals_dir", "/Volumes/advent2026/raw/landing/arrivals")
ARRIVALS_DIR = dbutils.widgets.get("arrivals_dir")

started_at = datetime.now(timezone.utc)
files = []
for root, _dirs, names in os.walk(ARRIVALS_DIR):
    for name in names:
        path = os.path.join(root, name)
        stat = os.stat(path)
        files.append(
            {
                "path": path,
                "bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            }
        )
files.sort(key=lambda f: f["modified_at"])
for f in files:
    print(f["modified_at"], f["bytes"], f["path"])

dbutils.notebook.exit(json.dumps({"task_started_at": started_at.isoformat(timespec="seconds"), "files": files}))
