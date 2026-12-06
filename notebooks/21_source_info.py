# Databricks notebook source
# MAGIC %run ./_bootstrap

# COMMAND ----------

import json

from databricks.sdk import WorkspaceClient

from taxi_demand.fingerprint import fingerprint, read_package

dbutils.widgets.text("job_run_id", "")

info = {
    "repo_root": REPO_ROOT,
    "found_by": REPO_ROOT_FOUND_BY,
    "cwd": os.getcwd(),
    "sys_path_head": sys.path[:6],
    "taxi_demand_file": taxi_demand.__file__,
    "code_mark": getattr(taxi_demand, "CODE_MARK", None),
    "fingerprint": fingerprint(read_package(REPO_ROOT)),
    "used_commit": None,
}
job_run_id = dbutils.widgets.get("job_run_id").strip()
if job_run_id:
    run = WorkspaceClient().jobs.get_run(run_id=int(job_run_id))
    snapshot = run.git_source.git_snapshot if run.git_source else None
    info["used_commit"] = snapshot.used_commit if snapshot else None
print(json.dumps(info, ensure_ascii=False, indent=2))

# COMMAND ----------

dbutils.notebook.exit(json.dumps(info, ensure_ascii=False))
