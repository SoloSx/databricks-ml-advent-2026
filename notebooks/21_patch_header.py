# Databricks notebook source
# notebooks/の各ノートブックで、srcの場所を決める行を %run ./_bootstrap のセルに置き換える(21日目)
import base64
import re

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ExportFormat, ImportFormat, Language, ObjectType

dbutils.widgets.text("git_folder", "")  # 例: /Workspace/Users/<user-name>/dev/databricks-ml-advent-2026
dbutils.widgets.dropdown("dry_run", "true", ["true", "false"])

# COMMAND ----------

RUN_CELL = "\n# COMMAND ----------\n\n# MAGIC %run ./_bootstrap\n\n# COMMAND ----------\n\n"
PATTERNS = [
    # 1日目、2日目、9日目〜11日目、14日目、15日目、17日目〜20日目: ワークスペースの絶対パスを固定している
    re.compile(
        r'(?:# リポジトリを置いた[^\n]*\n)?'
        r'REPO_ROOT = "/Workspace/[^"]+"[^\n]*\n'  # 行末のコメントも含める
        r'sys\.path\.append\(f"\{REPO_ROOT\}/src"\)\n'
    ),
    # 3日目、12日目、13日目: 作業ディレクトリからの相対パス
    re.compile(r'SRC_DIR = os\.path\.abspath\("\.\./src"\)\nsys\.path\.append\(SRC_DIR\)\n'),
    # 4日目: 作業ディレクトリからの相対パス
    re.compile(r'sys\.path\.append\(os\.path\.abspath\("\.\./src"\)\)\n'),
]
SKIP = {"_bootstrap", "21_patch_header", "21_source_info"}

w = WorkspaceClient()
folder = dbutils.widgets.get("git_folder").rstrip("/")
dry_run = dbutils.widgets.get("dry_run") == "true"
results = []
for obj in w.workspace.list(f"{folder}/notebooks"):
    name = obj.path.rsplit("/", 1)[-1]
    if obj.object_type != ObjectType.NOTEBOOK or obj.language != Language.PYTHON or name in SKIP:
        continue
    exported = w.workspace.export(obj.path, format=ExportFormat.SOURCE)
    source = base64.b64decode(exported.content).decode("utf-8")
    patched, replaced = source, 0
    for pattern in PATTERNS:
        patched, n = pattern.subn(RUN_CELL, patched)
        replaced += n
    results.append({
        "notebook": name,
        "replaced": replaced,
        "leftover_sys_path_append": "sys.path.append" in patched,
    })
    if replaced and not dry_run:
        w.workspace.import_(
            obj.path,
            content=base64.b64encode(patched.encode("utf-8")).decode("ascii"),
            format=ImportFormat.SOURCE,
            language=Language.PYTHON,
            overwrite=True,
        )

display(spark.createDataFrame(results))
