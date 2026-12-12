# Databricks notebook source
# 各ノートブックの先頭から %run ./_bootstrap で読み込む(21日目。24日目でジョブのパラメータrepo_rootを足した)
import os
import sys
from pathlib import Path

MARKER = "src/taxi_demand/__init__.py"


def _param_root() -> list[tuple[str, str]]:
    """ジョブのパラメータrepo_root。バンドルが${workspace.file_path}を入れる。手で実行したときは空。"""
    try:
        value = dbutils.widgets.get("repo_root").strip()  # noqa: F821
    except Exception:  # ウィジェットがないとき
        return []
    return [("param", value)] if value else []


def find_repo_root() -> tuple[str, str]:
    """パラメータ、作業ディレクトリ、sys.pathの各要素から親へたどり、MARKERがあるディレクトリと、見つけた方法を返す。"""
    candidates = _param_root() + [("cwd", os.getcwd())] + [("sys.path", p) for p in sys.path if p]
    for how, start in candidates:
        start_path = Path(start)
        for d in (start_path, *start_path.parents):
            if (d / MARKER).is_file():
                return str(d), how
    raise RuntimeError(f"{MARKER}が見つからない。cwd={os.getcwd()} sys.path={sys.path[:8]}")


REPO_ROOT, REPO_ROOT_FOUND_BY = find_repo_root()
SRC_DIR = f"{REPO_ROOT}/src"  # 3日目、12日目、13日目のノートブックはSRC_DIRを使う
if SRC_DIR in sys.path:
    sys.path.remove(SRC_DIR)
sys.path.insert(0, SRC_DIR)

import taxi_demand  # noqa: E402

if not Path(taxi_demand.__file__).resolve().is_relative_to(Path(SRC_DIR).resolve()):
    raise RuntimeError(f"taxi_demandを{taxi_demand.__file__}から読んだ。{SRC_DIR}ではない")
print(f"REPO_ROOT={REPO_ROOT} ({REPO_ROOT_FOUND_BY})")
