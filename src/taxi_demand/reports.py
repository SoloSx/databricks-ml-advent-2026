"""モデル評価の成果物(ゾーン別の誤差のCSV、図、要約のJSON)をUnity Catalogのボリュームに書く。"""

from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd

from taxi_demand.evaluate import plot_zone_mae, regression_metrics, zone_errors

ARTIFACTS_ROOT = "/Volumes/advent2026/ml/artifacts"


def report_dir(model_name: str, version: str | int, period: str) -> str:
    """登録モデルのバージョンと評価した期間ごとのディレクトリ。パスはASCII文字だけにする。"""
    return f"{ARTIFACTS_ROOT}/{model_name.split('.')[-1]}/v{version}/{period}"


def write_bytes(path: str, data: bytes) -> None:
    """ボリュームのファイルを1回の書き込みで作る(追記もseekもしない)。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def save_evaluation_report(
    scored: pd.DataFrame, out_dir: str, metadata: dict, label: str = "pickup_count"
) -> dict[str, str]:
    """予測と実績を並べたDataFrameから、指標、ゾーン別の誤差、図を作って書き、パスを返す。"""
    paths = {
        "zone_errors": f"{out_dir}/zone_errors.csv",
        "zone_mae": f"{out_dir}/zone_mae_top20.png",
        "summary": f"{out_dir}/summary.json",
    }
    zone_err = zone_errors(scored, label=label, pred="prediction")
    write_bytes(paths["zone_errors"], zone_err.to_csv(index=False).encode("utf-8"))

    fig = plot_zone_mae(zone_err, top_n=20)
    fig.axes[0].set_title(f"Top 20 zones by total absolute error ({metadata['period_label']})")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    write_bytes(paths["zone_mae"], buf.getvalue())

    summary = {
        **metadata,
        "metrics": regression_metrics(scored[label], scored["prediction"]),
        "rows": int(len(scored)),
        "zones": int(scored["zone_id"].nunique()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": paths,
    }
    write_bytes(paths["summary"], json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"))
    return paths
