"""評価指標。"""
import numpy as np


def evaluate(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("評価する値に欠損がある")
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "wape": float(np.sum(np.abs(err)) / np.sum(y_true)),
    }


# 2日目: MLflowに記録する指標、ゾーン別の誤差、図
import matplotlib.pyplot as plt
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE、RMSE、WAPE(絶対誤差の合計 / 実績の合計)を返す"""
    return evaluate(y_true, y_pred)


def zone_errors(pdf: pd.DataFrame, label: str = "label", pred: str = "prediction") -> pd.DataFrame:
    """ゾーンごとの実績の合計、MAE、RMSE、WAPEを、絶対誤差の合計が大きい順に返す"""
    df = pdf.assign(
        abs_error=(pdf[pred] - pdf[label]).abs(),
        sq_error=(pdf[pred] - pdf[label]) ** 2,
    )
    out = (
        df.groupby("zone_id")
        .agg(
            hours=(label, "size"),
            actual_sum=(label, "sum"),
            abs_error_sum=("abs_error", "sum"),
            mae=("abs_error", "mean"),
            mse=("sq_error", "mean"),
        )
        .reset_index()
    )
    out["rmse"] = np.sqrt(out["mse"])
    out["wape"] = (out["abs_error_sum"] / out["actual_sum"]).where(out["actual_sum"] > 0)
    return out.drop(columns="mse").sort_values("abs_error_sum", ascending=False).reset_index(drop=True)


def plot_zone_mae(zone_err: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """絶対誤差の合計が大きいゾーンのMAEの棒グラフ"""
    top = zone_err.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(top["zone_id"].astype(str), top["mae"])
    ax.set_xlabel("zone_id")
    ax.set_ylabel("MAE")
    ax.set_title(f"Top {top_n} zones by total absolute error (validation)")
    fig.tight_layout()
    return fig
