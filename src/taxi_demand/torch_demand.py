"""23日目: 過去168時間の乗車数とゾーンの埋め込みで、次の1時間の乗車数を予測するPyTorchのモデル。"""
from __future__ import annotations

import time
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from taxi_demand.grid import HISTORY, ZONE_MAX, ZONE_MIN, period_hours


class WindowData:
    """グリッドをdeviceのメモリに置き、(ゾーン, 時刻)の組から入力と正解を切り出す。"""

    def __init__(self, grid: np.ndarray, hours: pd.DatetimeIndex, device: str):
        self.hours, self.device = hours, device
        self.grid = torch.as_tensor(grid, device=device)
        # windows[z, s] = grid[z, s:s+168]。時刻tにはs = t - 168を使い、t - 1時間までを含みtを含まない
        self.windows = self.grid.unfold(1, HISTORY, 1)
        self.hour = torch.as_tensor(hours.hour.to_numpy(), device=device)
        self.dow = torch.as_tensor(hours.dayofweek.to_numpy(), device=device)  # 月曜日が0

    def pairs(self, period: str) -> tuple[torch.Tensor, torch.Tensor]:
        """期間のすべてのゾーンと時刻の組(グリッドの行番号, 時刻の添字)。"""
        z = torch.arange(self.grid.shape[0], device=self.device)
        t = torch.as_tensor(period_hours(self.hours, period), device=self.device)
        zz, tt = torch.meshgrid(z, t, indexing="ij")
        return zz.reshape(-1), tt.reshape(-1)

    def batch(self, z: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """入力xの列は、0=zone_id、1=時、2=曜日、3〜170=過去168時間の乗車数(古い順)。"""
        x = torch.cat([
            (z + ZONE_MIN).float().unsqueeze(1),
            self.hour[t].float().unsqueeze(1),
            self.dow[t].float().unsqueeze(1),
            self.windows[z, t - HISTORY],
        ], dim=1)
        return x, self.grid[z, t]


class DemandNet(nn.Module):
    """入力はWindowData.batchの並びの1つのfloatのテンソル。出力は乗車数。"""

    def __init__(self, zone_dim: int = 16, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.zone_emb = nn.Embedding(ZONE_MAX + 1, zone_dim)  # 添字の0は使わない
        self.hour_emb = nn.Embedding(24, 4)
        self.dow_emb = nn.Embedding(7, 3)
        self.mlp = nn.Sequential(
            nn.Linear(zone_dim + 4 + 3 + HISTORY, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def log_rate(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([
            self.zone_emb(x[:, 0].long()),
            self.hour_emb(x[:, 1].long()),
            self.dow_emb(x[:, 2].long()),
            torch.log1p(x[:, 3:]),
        ], dim=1)
        return self.mlp(h).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_rate(x))




@dataclass
class TrainConfig:
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 20
    max_train_seconds: float = 900.0  # 超えたらそのエポックの終わりで止める
    patience: int = 3
    seed: int = 42


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def predict(model: DemandNet, data: WindowData, z: torch.Tensor, t: torch.Tensor, batch_size: int = 65536) -> torch.Tensor:
    model.eval()
    return torch.cat([model(data.batch(z[i:i + batch_size], t[i:i + batch_size])[0]) for i in range(0, len(z), batch_size)])


def train(model: DemandNet, data: WindowData, cfg: TrainConfig, checkpoint_path: str) -> dict:
    """エポックごとの指標を実行中のMLflowのrunに記録し、最良のエポックの重みに戻して返す。"""
    torch.manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.PoissonNLLLoss(log_input=True)
    z_tr, t_tr = data.pairs("train")
    z_va, t_va = data.pairs("valid")
    y_va = data.grid[z_va, t_va]
    best_mae, best_epoch, epoch_seconds, stopped_by = float("inf"), -1, [], "max_epochs"
    started = time.perf_counter()
    for epoch in range(cfg.max_epochs):
        _sync()
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(z_tr), device=z_tr.device)
        loss_sum = torch.zeros((), device=z_tr.device)
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            x, y = data.batch(z_tr[b], t_tr[b])
            loss = loss_fn(model.log_rate(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(b)
        val_mae = (predict(model, data, z_va, t_va) - y_va).abs().mean().item()
        _sync()
        epoch_seconds.append(time.perf_counter() - t0)
        mlflow.log_metrics(
            {"train_loss": loss_sum.item() / len(perm), "val_mae": val_mae, "epoch_seconds": epoch_seconds[-1]},
            step=epoch,
        )
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch}, checkpoint_path)
        elif epoch - best_epoch >= cfg.patience:
            stopped_by = "patience"
            break
        if time.perf_counter() - started > cfg.max_train_seconds:
            stopped_by = "max_train_seconds"
            break
    train_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True)["model"])
    return {
        "epochs": len(epoch_seconds), "best_epoch": best_epoch, "best_val_mae": best_mae, "stopped_by": stopped_by,
        "train_seconds": train_seconds, "epoch_seconds_median": float(np.median(epoch_seconds)),
    }


SYSTEM_METRICS = ("system/cpu_utilization_percentage", "system/system_memory_usage_megabytes")


def system_metrics_summary(client, run_id: str, start_ms: int, end_ms: int) -> dict:
    """学習ループのあいだにMLflowが記録したCPUの使用率とメモリの使用量の平均と最大。"""
    out = {}
    for key in SYSTEM_METRICS:
        values = [m.value for m in client.get_metric_history(run_id, key) if start_ms <= m.timestamp <= end_ms]
        if values:
            out[key] = {"n": len(values), "mean": round(float(np.mean(values)), 1), "max": round(float(np.max(values)), 1)}
    return out
