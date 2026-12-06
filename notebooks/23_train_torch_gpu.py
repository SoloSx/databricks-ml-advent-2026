# Databricks notebook source
# MAGIC %run ./_bootstrap

# COMMAND ----------

# AI Runtime(Serverless GPU、AI v6)で動かす
import json
import os
import sys
import time
from dataclasses import asdict

import mlflow
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.models import infer_signature

from taxi_demand.evaluate import evaluate
from taxi_demand.grid import DEMAND_TABLE, HISTORY, ZONE_MIN, load_grid
from taxi_demand.torch_demand import DemandNet, TrainConfig, WindowData, gpu_utilization, predict, train

dbutils.widgets.text("accelerator", "1xA10")  # runのタグに残すラベル。1xH100で流すときは書き換える。GPUの名前は別に記録する
dbutils.widgets.text("max_epochs", "20")
dbutils.widgets.text("max_train_seconds", "900")
dbutils.widgets.text("register", "true")  # 動作確認のrunはfalseにして登録しない。本番の前にtrueに戻す
arg = dbutils.widgets.get
cfg = TrainConfig(max_epochs=int(arg("max_epochs")), max_train_seconds=float(arg("max_train_seconds")))
REGISTER = arg("register") == "true"

assert torch.cuda.is_available(), "GPUにつながっていない"
MODEL_NAME = "advent2026.ml.demand_torch"
ARTIFACTS = "/Volumes/advent2026/ml/artifacts/demand_torch"
spark.conf.set("spark.sql.session.timeZone", "UTC")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/advent2026/demand-forecast")
client = MlflowClient()
env_info = {
    "torch": torch.__version__, "cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(0),
    "python": sys.version.split()[0], "mlflow": mlflow.__version__,
}

version = int(spark.sql(f"DESCRIBE HISTORY {DEMAND_TABLE} LIMIT 1").collect()[0]["version"])
t0 = time.perf_counter()
grid, hours = load_grid(spark, version)
data = WindowData(grid, hours, "cuda")
load_seconds = time.perf_counter() - t0
print(env_info, grid.shape, f"version={version}", f"load={load_seconds:.1f}s")

# COMMAND ----------

tags = {"project": "advent2026", "day": "23", "model_type": "pytorch", "accelerator": arg("accelerator")}
mlflow.set_system_metrics_sampling_interval(1)  # 既定の10秒では学習ループが短いと点が残らないため
with mlflow.start_run(run_name=f"torch-demandnet-{arg('accelerator')}", tags=tags, log_system_metrics=True) as run:
    run_dir = f"{ARTIFACTS}/{run.info.run_id}"
    os.makedirs(run_dir, exist_ok=True)
    mlflow.log_params({**asdict(cfg), **env_info, "source_table": DEMAND_TABLE,
                       "source_table_version": version, "history_hours": HISTORY})

    torch.manual_seed(cfg.seed)  # 1xA10と1xH100で重みの初期値をそろえる
    model = DemandNet().to("cuda")
    train_start_ms = int(time.time() * 1000)
    result = train(model, data, cfg, f"{run_dir}/best.pt")
    train_end_ms = int(time.time() * 1000)

    z_te, t_te = data.pairs("test")
    y_te = data.grid[z_te, t_te].cpu().numpy()
    pred_te = predict(model, data, z_te, t_te).cpu().numpy()
    test_metrics = evaluate(y_te, pred_te)
    mlflow.log_metrics({**{f"test_{k}": v for k, v in test_metrics.items()},
                        "train_seconds": result["train_seconds"], "load_seconds": load_seconds})
    mlflow.set_tag("stopped_by", result["stopped_by"])
    pd.DataFrame({
        "zone_id": z_te.cpu().numpy() + ZONE_MIN,
        "pickup_hour": hours[t_te.cpu().numpy()],
        "label": y_te,
        "prediction": pred_te,
    }).to_parquet(f"{run_dir}/test_predictions.parquet", index=False)

    x_example = data.batch(z_te[:5], t_te[:5])[0].cpu().numpy()
    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        signature = infer_signature(x_example, model_cpu(torch.as_tensor(x_example)).numpy())
    mlflow.pytorch.log_model(
        model_cpu,
        name="demand_torch",
        signature=signature,
        input_example=x_example,
        code_paths=[f"{SRC_DIR}/taxi_demand"],
        registered_model_name=MODEL_NAME if REGISTER else None,  # TODO(確認): mlflow-skinnyのままで記録と登録ができるか。依存関係にtorch==2.11.0+cu130が入るか
    )

model_version = None
if REGISTER:
    model_version = next(mv.version for mv in client.search_model_versions(f"name='{MODEL_NAME}'")
                         if mv.run_id == run.info.run_id)
    client.set_model_version_tag(MODEL_NAME, model_version, "accelerator", arg("accelerator"))
    for key, value in {"project": "advent2026", "day": "23"}.items():
        client.set_registered_model_tag(MODEL_NAME, key, value)

summary = {**result, **{f"test_{k}": round(v, 4) for k, v in test_metrics.items()},
           "mlflow_run_id": run.info.run_id, "model_version": model_version,
           "gpu": gpu_utilization(client, run.info.run_id, train_start_ms, train_end_ms)}
print(json.dumps(summary, ensure_ascii=False, indent=2))
