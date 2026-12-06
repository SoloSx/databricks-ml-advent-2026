# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import base64
import hashlib
import os
import socket
import time
from datetime import datetime, timedelta, timezone

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, EndpointTag, ServedEntityInput

SCOPE = "advent2026"
PROBE_KEY = "serving-probe-token"
CONNECTION = "advent2026_ops_pg"
PG_HOST = "<rds-endpoint>"
PROBE_MODEL = "advent2026.ml.secret_probe"
PROBE_ENDPOINT = "advent2026-secret-probe"
w = WorkspaceClient()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")

# COMMAND ----------

def point_connection_to_secret() -> None:
    """接続のパスワードを、secret関数でスコープのops-db-reader-passwordから渡す。"""
    # OPTIONSは丸ごと置き換わる。7日目の接続はhost、port、user、passwordだけで作った(証明書のオプションは付けていない)
    spark.sql(f"""
    ALTER CONNECTION {CONNECTION} OPTIONS (
      host '{PG_HOST}',
      port '5432',
      user 'databricks_reader',
      password secret('{SCOPE}', 'ops-db-reader-password')
    )
    """)


point_connection_to_secret()
display(spark.sql(f"DESCRIBE CONNECTION {CONNECTION}"))

# COMMAND ----------

def probe_connection(label: str) -> None:
    """外部カタログ経由で運用DBに問い合わせ、成功か失敗かだけを記録する。"""
    started = time.time()
    try:
        n = spark.sql("SELECT count(*) AS n FROM advent2026_ops.public.zone_events").first()["n"]
        status = f"OK rows={n}"
    except Exception as e:
        status = f"NG {type(e).__name__}: {str(e).splitlines()[0][:200]}"
    print(f"{stamp()} {label}: {status} ({time.time() - started:.1f}s)")


probe_connection("C0 secret()で接続を変更した直後")

# COMMAND ----------


# COMMAND ----------

class SecretProbe(mlflow.pyfunc.PythonModel):
    """環境変数PROBE_TOKENの値は返さず、指紋と、どのコンテナで動いたかを返す。"""

    def __init__(self):
        self.loaded_at = ""

    def load_context(self, context):
        self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def predict(self, context, model_input, params=None):
        token = os.environ.get("PROBE_TOKEN")
        row = {
            "token_fingerprint": hashlib.sha256(token.encode()).hexdigest()[:12] if token else "unset",
            "config_rev": os.environ.get("PROBE_CONFIG_REV", ""),
            "loaded_at": self.loaded_at,
            "hostname": socket.gethostname(),
        }
        return pd.DataFrame([row] * len(model_input))


mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/advent2026/demand-forecast")
example = pd.DataFrame({"probe": ["ping"]})
with mlflow.start_run(run_name="day20-secret-probe"):
    info = mlflow.pyfunc.log_model(
        name="secret_probe",
        python_model=SecretProbe(),
        input_example=example,
        signature=mlflow.models.infer_signature(example, SecretProbe().predict(None, example)),
        registered_model_name=PROBE_MODEL,
        pip_requirements=[f"mlflow=={mlflow.__version__}", f"pandas=={pd.__version__}"],
    )
probe_version = info.registered_model_version
print("probe version", probe_version)

# COMMAND ----------


# COMMAND ----------

def probe_entity(config_rev: str) -> ServedEntityInput:
    return ServedEntityInput(
        name="secret-probe",
        entity_name=PROBE_MODEL,
        entity_version=str(probe_version),
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars={
            "PROBE_TOKEN": "{{secrets/advent2026/serving-probe-token}}",
            "PROBE_CONFIG_REV": config_rev,  # 設定の更新を区別するための普通の環境変数
        },
    )


started = time.time()
ep = w.serving_endpoints.create_and_wait(
    name=PROBE_ENDPOINT,
    config=EndpointCoreConfigInput(name=PROBE_ENDPOINT, served_entities=[probe_entity("1")]),
    tags=[EndpointTag(key="project", value="advent2026"), EndpointTag(key="day", value="20")],
    timeout=timedelta(minutes=60),
)
print("create", round(time.time() - started, 1), "s", ep.state)
# 設定として返る環境変数が、参照の文字列か値か
print(ep.config.served_entities[0].environment_vars)

# COMMAND ----------

probe_log = []


def ask(label: str) -> None:
    started = time.time()
    # スケールトゥゼロからの初回は応答まで約40秒かかったが、SDKのqueryはタイムアウトしなかった
    resp = w.serving_endpoints.query(name=PROBE_ENDPOINT, dataframe_records=[{"probe": label}])
    row = {"label": label, "asked_at": stamp(), "latency_s": round(time.time() - started, 1), **resp.predictions[0]}
    probe_log.append(row)
    print(row)


ask("E0 作成直後")

# COMMAND ----------


# COMMAND ----------

token = dbutils.secrets.get(scope=SCOPE, key=PROBE_KEY)
token  # セルの最後の式

# COMMAND ----------

cases = {
    "print": token,
    "f-string": f"token={token}",
    "1文字ずつ空白": " ".join(token),
    "base64": base64.b64encode(token.encode()).decode(),
    "getBytes": dbutils.secrets.getBytes(scope=SCOPE, key=PROBE_KEY),
}
for label, value in cases.items():
    print(label, value)

# COMMAND ----------

display(spark.createDataFrame([(token,)], "v string"))

# COMMAND ----------

# このセルは例外で止まるので、ここから下のセルは1つずつ実行する
raise RuntimeError(f"接続に失敗しました token={token}")  # 例外のメッセージ

# COMMAND ----------


# COMMAND ----------

display(spark.sql(f"""
SELECT secret('{SCOPE}', '{PROBE_KEY}') AS raw_value,
       upper(secret('{SCOPE}', '{PROBE_KEY}')) AS upper_value,
       sha2(secret('{SCOPE}', '{PROBE_KEY}'), 256) AS sha256_value
"""))

# COMMAND ----------

DML_TABLE = "advent2026.ops.day20_secret_dml_check"
spark.sql(f"CREATE OR REPLACE TABLE {DML_TABLE} (label STRING, v STRING)")
for label, expr in {
    "そのまま": f"secret('{SCOPE}', '{PROBE_KEY}')",
    "sha2": f"sha2(secret('{SCOPE}', '{PROBE_KEY}'), 256)",
}.items():
    try:
        spark.sql(f"INSERT INTO {DML_TABLE} SELECT '{label}', {expr}")
        print(label, "OK")
    except Exception as e:
        print(label, "NG", type(e).__name__, str(e).splitlines()[0][:200])
print(spark.table(DML_TABLE).select("label").collect())
spark.sql(f"DROP TABLE IF EXISTS {DML_TABLE}")

# COMMAND ----------


# COMMAND ----------

probe_connection("C1 スコープだけ新しい値")

# COMMAND ----------


# COMMAND ----------

probe_connection("C2 運用DBも新しい値")

# COMMAND ----------

point_connection_to_secret()
probe_connection("C3 ALTER CONNECTIONをやり直した後")

# COMMAND ----------


# COMMAND ----------

ask("E1 値を変えた直後")

# COMMAND ----------

time.sleep(600)
ask("E2 10分後")

# COMMAND ----------

# 35分以上リクエストを送らずに待ってから実行する
ask("E3 スケールトゥゼロからの初回")

# COMMAND ----------

started = time.time()
ep = w.serving_endpoints.update_config_and_wait(
    name=PROBE_ENDPOINT, served_entities=[probe_entity("2")], timeout=timedelta(minutes=60),
)
print("update_config", round(time.time() - started, 1), "s", ep.state)
ask("E4 設定を更新した後")
display(pd.DataFrame(probe_log))

# COMMAND ----------


# COMMAND ----------

w.serving_endpoints.delete(PROBE_ENDPOINT)
# 登録モデルは、バージョンが残っていると削除できなかった(つまずき2)。先にバージョンを消す
for mv in w.model_versions.list(full_name=PROBE_MODEL):
    w.model_versions.delete(full_name=PROBE_MODEL, version=mv.version)
w.registered_models.delete(full_name=PROBE_MODEL)
spark.sql("DROP TABLE IF EXISTS advent2026.ops.day20_secret_dml_check")
