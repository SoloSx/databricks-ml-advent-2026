# Databricks notebook source
# MAGIC %pip install "mlflow>=3.0" "databricks-feature-engineering>=0.18.0" xgboost

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.marketplace import AssetType

w = WorkspaceClient()

print("DATABRICKS_RUNTIME_VERSION", os.environ.get("DATABRICKS_RUNTIME_VERSION"))
for pkg in ["databricks-sdk", "databricks-feature-engineering", "mlflow", "xgboost"]:
    print(pkg, pkg_version(pkg))

# COMMAND ----------

# Step.1: 無料の気象データのリスティングを探す


def fmt_refresh(info):
    """{"interval": 1, "unit": "HOURLY"}を「1 HOURLY」の形の文字列にする"""
    if not info or not info.get("unit"):
        return None
    return f"{info.get('interval')} {info['unit']}"


def fmt_date(value):
    # collection_date_start、collection_date_endはエポックミリ秒とみなす
    if value is None:
        return None
    return datetime.fromtimestamp(int(value) / 1000, tz=timezone.utc).date().isoformat()


def search_listings(query: str) -> list[str]:
    """無料の表形式データのリスティングを検索し、IDを返す"""
    try:
        found = w.consumer_listings.search(query=query, is_free=True, assets=[AssetType.ASSET_TYPE_DATA_TABLE])
        return [f.id for f in found]
    except RecursionError as e:  # SDKのsearchが失敗したときはREST APIを直接呼ぶ
        print("consumer_listings.search:", type(e).__name__)
        ids, token = [], None
        while True:
            params = {"query": query, "is_free": "true", "assets": "ASSET_TYPE_DATA_TABLE", "page_size": 50}
            if token:
                params["page_token"] = token
            res = w.api_client.do("GET", "/api/2.1/marketplace-consumer/search-listings", query=params)
            ids += [item["id"] for item in res.get("listings", [])]
            token = res.get("next_page_token")
            if not token:
                return ids


rows = []
for query in ["weather", "hourly weather", "NOAA"]:
    for listing_id in search_listings(query):
        listing = w.api_client.do("GET", f"/api/2.1/marketplace-consumer/listings/{listing_id}")["listing"]
        summary, detail = listing.get("summary", {}), listing.get("detail", {})
        region = summary.get("provider_region")
        rows.append(
            {
                "query": query,
                "listing_id": listing_id,
                "name": summary.get("name"),
                # STANDARDは即時に取得でき、PERSONALIZEDはプロバイダーの承認が必要
                "listing_type": summary.get("listingType"),
                "categories": ",".join(summary.get("categories", [])),
                "provider_region": f"{region.get('cloud')}/{region.get('region')}" if region else None,
                "cost": detail.get("cost"),
                "update_frequency": fmt_refresh(detail.get("update_frequency")),
                "collection_granularity": fmt_refresh(detail.get("collection_granularity")),
                "geographical_coverage": detail.get("geographical_coverage"),
                "collection_date_start": fmt_date(detail.get("collection_date_start")),
                "collection_date_end": fmt_date(detail.get("collection_date_end")),
            }
        )

listings_pdf = pd.DataFrame(rows).drop_duplicates(subset="listing_id")
print(len(listings_pdf))
display(listings_pdf)

# COMMAND ----------

# Step.2: 取得できたことを確かめる
SHARED_CATALOG = "advent2026_weather_share"

for inst in w.consumer_installations.list():
    if inst.catalog_name == SHARED_CATALOG:
        print(inst.listing_name, inst.listing_id, inst.id, inst.status, inst.recipient_type, inst.installed_on)

# COMMAND ----------

# Step.3: ニューヨークの収録範囲を数える
MP_TABLE = f"{SHARED_CATALOG}.data.weather_1hr_history"
# セントラルパーク(北緯40.78度、西経73.97度)に最も近い格子点(北緯40.80度、西経73.95度)
MP_FILTER = "lat BETWEEN 40.79 AND 40.81 AND lng BETWEEN -73.96 AND -73.94"

coverage = spark.sql(f"""
SELECT
  year, month,
  count(*) AS row_count,
  count(DISTINCT day, hour) AS hours,
  count(DISTINCT lat, lng) AS points
FROM {MP_TABLE}
WHERE {MP_FILTER}
GROUP BY year, month
ORDER BY year, month
""")
display(coverage)

# COMMAND ----------

# Step.1: advent2026.raw.weather_hourlyに整形する
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

WEATHER_TABLE = "advent2026.raw.weather_hourly"
LOCAL_TZ = "America/New_York"
# 1時間前と3時間前の気象を使うので、学習期間の前日から再生期間の終わりまでを残す
LOCAL_START = "2024-12-31 00:00:00"
LOCAL_END = "2025-07-01 00:00:00"

# pickup_hourと同じ表し方にするため、セッションのタイムゾーンをUTCにする(1日目と同じ)
spark.conf.set("spark.sql.session.timeZone", "UTC")
print(spark.conf.get("spark.sql.session.timeZone"))


def to_hourly(obs: DataFrame, source_name: str) -> DataFrame:
    """UTCの観測時刻(observed_at_utc)を持つ観測値を、ニューヨークの現地時刻の1時間単位にまとめる"""
    return (
        obs.withColumn(
            "pickup_hour",
            F.date_trunc("HOUR", F.from_utc_timestamp("observed_at_utc", LOCAL_TZ)),
        )
        .where(
            (F.col("pickup_hour") >= F.lit(LOCAL_START).cast("timestamp"))
            & (F.col("pickup_hour") < F.lit(LOCAL_END).cast("timestamp"))
        )
        .groupBy("pickup_hour")
        .agg(
            F.avg("temperature_c").alias("temperature_c"),
            F.sum("precipitation_mm").alias("precipitation_mm"),
            F.count(F.lit(1)).cast("int").alias("record_count"),
        )
        .withColumn("source_name", F.lit(source_name))
    )


# COMMAND ----------

# NY CITY CENTRAL PARK(USAF 725053、WBAN 94728)。観測時刻はUTC。2024-12-31のために2024年分も読む
NOAA_URLS = [
    "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/72505394728.csv",
    "https://noaa-global-hourly-pds.s3.amazonaws.com/2025/72505394728.csv",
]
BAD_QUALITY = {"2", "3", "6", "7"}  # 疑わしい値と誤りの値


def load_noaa_isd(urls: list[str]) -> DataFrame:
    raw = pd.concat(
        [pd.read_csv(url, usecols=["DATE", "REPORT_TYPE", "TMP", "AA1"], dtype=str, keep_default_na=False) for url in urls],
        ignore_index=True,
    )
    # 定時の観測(FM-15、METAR)だけを使う
    raw = raw[raw["REPORT_TYPE"].str.strip() == "FM-15"].copy()
    raw["observed_at_utc"] = pd.to_datetime(raw["DATE"], utc=True)

    # TMP: "+0089,5" = 気温(℃の10倍)、品質コード。+9999は欠損
    tmp = raw["TMP"].str.split(",", n=1, expand=True).reindex(columns=range(2))
    tmp_value = pd.to_numeric(tmp[0], errors="coerce")
    raw["temperature_c"] = (tmp_value / 10).where((tmp_value != 9999) & ~tmp[1].isin(BAD_QUALITY))

    # AA1: "01,0013,9,5" = 期間(時間)、降水量(mmの10倍)、状態コード、品質コード。9999は欠損
    aa1 = raw["AA1"].str.split(",", expand=True).reindex(columns=range(4))
    period = pd.to_numeric(aa1[0], errors="coerce")
    depth = pd.to_numeric(aa1[1], errors="coerce")
    valid = (period == 1) & (depth != 9999) & ~aa1[3].isin(BAD_QUALITY)
    raw["precipitation_mm"] = (depth / 10).where(valid)

    # 同じ1時間に定時の観測が2件以上あれば、遅い方を残す
    raw["utc_hour"] = raw["observed_at_utc"].dt.floor("h")
    raw = raw.sort_values("observed_at_utc").drop_duplicates(subset="utc_hour", keep="last")
    print("FM-15の行数:", len(raw))

    obs = spark.createDataFrame(raw[["observed_at_utc", "temperature_c", "precipitation_mm"]])
    return to_hourly(obs, source_name="noaa_isd_72505394728")


# COMMAND ----------

WEATHER_SOURCE = "noaa_isd"
weather_hourly = load_noaa_isd(NOAA_URLS)

(
    weather_hourly.select("pickup_hour", "temperature_c", "precipitation_mm", "record_count", "source_name")
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(WEATHER_TABLE)
)
spark.sql(
    f"COMMENT ON TABLE {WEATHER_TABLE} IS "
    "'ニューヨークの1時間ごとの気温(℃)と降水量(mm)。pickup_hourはニューヨークの現地時刻'"
)
spark.sql(f"ALTER TABLE {WEATHER_TABLE} SET TAGS ('project' = 'advent2026', 'day' = '06')")

# COMMAND ----------

check = spark.sql(f"""
WITH expected AS (
  SELECT explode(sequence(
    TIMESTAMP '2025-01-01 00:00:00', TIMESTAMP '2025-06-30 23:00:00', INTERVAL 1 HOUR
  )) AS pickup_hour
)
SELECT
  count(*) AS expected_hours,
  count(w.pickup_hour) AS present_hours,
  max(w.record_count) AS max_records_per_hour,
  count_if(w.temperature_c IS NULL) AS missing_temperature_hours,
  count_if(w.precipitation_mm IS NULL) AS missing_precipitation_hours,
  count_if(w.precipitation_mm > 0) AS rainy_hours,
  min(w.temperature_c) AS min_temperature_c,
  max(w.temperature_c) AS max_temperature_c,
  max(w.precipitation_mm) AS max_precipitation_mm
FROM expected e
LEFT JOIN {WEATHER_TABLE} w ON e.pickup_hour = w.pickup_hour
""")
display(check)

missing = spark.sql(f"""
SELECT e.pickup_hour
FROM (SELECT explode(sequence(TIMESTAMP '2025-01-01 00:00:00', TIMESTAMP '2025-06-30 23:00:00', INTERVAL 1 HOUR)) AS pickup_hour) e
LEFT ANTI JOIN {WEATHER_TABLE} w ON e.pickup_hour = w.pickup_hour
ORDER BY e.pickup_hour
""")
print("気象の行がない時間:", [str(r[0]) for r in missing.collect()])

# COMMAND ----------

# Step.5: 共有カタログの権限と見え方を確かめる
from databricks.sdk.service import jobs
from databricks.sdk.service.workspace import WorkspaceObjectAccessControlRequest, WorkspaceObjectPermissionLevel

# 権限の確認に使うサービスプリンシパルのアプリケーションID(3日目と同じ)
READER_SP = "<application-id>"
READER = f"`{READER_SP}`"
REPO_ROOT = "/Workspace/Users/<user-name>/databricks-ml-advent-2026"
CHECK_NOTEBOOK = f"{REPO_ROOT}/notebooks/06_reader_check"


def try_sql(statement: str) -> None:
    try:
        spark.sql(statement)
        print("OK:", statement)
    except Exception as e:  # 失敗したときはエラーの種類と冒頭を残す
        print("ERROR:", statement)
        print("  ", type(e).__name__, str(e)[:400])


# 共有カタログにテーブルを作ろうとする
try_sql(f"CREATE TABLE {SHARED_CATALOG}.data.write_test (x INT)")

# サービスプリンシパルが確認用のノートブックを実行できるようにし、その権限で動かすジョブを作る
notebook_id = w.workspace.get_status(CHECK_NOTEBOOK).object_id
w.workspace.update_permissions(
    workspace_object_type="notebooks",
    workspace_object_id=str(notebook_id),
    access_control_list=[
        WorkspaceObjectAccessControlRequest(
            service_principal_name=READER_SP, permission_level=WorkspaceObjectPermissionLevel.CAN_RUN
        )
    ],
)
check_job = w.jobs.create(
    name="advent2026-day06-reader-check",
    run_as=jobs.JobRunAs(service_principal_name=READER_SP),
    tasks=[
        jobs.Task(
            task_key="check",
            notebook_task=jobs.NotebookTask(notebook_path=CHECK_NOTEBOOK, base_parameters={"table": MP_TABLE}),
        )
    ],
    tags={"project": "advent2026", "day": "06"},
)


def run_reader_check() -> dict:
    run = w.jobs.run_now(job_id=check_job.job_id).result()
    return json.loads(w.jobs.get_run_output(run.tasks[0].run_id).notebook_output.result)


print("権限を付ける前:", run_reader_check())

# 読み取りの権限を付ける
try_sql(f"GRANT USE CATALOG, USE SCHEMA, SELECT ON CATALOG {SHARED_CATALOG} TO {READER}")
# 書き込みの権限を付けようとする
try_sql(f"GRANT MODIFY ON CATALOG {SHARED_CATALOG} TO {READER}")
display(spark.sql(f"SHOW GRANTS ON CATALOG {SHARED_CATALOG}"))

print("権限を付けた後:", run_reader_check())

# 確かめ終わったら権限を外し、ジョブを消す。付与が通ったMODIFYも外す
try_sql(f"REVOKE USE CATALOG, USE SCHEMA, SELECT ON CATALOG {SHARED_CATALOG} FROM {READER}")
try_sql(f"REVOKE MODIFY ON CATALOG {SHARED_CATALOG} FROM {READER}")
w.jobs.delete(job_id=check_job.job_id)
display(spark.sql(f"SHOW GRANTS ON CATALOG {SHARED_CATALOG}"))

# COMMAND ----------

# Step.4: 気象の特徴量を加えて学習し、実験に記録する
import mlflow
import numpy as np
import xgboost as xgb
from databricks.feature_engineering import FeatureEngineeringClient
from pyspark.sql import Window

fe = FeatureEngineeringClient()
mlflow.set_experiment("/Shared/advent2026/demand-forecast")

FEATURE_NAMES = [
    "advent2026.features.pickups_1h",
    "advent2026.features.pickups_avg_24h",
    "advent2026.features.pickups_avg_168h",
    "advent2026.features.pickups_same_hour_1w",
]
DEMAND_COLS = [name.split(".")[-1] for name in FEATURE_NAMES]
# 1日目のDemandModelと同じ時刻の特徴量
TIME_COLS = ["hour_of_day", "day_of_week", "is_weekend"]
WEATHER_COLS = ["temp_c_prev_1h", "precip_mm_prev_1h", "precip_mm_prev_3h"]

# 2日目と同じ期間。学習(2025-01-08〜03)、検証(2025-04)、テスト(2025-05)
labels = (
    spark.table("advent2026.features.zone_hourly_demand")
    .where("pickup_hour >= '2025-01-08' AND pickup_hour < '2025-06-01'")
    # ラベルの列は、特徴量のソースのテーブルにない名前にする(1日目と同じ。元はpickup_count)
    .select("zone_id", "pickup_hour", F.col("pickup_count").alias("label"))
)
training_set = fe.create_training_set(
    df=labels,
    features=[fe.get_feature(full_name=name) for name in FEATURE_NAMES],
    label="label",
)
demand_df = training_set.load_df()
print(demand_df.columns)

# pickup_hour = tの行には、t-1時台までの観測だけが入るように1時間ずらす
weather = spark.table(WEATHER_TABLE)
last_3h = Window.orderBy(F.col("pickup_hour").cast("long")).rangeBetween(-2 * 3600, 0)
weather_features = weather.select(
    (F.col("pickup_hour") + F.expr("INTERVAL 1 HOUR")).alias("pickup_hour"),
    F.col("temperature_c").alias("temp_c_prev_1h"),
    F.col("precipitation_mm").alias("precip_mm_prev_1h"),
    F.sum("precipitation_mm").over(last_3h).alias("precip_mm_prev_3h"),
)
# 評価で雨の降った時間を分けるための、その時間の降水量。特徴量には使わない
weather_eval = weather.select("pickup_hour", F.col("precipitation_mm").alias("eval_precip_mm"))

pdf = (
    demand_df.join(weather_features, on="pickup_hour", how="left")
    .join(weather_eval, on="pickup_hour", how="left")
    .toPandas()
)
pdf["pickup_hour"] = pd.to_datetime(pdf["pickup_hour"])
pdf["hour_of_day"] = pdf["pickup_hour"].dt.hour
pdf["day_of_week"] = pdf["pickup_hour"].dt.dayofweek
pdf["is_weekend"] = (pdf["day_of_week"] >= 5).astype(int)

train = pdf[pdf["pickup_hour"] < "2025-04-01"]
val = pdf[(pdf["pickup_hour"] >= "2025-04-01") & (pdf["pickup_hour"] < "2025-05-01")]
test = pdf[pdf["pickup_hour"] >= "2025-05-01"]
print(len(train), len(val), len(test))
print(pdf[WEATHER_COLS].isna().mean())

# COMMAND ----------

PARAMS = {
    # 2日目で検証期間のMAEが最も小さかった目的関数
    "objective": "count:poisson",
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "early_stopping_rounds": 50,
    "eval_metric": "mae",
    "random_state": 42,
}
BASE_COLS = TIME_COLS + DEMAND_COLS
weather_version = spark.sql(f"DESCRIBE HISTORY {WEATHER_TABLE} LIMIT 1").first()["version"]


def log_metrics(prefix: str, df: pd.DataFrame, pred: np.ndarray) -> dict:
    # 2日目のrunと同じ評価指標名(val_mae、test_maeなど)にそろえる
    y = df["label"].to_numpy(dtype=float)
    err = np.abs(y - pred)
    rainy = (df["eval_precip_mm"] > 0).to_numpy()
    result = {
        f"{prefix}_mae": float(err.mean()),
        f"{prefix}_rmse": float(np.sqrt(((y - pred) ** 2).mean())),
        f"{prefix}_wape": float(err.sum() / y.sum()),
        f"{prefix}_rainy_mae": float(err[rainy].mean()) if rainy.any() else float("nan"),
        f"{prefix}_rainy_rows": int(rainy.sum()),
    }
    mlflow.log_metrics(result)
    return result


def tags(weather: bool, model: str) -> dict:
    return {
        "project": "advent2026",
        "day": "06",
        "weather": "on" if weather else "off",
        "weather_source": WEATHER_SOURCE,
        "model": model,
    }


with mlflow.start_run(run_name="baseline_same_hour_1w_day06"):
    mlflow.set_tags(tags(weather=False, model="baseline"))
    for prefix, df in [("val", val), ("test", test)]:
        print("baseline_same_hour_1w_day06", log_metrics(prefix, df, df["pickups_same_hour_1w"].to_numpy(dtype=float)))


def train_and_log(run_name: str, feature_cols: list, weather: bool) -> xgb.XGBRegressor:
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(tags(weather=weather, model="xgboost"))
        if weather:
            mlflow.log_input(
                mlflow.data.from_spark(
                    spark.table(WEATHER_TABLE), table_name=WEATHER_TABLE, version=str(weather_version)
                ),
                context="weather",
            )
        model = xgb.XGBRegressor(**PARAMS)
        model.fit(
            train[feature_cols],
            train["label"],
            eval_set=[(val[feature_cols], val["label"])],
            verbose=False,
        )
        mlflow.log_params({**PARAMS, "feature_cols": ",".join(feature_cols), "best_iteration": model.best_iteration})
        print(run_name, "best_iteration", model.best_iteration)
        for prefix, df in [("val", val), ("test", test)]:
            print(run_name, log_metrics(prefix, df, model.predict(df[feature_cols])))
        gain = model.get_booster().get_score(importance_type="gain")
        mlflow.log_dict(gain, "feature_importance_gain.json")
        print(run_name, "gain", json.dumps(dict(sorted(gain.items(), key=lambda kv: -kv[1])), ensure_ascii=False))
        mlflow.xgboost.log_model(model, name="model", input_example=train[feature_cols].head(5))
        return model


model_off = train_and_log("xgb_demand_only_day06", BASE_COLS, weather=False)
model_on = train_and_log("xgb_demand_weather_day06", BASE_COLS + WEATHER_COLS, weather=True)

# COMMAND ----------

runs = mlflow.search_runs(
    experiment_names=["/Shared/advent2026/demand-forecast"],
    filter_string="tags.day = '06'",
)
display(
    runs[
        [
            "tags.mlflow.runName", "tags.weather",
            "metrics.val_mae", "metrics.val_rmse", "metrics.val_wape", "metrics.val_rainy_mae",
            "metrics.test_mae", "metrics.test_rmse", "metrics.test_wape", "metrics.test_rainy_mae",
        ]
    ]
)
print(runs[["tags.mlflow.runName", "metrics.val_rainy_rows", "metrics.test_rainy_rows"]].to_string())

# COMMAND ----------

# 記録された気象のデータセット
on_run = runs[runs["tags.mlflow.runName"] == "xgb_demand_weather_day06"].iloc[0]
for dataset_input in mlflow.get_run(on_run["run_id"]).inputs.dataset_inputs:
    d = dataset_input.dataset
    print(d.name, d.source_type, d.source, d.profile, [t.value for t in dataset_input.tags])
