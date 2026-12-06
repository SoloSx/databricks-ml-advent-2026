"""推論ログadvent2026.ml.inference_logと、Data Profilingのベースラインの組み立て。"""
import os

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import Feature
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from taxi_demand.data import TRIPS_TABLE, ZONE_MAX, ZONE_MIN
from taxi_demand.features import FEATURE_NAMES, get_registered_features

MODEL_NAME = "advent2026.ml.demand_xgb"
ENDPOINT_NAME = "advent2026-demand"
PAYLOAD_TABLE = "advent2026.ml.demand_endpoint_payload"
PREDICTIONS_TABLE = "advent2026.ml.predictions_batch"
INFERENCE_LOG = "advent2026.ml.inference_log"
BASELINE_TABLE = "advent2026.ml.inference_log_baseline"
# 実績を数えられる範囲。raw.yellow_tripsは2025-01〜2025-06
LABEL_START, LABEL_END = "2025-01-01 00:00:00", "2025-07-01 00:00:00"
# 同じ予測を2回追記しないためのキー
KEY_COLS = ["source", "request_time", "zone_id", "pickup_hour"]
# 12日目のRequestSourceの特徴量の列名。12日目がzone_idとpickup_hourの入力に戻した場合も、余分な列として無視される
TARGET_HOUR_COL = "target_hour"

LOG_SCHEMA = [
    ("request_time", "TIMESTAMP", "推論を実行した時刻。プロファイルの時刻の列"),
    ("zone_id", "INT", "乗車ゾーン"),
    ("pickup_hour", "TIMESTAMP", "予測した1時間の開始時刻(ニューヨークの現地時刻)"),
    ("prediction", "DOUBLE", "予測した乗車数"),
    ("label", "DOUBLE", "実績の乗車数"),
    ("model_version", "STRING", "予測に使ったdemand_xgbのバージョン"),
    ("source", "STRING", "batchかonline"),
] + [(name, "DOUBLE", "推論の時点の特徴量をFeature Viewsで計算し直した値") for name in FEATURE_NAMES]

REQUEST_SCHEMA = """struct<
  dataframe_split: struct<columns: array<string>, data: array<array<string>>>,
  dataframe_records: array<struct<zone_id: string, target_hour: string, pickup_hour: string>>
>"""
RESPONSE_SCHEMA = "struct<predictions: array<double>>"


def create_log_table(spark: SparkSession, table: str) -> None:
    """推論ログと同じ列のテーブルを、Change Data Feedを有効にして作る。"""
    columns = ",\n  ".join(f"{name} {dtype} COMMENT '{comment}'" for name, dtype, comment in LOG_SCHEMA)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {table} (
          {columns}
        )
        TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """)


def batch_predictions(spark: SparkSession) -> DataFrame:
    """14日目のバッチ推論の結果。scored_atを推論の時刻にする。"""
    return spark.table(PREDICTIONS_TABLE).select(
        F.col("scored_at").alias("request_time"),
        F.col("zone_id").cast("int").alias("zone_id"),
        F.col("pickup_hour").cast("timestamp").alias("pickup_hour"),
        F.col("prediction").cast("double").alias("prediction"),
        F.col("model_version").cast("string").alias("model_version"),
        F.lit("batch").alias("source"),
    )


def served_model_version(w: WorkspaceClient) -> str:
    """エンドポイントが提供しているdemand_xgbのバージョン。"""
    entities = w.serving_endpoints.get(name=ENDPOINT_NAME).config.served_entities
    versions = {e.entity_version for e in entities if e.entity_name == MODEL_NAME}
    if len(versions) != 1:
        raise ValueError(f"提供しているバージョンが1つに決まらない: {versions}")
    return versions.pop()


def _split_value(row, name: str):
    """dataframe_splitの1行から、列名nameの値を取り出す。列がなければNULL。"""
    pos = F.array_position(F.col("req.dataframe_split.columns"), name).cast("int")
    return F.when(pos > 0, F.element_at(row, pos))


def online_predictions(spark: SparkSession, model_version: str) -> DataFrame:
    """推論テーブルのリクエストとレスポンスを、入力の1行ごとに展開する。"""
    payload = (
        spark.table(PAYLOAD_TABLE)
        # カスタムモデルでは4xxと5xxは記録されないことがあるので、成功した推論だけを使う
        .where("status_code = 200 AND request IS NOT NULL AND response IS NOT NULL")
        .select(
            "request_time",
            F.from_json("request", REQUEST_SCHEMA).alias("req"),
            F.from_json("response", RESPONSE_SCHEMA).alias("resp"),
        )
    )
    from_split = F.transform(
        F.col("req.dataframe_split.data"),
        lambda row: F.struct(
            _split_value(row, "zone_id").alias("zone_id"),
            _split_value(row, "target_hour").alias("target_hour"),
            _split_value(row, "pickup_hour").alias("pickup_hour"),
        ),
    )
    inputs = F.coalesce(F.col("req.dataframe_records"), from_split)
    return (
        payload.select(
            "request_time",
            F.col("resp.predictions").alias("predictions"),
            F.posexplode(inputs).alias("pos", "input"),
        )
        .select(
            "request_time",
            F.col("input.zone_id").cast("int").alias("zone_id"),
            # 12日目と13日目はtarget_hourで時刻を送っている。target_hourがない行はpickup_hourを使う。どちらも文字列
            F.to_timestamp(F.coalesce("input.target_hour", "input.pickup_hour")).alias("pickup_hour"),
            F.expr("element_at(predictions, pos + 1)").cast("double").alias("prediction"),
            F.lit(model_version).alias("model_version"),
            F.lit("online").alias("source"),
        )
    )


def actual_counts(spark: SparkSession, start: str, end: str) -> DataFrame:
    """[start, end)の各ゾーン、各1時間の実績の乗車数。1日目のzone_hourly_demandと同じ条件で数え、乗車がない時間は0にする。"""
    return spark.sql(f"""
        WITH zones AS (
          SELECT explode(sequence({ZONE_MIN}, {ZONE_MAX})) AS zone_id
        ),
        hours AS (
          SELECT explode(sequence(
            TIMESTAMP '{start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR
          )) AS pickup_hour
        ),
        trips AS (
          SELECT
            PULocationID AS zone_id,
            date_trunc('HOUR', tpep_pickup_datetime) AS pickup_hour,
            COUNT(*) AS n
          FROM {TRIPS_TABLE}
          WHERE date_format(tpep_pickup_datetime, 'yyyy-MM') = source_month
            AND trip_distance >= 0
            AND tpep_pickup_datetime <= tpep_dropoff_datetime
            AND PULocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}
            AND tpep_pickup_datetime >= TIMESTAMP '{start}'
            AND tpep_pickup_datetime < TIMESTAMP '{end}'
          GROUP BY ALL
        )
        SELECT z.zone_id, h.pickup_hour, CAST(coalesce(t.n, 0) AS DOUBLE) AS label
        FROM zones AS z
        CROSS JOIN hours AS h
        LEFT JOIN trips AS t
          ON t.zone_id = z.zone_id AND t.pickup_hour = h.pickup_hour
    """)


def add_labels_and_features(
    fe: FeatureEngineeringClient, spark: SparkSession, features: list[Feature], preds: DataFrame
) -> DataFrame:
    """予測に実績と特徴量を足し、推論ログの列にそろえる。実績が分からない予測は落とす。"""
    labeled = preds.join(actual_counts(spark, LABEL_START, LABEL_END), ["zone_id", "pickup_hour"], "inner")
    training_set = fe.create_training_set(df=labeled, features=features, label=None)
    # load_df()の特徴量の列名は、FEATURE_NAMES(pickups_1hなど)と同じ
    return training_set.load_df().select(*[F.col(c).cast(t).alias(c) for c, t, _ in LOG_SCHEMA])


def append_new_rows(
    fe: FeatureEngineeringClient, spark: SparkSession, features: list[Feature], w: WorkspaceClient
) -> int:
    """推論ログにまだない予測だけに実績と特徴量を足して追記し、追記した行数を返す。"""
    preds = batch_predictions(spark).unionByName(online_predictions(spark, served_model_version(w)))
    known = spark.table(INFERENCE_LOG).select(*KEY_COLS)
    new_preds = preds.join(known, KEY_COLS, "left_anti")
    if new_preds.isEmpty():  # 追記する予測がないと、create_training_setが空のDataFrameで失敗する
        return 0
    before = spark.table(INFERENCE_LOG).count()
    add_labels_and_features(fe, spark, features, new_preds).write.mode("append").saveAsTable(INFERENCE_LOG)
    return spark.table(INFERENCE_LOG).count() - before


_raw_models: dict = {}


def raw_model(version: int):
    """登録したバージョンの中の内側のモデル(fe.log_modelがdata/feature_store/raw_modelに保存したもの)を読む。"""
    if version not in _raw_models:
        local_dir = mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{version}")
        _raw_models[version] = mlflow.pyfunc.load_model(os.path.join(local_dir, "data", "feature_store", "raw_model"))
    return _raw_models[version]


def score_keys(fe: FeatureEngineeringClient, client: MlflowClient, keys: DataFrame, alias: str = "champion") -> DataFrame:
    """エイリアスが指すバージョンで、zone_idとpickup_hourだけのDataFrameを予測する。列はpredictions_batchにそろえる。
    fe.score_batchは対話のサーバーレスのノートブックでSparkのセッションを止めたので(つまずき)、13日目と同じく、
    create_training_setで各行の時刻の特徴量を結合し、内側のモデルで予測する。"""
    mv = client.get_model_version_by_alias(MODEL_NAME, alias)
    # 12日目のバージョンは予測する時刻をRequestSourceのtarget_hourで受け取るので、pickup_hourと同じ値を足す
    keys = keys.withColumn(TARGET_HOUR_COL, F.col("pickup_hour"))
    pdf = fe.create_training_set(df=keys, features=get_registered_features(fe), label=None).load_df().toPandas()
    model = raw_model(int(mv.version))
    schema = model.metadata.get_input_schema()  # 内側のモデルの入力の列(なければ全部の列を渡す)
    pdf["prediction"] = model.predict(pdf[schema.input_names()] if schema else pdf)
    return keys.sparkSession.createDataFrame(pdf[["zone_id", "pickup_hour", "prediction"]]).select(
        F.col("zone_id").cast("int").alias("zone_id"),
        F.col("pickup_hour").cast("timestamp").alias("pickup_hour"),
        F.col("prediction").cast("double").alias("prediction"),
        F.lit(int(mv.version)).alias("model_version"),
        F.current_timestamp().alias("scored_at"),
    )


def append_to_predictions_batch(spark: SparkSession, scored: DataFrame) -> None:
    """predictions_batchの列と型にそろえて追記する。"""
    target = spark.table(PREDICTIONS_TABLE).schema
    scored.select(*[
        (F.col(f.name) if f.name in scored.columns else F.lit(None)).cast(f.dataType).alias(f.name)
        for f in target
    ]).write.mode("append").saveAsTable(PREDICTIONS_TABLE)


def build_baseline(
    fe: FeatureEngineeringClient, client: MlflowClient, spark: SparkSession, features: list[Feature], start: str, end: str
) -> None:
    """[start, end)のchampionの予測と実績を、推論ログと同じ列でベースラインのテーブルに書く。"""
    keys = actual_counts(spark, start, end).select("zone_id", "pickup_hour")
    preds = score_keys(fe, client, keys).select(
        F.col("scored_at").alias("request_time"),
        "zone_id",
        "pickup_hour",
        "prediction",
        F.col("model_version").cast("string").alias("model_version"),
        F.lit("batch").alias("source"),
    )
    create_log_table(spark, BASELINE_TABLE)
    add_labels_and_features(fe, spark, features, preds).write.mode("overwrite").saveAsTable(BASELINE_TABLE)
