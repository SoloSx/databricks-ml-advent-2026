"""Feature Viewsの定義と、照合用の参照値の計算。"""
from datetime import timedelta

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    AggregationFunction,
    Avg,
    DeltaTableSource,
    Feature,
    SlidingWindow,
    Sum,
    TumblingWindow,
)

CATALOG = "advent2026"
SCHEMA = "features"
ENTITY = ["zone_id"]
TIMESERIES_COLUMN = "pickup_hour"
FEATURE_NAMES = ["pickups_1h", "pickups_avg_24h", "pickups_avg_168h", "pickups_same_hour_1w"]
HOUR = timedelta(hours=1)


def build_features() -> list[Feature]:
    """4つの特徴量を、Unity Catalogに登録する前のFeatureとして組み立てる。"""
    source = DeltaTableSource(catalog_name=CATALOG, schema_name=SCHEMA, table_name="zone_hourly_demand")

    def feature(name, operator, window, description) -> Feature:
        return Feature(
            source=source,
            entity=ENTITY,
            timeseries_column=TIMESERIES_COLUMN,
            function=AggregationFunction(operator, window),
            name=name,
            description=description,
        )

    return [
        feature("pickups_1h", Sum(input="pickup_count"),
                TumblingWindow(window_duration=HOUR),
                "直前1時間の乗車数"),
        feature("pickups_avg_24h", Avg(input="pickup_count"),
                SlidingWindow(window_duration=24 * HOUR, slide_duration=HOUR),
                "直前24時間の1時間あたり平均乗車数"),
        feature("pickups_avg_168h", Avg(input="pickup_count"),
                SlidingWindow(window_duration=168 * HOUR, slide_duration=HOUR),
                "直前7日間の1時間あたり平均乗車数"),
        feature("pickups_same_hour_1w", Sum(input="pickup_count"),
                TumblingWindow(window_duration=HOUR, delay=167 * HOUR),
                "1週間前の同じ時刻の乗車数"),
    ]


def register_features(fe: FeatureEngineeringClient, features: list[Feature]) -> list[Feature]:
    """Unity Catalogに登録する。登録済みの名前は登録済みのものを返す。定義を変えたときはdelete_featureで消してから登録し直す。"""
    registered = []
    for feature in features:
        full_name = f"{CATALOG}.{SCHEMA}.{feature.name}"
        try:
            registered.append(fe.get_feature(full_name=full_name))
        except Exception:  # TODO(確認): 未登録の名前を指定したときにget_featureが送出する例外の型
            registered.append(fe.register_feature(feature=feature, catalog_name=CATALOG, schema_name=SCHEMA))
    return registered


def get_registered_features(fe: FeatureEngineeringClient) -> list[Feature]:
    """2日目以降のノートブックから、登録済みの4つの特徴量を読み込む。"""
    return [fe.get_feature(full_name=f"{CATALOG}.{SCHEMA}.{name}") for name in FEATURE_NAMES]

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from taxi_demand.data import DEMAND_TABLE


def build_reference_features(spark: SparkSession) -> DataFrame:
    """抜けのないグリッドの行の位置から、4つの特徴量の参照値を計算する(照合用)。"""
    w = Window.partitionBy("zone_id").orderBy("pickup_hour")
    return (
        spark.table(DEMAND_TABLE)
        .withColumn("ref_pickups_1h", F.lag("pickup_count", 1).over(w))
        .withColumn("ref_pickups_avg_24h", F.avg("pickup_count").over(w.rowsBetween(-24, -1)))
        .withColumn("ref_pickups_avg_168h", F.avg("pickup_count").over(w.rowsBetween(-168, -1)))
        .withColumn("ref_pickups_same_hour_1w", F.lag("pickup_count", 168).over(w))
        .drop("pickup_count")
    )


# ---- 9日目: SdpSourceの上の特徴量 ----
SDP_OUTPUT_TABLE = "advent2026.sdp.zone_hourly_demand"
SDP_INPUT_TABLES = [
    "advent2026.raw.yellow_trips",
    "advent2026.raw.trips_live",
    "advent2026.raw.taxi_zones",
]


def build_sdp_source(pipeline_id: str):
    """パイプラインadvent2026-demand-sdpの出力zone_hourly_demandを読むソース。"""
    # SdpSourceは0.18.3以上にしかないので、ほかの日のノートブックがこのモジュールを読み込めるよう、関数の中で読み込む
    from databricks.feature_engineering.entities import SdpSource

    return SdpSource(pipeline_id=pipeline_id, output_table=SDP_OUTPUT_TABLE, input_tables=SDP_INPUT_TABLES)


def build_features_on(source) -> list[Feature]:
    """build_featuresと同じ4つの特徴量を、指定したソースの上に組み立てる。Unity Catalogには登録しない。"""

    def feature(name, operator, window, description) -> Feature:
        return Feature(
            source=source,
            entity=ENTITY,
            timeseries_column=TIMESERIES_COLUMN,
            function=AggregationFunction(operator, window),
            name=name,
            description=description,
        )

    return [
        feature("pickups_1h", Sum(input="pickup_count"),
                TumblingWindow(window_duration=HOUR),
                "直前1時間の乗車数"),
        feature("pickups_avg_24h", Avg(input="pickup_count"),
                SlidingWindow(window_duration=24 * HOUR, slide_duration=HOUR),
                "直前24時間の1時間あたり平均乗車数"),
        feature("pickups_avg_168h", Avg(input="pickup_count"),
                SlidingWindow(window_duration=168 * HOUR, slide_duration=HOUR),
                "直前7日間の1時間あたり平均乗車数"),
        feature("pickups_same_hour_1w", Sum(input="pickup_count"),
                TumblingWindow(window_duration=HOUR, delay=167 * HOUR),
                "1週間前の同じ時刻の乗車数"),
    ]


# ---- 12日目: 予測する時刻をRequestSourceの特徴量として登録する ----
from databricks.feature_engineering.entities import (  # noqa: E402
    ColumnSelection,
    FieldDefinition,
    RequestSource,
    ScalarDataType,
)
from databricks.sdk.errors import NotFound  # noqa: E402

TARGET_HOUR_COL = "target_hour"


def build_target_hour_feature() -> Feature:
    """推論のリクエストで受け取る、予測する1時間の開始時刻。時系列の列pickup_hourとは別の名前にする。"""
    source = RequestSource(
        schema=[FieldDefinition(name=TARGET_HOUR_COL, data_type=ScalarDataType.TIMESTAMP)]
    )
    return Feature(
        source=source,
        function=ColumnSelection(TARGET_HOUR_COL),
        name=TARGET_HOUR_COL,
        description="予測する1時間の開始時刻。推論のリクエストで受け取る",
    )


def get_or_register_target_hour(fe: FeatureEngineeringClient) -> Feature:
    full_name = f"{CATALOG}.{SCHEMA}.{TARGET_HOUR_COL}"
    try:
        return fe.get_feature(full_name=full_name)
    except NotFound:  # 未登録の名前では、databricks.sdk.errors.NotFoundが送出される
        return fe.register_feature(
            feature=build_target_hour_feature(), catalog_name=CATALOG, schema_name=SCHEMA
        )


def reference_features(demand: DataFrame) -> DataFrame:
    """build_reference_featuresと同じ計算を、渡したゾーン×1時間のDataFrameに対して行う(22日目)。

    ゾーンごとに1時間の抜けがないことを前提に、行の位置でウィンドウを表す。
    ウィンドウの長さに満たない先頭の行は、ある行だけで平均する(Feature Viewsの扱いとは確かめていない)。
    """
    w = Window.partitionBy("zone_id").orderBy("pickup_hour")
    return (
        demand.withColumn("pickups_1h", F.lag("pickup_count", 1).over(w))
        .withColumn("pickups_avg_24h", F.avg("pickup_count").over(w.rowsBetween(-24, -1)))
        .withColumn("pickups_avg_168h", F.avg("pickup_count").over(w.rowsBetween(-168, -1)))
        .withColumn("pickups_same_hour_1w", F.lag("pickup_count", 168).over(w))
    )
