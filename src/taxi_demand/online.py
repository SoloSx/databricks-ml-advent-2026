"""オンラインストアの作成、Feature Viewsのマテリアライズ、オンラインの値の確認。"""
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    Feature,
    OfflineStoreConfig,
    OnlineStoreConfig,
    TableTrigger,
)
from databricks.sdk import WorkspaceClient
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

CATALOG = "advent2026"
SCHEMA = "features"
ONLINE_STORE_NAME = "advent2026-online"
ONLINE_STORE_CAPACITY = "CU_1"
OFFLINE_PREFIX = "zone_demand_offline"
ONLINE_PREFIX = "zone_demand_online"
ENTITY_COL = "zone_id"
# オフラインのテーブルの時系列の列。オンラインのテーブルにはこの列がない
TIMESERIES_COL = "pickup_hour"
N_ZONES = 263


def wait_until(predicate: Callable[[], bool], timeout_s: int, interval_s: int = 15) -> float:
    """predicateが真を返すまで呼び続け、待った秒数を返す。"""
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > timeout_s:
            raise TimeoutError(f"{timeout_s}秒以内に条件を満たしませんでした")
        time.sleep(interval_s)
    return time.monotonic() - start


def ensure_online_store(fe: FeatureEngineeringClient, timeout_s: int = 3600):
    """オンラインストアがなければ作り、AVAILABLEになるまで待つ。(ストア, 作成からの秒数)を返す。既存のストアなら秒数はNone。"""
    created = fe.get_online_store(name=ONLINE_STORE_NAME) is None
    start = time.monotonic()
    if created:
        fe.create_online_store(name=ONLINE_STORE_NAME, capacity=ONLINE_STORE_CAPACITY)

    def is_available() -> bool:
        store = fe.get_online_store(name=ONLINE_STORE_NAME)
        state = store.state if store is not None else None
        print(datetime.now(timezone.utc).isoformat(timespec="seconds"), state)
        return "AVAILABLE" in str(state)

    wait_until(is_available, timeout_s)
    elapsed = time.monotonic() - start if created else None
    return fe.get_online_store(name=ONLINE_STORE_NAME), elapsed


def materialize_demand_features(
    fe: FeatureEngineeringClient, features: list[Feature], cost_kwargs: Optional[dict] = None
) -> list:
    """4つの特徴量を1回の呼び出しでオフラインとオンラインにマテリアライズする。マテリアライズ済みなら何もしない。"""
    existing = [mf for f in features for mf in fe.list_materialized_features(feature_name=f.full_name)]
    if existing:
        print(f"マテリアライズ済みの{len(existing)}件があるため、新しく作りません")
        return existing
    return fe.materialize_features(
        features=features,
        offline_config=OfflineStoreConfig(
            catalog_name=CATALOG,
            schema_name=SCHEMA,
            table_name_prefix=OFFLINE_PREFIX,
        ),
        online_config=OnlineStoreConfig(
            catalog_name=CATALOG,
            schema_name=SCHEMA,
            table_name_prefix=ONLINE_PREFIX,
            online_store_name=ONLINE_STORE_NAME,
        ),
        # 既定では1時間のウィンドウで最短30分おきになる。反映の時間を測るため最小の5分にする
        trigger=TableTrigger(min_time_between_triggers=timedelta(minutes=5)),
        **(cost_kwargs or {}),
    )


def find_tables(spark: SparkSession, prefix: str) -> list[str]:
    """advent2026.featuresの中で、接頭辞で始まるテーブルの完全な名前を返す。"""
    rows = spark.sql(f"SHOW TABLES IN {CATALOG}.{SCHEMA} LIKE '{prefix}*'").collect()
    # マテリアライズが作る途中の集計のテーブルと最新行のビューも同じ接頭辞で始まるので除く
    return sorted(
        f"{CATALOG}.{SCHEMA}.{row.tableName}"
        for row in rows
        if not row.tableName.endswith(("_partial_aggregates", "_latest_view"))
    )


def zone_count(spark: SparkSession, table: str) -> Optional[int]:
    """テーブルのゾーン数。読めなければNoneを返す。"""
    try:
        return spark.table(table).select(ENTITY_COL).distinct().count()
    except Exception as e:  # noqa: BLE001
        # オンラインのテーブルは、Unity Catalogに現れてからLakebaseにテーブルができるまで読めない
        print(f"{table}: {type(e).__name__}")
        return None


def tables_have_all_zones(spark: SparkSession, prefix: str) -> bool:
    """接頭辞で始まるテーブルがあり、どれにも全ゾーンの行があるか。"""
    tables = find_tables(spark, prefix)
    counts = [zone_count(spark, t) for t in tables]
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), dict(zip(tables, counts)))
    return bool(tables) and all(c == N_ZONES for c in counts)


def feature_columns(df: DataFrame, feature_names: list[str]) -> list[str]:
    """テーブルの列のうち、特徴量の名前と同じ列を返す。"""
    return [name for name in feature_names if name in df.columns]


def _utc(t) -> Optional[datetime]:
    """同期の時刻(protobufのTimestamp)を、UTCのdatetimeにそろえる。"""
    return t.ToDatetime(tzinfo=timezone.utc) if hasattr(t, "ToDatetime") else t


def synced_last_sync_time(w: WorkspaceClient, table: str):
    """オンラインのテーブルの最後の同期が終わった時刻。取得できなければNoneを返す。"""
    try:
        return _utc(w.postgres.get_synced_table(f"synced_tables/{table}").status.last_sync.sync_end_time)
    except Exception as e:  # noqa: BLE001
        print(f"{table}: {type(e).__name__}")
        return None


def source_offline_table(w: WorkspaceClient, online_table: str) -> str:
    """オンラインのテーブルの同期元(オフラインのテーブルの最新行のビュー)から、オフラインのテーブルの名前を返す。"""
    view = w.tables.get(online_table).properties["source_table"]
    return view.removesuffix("_latest_view")


def as_of(spark: SparkSession, offline_table: str) -> datetime:
    """オフラインのテーブルの時系列の列の最大値。オンラインの値は、この時刻の行の値になる。"""
    return spark.table(offline_table).agg(F.max(TIMESERIES_COL)).first()[0]


def materialization_timeline(w: WorkspaceClient, fe: FeatureEngineeringClient, features: list[Feature]) -> list[dict]:
    """マテリアライズのテーブルごとに、最初のジョブの実行の開始からの秒数を返す。"""
    tables = {}
    for f in features:
        for mf in fe.list_materialized_features(feature_name=f.full_name):
            tables.setdefault(mf.table_name, (mf.job_id, mf.is_online))
    rows = []
    for table, (job_id, is_online) in sorted(tables.items()):
        first = min(w.jobs.list_runs(job_id=job_id), key=lambda r: r.start_time)
        start = datetime.fromtimestamp(first.start_time / 1000, timezone.utc)
        sec = lambda t: round((t - start).total_seconds(), 1) if t else None  # noqa: E731
        created = datetime.fromtimestamp(w.tables.get(table).created_at / 1000, timezone.utc)
        row = {"table": table, "job_id": job_id, "run_start": start,
               "run_end_s": sec(datetime.fromtimestamp(first.end_time / 1000, timezone.utc) if first.end_time else None),
               "table_created_s": sec(created)}
        if is_online:
            sync = w.postgres.get_synced_table(f"synced_tables/{table}").status
            row["sync_start_s"] = sec(_utc(sync.last_sync.sync_start_time))
            row["sync_end_s"] = sec(_utc(sync.last_sync.sync_end_time))
            row["sync_state"] = str(sync.detailed_state)
        rows.append(row)
    return rows


def compare_values(left: DataFrame, right: DataFrame, columns: list[str], tol: float = 1e-9) -> dict:
    """ゾーンで結合し、特徴量の列ごとに、値が一致しない行数を数える。片方にしかないゾーンも不一致に数える。"""
    joined = left.alias("l").join(right.alias("r"), on=ENTITY_COL, how="full_outer")
    exprs = [F.count("*").alias("n_rows")]
    for c in columns:
        lv, rv = F.col(f"l.{c}"), F.col(f"r.{c}")
        same = (lv.isNull() & rv.isNull()) | (F.abs(lv - rv) <= tol)
        exprs.append(F.sum(F.when(same, 0).otherwise(1)).alias(f"mismatch_{c}"))
    return joined.agg(*exprs).first().asDict()


def training_values_at(
    fe: FeatureEngineeringClient, features: list[Feature], keys: DataFrame, label_col: str, at: datetime,
) -> DataFrame:
    """keysの各ゾーンについて、時刻atの特徴量をcreate_training_setで計算する。"""
    labeled = keys.select(
        F.col(ENTITY_COL).cast("int").alias(ENTITY_COL),
        F.lit(at).cast("timestamp").alias(TIMESERIES_COL),
        F.lit(0).alias(label_col),
    )
    return fe.create_training_set(df=labeled, features=features, label=label_col).load_df()


def table_fingerprint(spark: SparkSession, table: str, feature_names: list[str]) -> tuple:
    """行数と、特徴量ごとのNULLでない行数と合計の組を返す。どれかが変われば値が書き換わったとみなす。"""
    df = spark.table(table)
    cols = feature_columns(df, feature_names)
    return tuple(df.agg(F.count("*"), *[F.count(c) for c in cols], *[F.sum(c) for c in cols]).first())


def latest_version(spark: SparkSession, table: str) -> int:
    """Deltaテーブルの最新のバージョン。"""
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]


def snapshot(probes: dict[str, Callable[[], object]]) -> dict:
    return {name: probe() for name, probe in probes.items()}


def watch_changes(
    probes: dict[str, Callable[[], object]], before: dict, timeout_s: int = 1800, interval_s: int = 15
) -> dict:
    """各probeの値がbeforeから変わった時刻(UTC)と、変わる前と後の値を記録する。timeout_sまでに変わらなければ含めない。"""
    # 追加の前に値が取れなかったprobe(同期の最終時刻が取れない場合など)は待たない
    targets = {name: probe for name, probe in probes.items() if before[name] is not None}
    changed = {}
    start = time.monotonic()
    while len(changed) < len(targets) and time.monotonic() - start < timeout_s:
        time.sleep(interval_s)
        for name, probe in targets.items():
            if name in changed:
                continue
            value = probe()
            # 同期の実行中は最後の同期の時刻が取れずNoneになるので、変化とみなさない
            if value is not None and value != before[name]:
                changed[name] = (datetime.now(timezone.utc), before[name], value)
    return changed


def watch_timeline(probes: dict[str, Callable[[], object]], duration_s: int, interval_s: int = 15) -> list[dict]:
    """duration_sのあいだ、probeの値が変わるたびに、検知した時刻(UTC)と変わる前と後の値を記録する。"""
    last = snapshot(probes)
    rows = []
    start = time.monotonic()
    while time.monotonic() - start < duration_s:
        time.sleep(interval_s)
        now = datetime.now(timezone.utc)
        for name, value in snapshot(probes).items():
            if value is not None and value != last[name]:
                rows.append({"probe": name, "at": now, "before": str(last[name]), "after": str(value)})
                last[name] = value
    return rows


def run_history(w: WorkspaceClient, fe: FeatureEngineeringClient, features: list[Feature]) -> list[dict]:
    """マテリアライズのジョブの実行と、オンラインのテーブルの同期のパイプラインの更新を、開始の時刻の順に返す。"""
    utc = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc) if ms else None  # noqa: E731
    jobs, online = {}, set()
    for f in features:
        for mf in fe.list_materialized_features(feature_name=f.full_name):
            jobs.setdefault(mf.job_id, mf.table_name.removeprefix(f"{CATALOG}.{SCHEMA}.").replace("online", "offline"))
            if mf.is_online:
                online.add(mf.table_name)
    rows = []
    for job_id, name in jobs.items():
        for r in w.jobs.list_runs(job_id=job_id):
            rows.append({"kind": "materialize", "name": name, "trigger": str(r.trigger), "start": utc(r.start_time),
                         "end": utc(r.end_time), "result": str(r.status.termination_details.code) if r.status and r.status.termination_details else None})
    for table in sorted(online):
        pipeline_id = w.postgres.get_synced_table(f"synced_tables/{table}").status.pipeline_id
        # 更新の終わりの時刻は、イベントログの「Update ... is COMPLETED.」の時刻から取る
        ended = {
            e.origin.update_id: datetime.fromisoformat(e.timestamp.replace("Z", "+00:00"))
            for e in w.pipelines.list_pipeline_events(pipeline_id=pipeline_id, max_results=250)
            if e.event_type == "update_progress" and (e.message or "").endswith(("COMPLETED.", "FAILED.", "CANCELED."))
        }
        for u in w.pipelines.list_updates(pipeline_id=pipeline_id).updates or []:
            rows.append({"kind": "sync", "name": table.removeprefix(f"{CATALOG}.{SCHEMA}."), "trigger": str(u.cause),
                         "start": utc(u.creation_time), "end": ended.get(u.update_id), "result": str(u.state)})
    return sorted(rows, key=lambda r: r["start"])
