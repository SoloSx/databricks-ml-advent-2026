"""需要予測のAPI(Model Serving)を呼び、推論ごとのリクエストと結果をLakebaseに保存する"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from databricks.sdk import WorkspaceClient
from psycopg_pool import ConnectionPool

SERVING_ENDPOINT = "advent2026-demand"

INSERT_SQL = """
INSERT INTO public.prediction_requests
    (request_id, requested_at, zone_id, pickup_hour, prediction, model_version, latency_ms)
VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


@dataclass
class PredictionRequest:
    request_id: uuid.UUID
    requested_at: datetime
    zone_id: int
    pickup_hour: datetime  # 予測する1時間の開始時刻(ニューヨークの現地時刻、タイムゾーンなし)
    prediction: float
    model_version: int | None
    latency_ms: float


class DemandClient:
    def __init__(
        self,
        w: WorkspaceClient,
        pool: ConnectionPool,
        endpoint: str = SERVING_ENDPOINT,
        time_cols: tuple[str, ...] = ("target_hour",),
    ):
        self.w = w
        self.pool = pool
        self.endpoint = endpoint
        self.time_cols = time_cols  # 予測する時刻を入れる入力の列(12日目のシグネチャに合わせる)
        config = w.serving_endpoints.get(endpoint).config
        self.versions = {e.name: int(e.entity_version) for e in config.served_entities if e.entity_version}

    def predict(self, zone_id: int, pickup_hour: datetime) -> PredictionRequest:
        request_id = uuid.uuid4()
        requested_at = datetime.now(timezone.utc)
        hour_str = pickup_hour.strftime("%Y-%m-%dT%H:%M:%S")
        started = time.perf_counter()
        response = self.w.serving_endpoints.query(
            name=self.endpoint,
            client_request_id=str(request_id),
            dataframe_records=[{"zone_id": zone_id, **{c: hour_str for c in self.time_cols}}],
        )
        latency_ms = (time.perf_counter() - started) * 1000
        value = response.predictions[0]
        if isinstance(value, dict):  # モデルがDataFrameを返す場合は、列名つきの辞書になる
            value = next(iter(value.values()))
        version = self.versions.get(response.served_model_name)
        if version is None and len(self.versions) == 1:
            version = next(iter(self.versions.values()))
        return PredictionRequest(request_id, requested_at, zone_id, pickup_hour, float(value), version, latency_ms)

    def save(self, rec: PredictionRequest) -> float:
        """1件をINSERTしてコミットし、かかった時間(ミリ秒)を返す"""
        with self.pool.connection() as conn:
            started = time.perf_counter()
            conn.execute(
                INSERT_SQL,
                (rec.request_id, rec.requested_at, rec.zone_id, rec.pickup_hour,
                 rec.prediction, rec.model_version, rec.latency_ms),
            )
            conn.commit()
            return (time.perf_counter() - started) * 1000

    def predict_and_save(self, zone_id: int, pickup_hour: datetime) -> tuple[PredictionRequest, float]:
        rec = self.predict(zone_id, pickup_hour)
        return rec, self.save(rec)
