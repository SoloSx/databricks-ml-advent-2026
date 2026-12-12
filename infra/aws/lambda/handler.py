"""HTTP APIのPOST /predictを受け、入力を検査してModel Servingのエンドポイントへ中継する。"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import boto3

logger = logging.getLogger()  # 形式とレベルは関数のログ設定(JSON、INFO)に任せる

DATABRICKS_HOST = os.environ["DATABRICKS_HOST"].rstrip("/")  # https://<workspace-url>
SERVING_ENDPOINT = os.environ["SERVING_ENDPOINT"]
SECRET_ID = os.environ["SECRET_ID"]
UPSTREAM_TIMEOUT_S = float(os.environ.get("UPSTREAM_TIMEOUT_SECONDS", "25"))
# エンドポイントへ時刻を渡す列。12日目のシグネチャしだいで"target_hour,pickup_hour"にする
TIME_COLUMNS = [c.strip() for c in os.environ.get("TIME_COLUMNS", "target_hour").split(",") if c.strip()]
OAUTH_SCOPE = os.environ.get("OAUTH_SCOPE", "all-apis")
MAX_RECORDS = 263
ZONE_MIN, ZONE_MAX = 1, 263
ALLOWED_FIELDS = {"zone_id", "pickup_hour"}
HOUR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:00:00$")
SECRET_TTL_S = 300  # シークレットを読み直す間隔
TOKEN_REFRESH_MARGIN_S = 300  # 有効期限の5分前にトークンを取り直す
DEADLINE_MARGIN_S = 1.5  # 関数のタイムアウトより前に自分で応答を返すための余裕

_secrets = boto3.client("secretsmanager")
_cache = {"secret": None, "secret_at": 0.0, "token": None, "token_expires_at": 0.0}
_cold = True


class ApiError(Exception):
    """クライアントに返すエラー。statusはHTTPステータス、codeは本文のerror.code。"""

    def __init__(self, status: int, code: str, message: str, *, upstream_status: int | None = None,
                 details: list | None = None, upstream_body: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.upstream_status = upstream_status
        self.details = details
        self.upstream_body = upstream_body


def _respond(status: int, body: dict, api_request_id: str) -> dict:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json", "x-request-id": api_request_id},
        "body": json.dumps({"request_id": api_request_id, **body}, ensure_ascii=False),
    }


def _validate(event: dict) -> list[dict]:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8", errors="replace")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        raise ApiError(400, "INVALID_JSON", "request body must be JSON") from None
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise ApiError(400, "INVALID_REQUEST", f"'records' must be an array of 1 to {MAX_RECORDS} items")
    details = []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            details.append({"index": i, "field": None, "reason": "must be an object"})
            continue
        # 特徴量の列を送るとオンラインの値を上書きできるので、知らない項目は受け付けない
        for field in sorted(set(rec) - ALLOWED_FIELDS):
            details.append({"index": i, "field": field, "reason": "unknown field"})
        zone = rec.get("zone_id")
        if zone is None:
            details.append({"index": i, "field": "zone_id", "reason": "required"})
        elif isinstance(zone, bool) or not isinstance(zone, int) or not ZONE_MIN <= zone <= ZONE_MAX:
            details.append({"index": i, "field": "zone_id", "reason": f"must be an integer from {ZONE_MIN} to {ZONE_MAX}"})
        hour = rec.get("pickup_hour")
        if hour is None:
            details.append({"index": i, "field": "pickup_hour", "reason": "required"})
        elif not isinstance(hour, str) or not HOUR_RE.match(hour):
            details.append({"index": i, "field": "pickup_hour",
                            "reason": "must be 'YYYY-MM-DDTHH:00:00' without time zone"})
        else:
            try:
                datetime.fromisoformat(hour)
            except ValueError:
                details.append({"index": i, "field": "pickup_hour", "reason": "not a valid date and time"})
    if details:
        raise ApiError(400, "INVALID_REQUEST", "invalid records", details=details[:20])
    return records


def _send(req: urllib.request.Request, timeout: float):
    """ステータス、本文、ヘッダーを返す。接続できない場合とタイムアウトはApiErrorにする。"""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), resp.headers
    except urllib.error.HTTPError as e:  # URLErrorのサブクラスなので先に捕まえる
        return e.code, e.read(), e.headers
    except TimeoutError:
        raise ApiError(504, "UPSTREAM_TIMEOUT", f"Databricks did not respond within {timeout:.2f}s") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise ApiError(504, "UPSTREAM_TIMEOUT", f"Databricks did not respond within {timeout:.2f}s") from None
        raise ApiError(502, "UPSTREAM_UNREACHABLE", "could not connect to Databricks",
                       upstream_body=str(e.reason)) from None


def _secret() -> dict:
    now = time.monotonic()
    if _cache["secret"] is None or now - _cache["secret_at"] > SECRET_TTL_S:
        value = _secrets.get_secret_value(SecretId=SECRET_ID)["SecretString"]
        _cache["secret"], _cache["secret_at"] = json.loads(value), now
    return _cache["secret"]


def _token(timing: dict, remaining_s: float, force: bool = False) -> str:
    now = time.time()
    if not force and _cache["token"] and now < _cache["token_expires_at"] - TOKEN_REFRESH_MARGIN_S:
        return _cache["token"]
    t0 = time.perf_counter()
    sec = _secret()
    timing["secret_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    basic = base64.b64encode(f"{sec['client_id']}:{sec['client_secret']}".encode()).decode()
    req = urllib.request.Request(
        f"{DATABRICKS_HOST}/oidc/v1/token",
        data=urllib.parse.urlencode({"grant_type": "client_credentials", "scope": OAUTH_SCOPE}).encode(),
        headers={"Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    t1 = time.perf_counter()
    status, body, _ = _send(req, timeout=max(0.5, min(10.0, remaining_s)))
    timing["token_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    if status != 200:
        _cache["secret"] = None  # シークレットが入れ替わった可能性があるので、次は読み直す
        raise ApiError(502, "UPSTREAM_AUTH_FAILED", "could not obtain a Databricks OAuth token",
                       upstream_status=status, upstream_body=body[:300].decode("utf-8", "replace"))
    tok = json.loads(body)
    _cache["token"], _cache["token_expires_at"] = tok["access_token"], now + int(tok.get("expires_in", 3600))
    return _cache["token"]


def _as_float(p) -> float:
    # 検証では、エンドポイントの予測は数値の配列({"predictions": [291.28...]})だった。辞書なら最初の値を使う
    if isinstance(p, dict):
        p = next(iter(p.values()))
    return float(p)


def _predict(records: list[dict], client_request_id: str, deadline: float, timing: dict) -> dict:
    rows = [{"zone_id": r["zone_id"], **{col: r["pickup_hour"] for col in TIME_COLUMNS}} for r in records]
    body = json.dumps({"dataframe_records": rows, "client_request_id": client_request_id}).encode()
    url = f"{DATABRICKS_HOST}/serving-endpoints/{urllib.parse.quote(SERVING_ENDPOINT)}/invocations"
    for attempt in (1, 2):
        token = _token(timing, deadline - time.monotonic(), force=attempt == 2)
        timeout = min(UPSTREAM_TIMEOUT_S, deadline - time.monotonic())
        if timeout <= 0:
            raise ApiError(504, "UPSTREAM_TIMEOUT", "no time left to call Databricks")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            status, resp_body, headers = _send(req, timeout)
        finally:
            timing["databricks_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if status == 401 and attempt == 1:
            continue  # トークンが失効していた場合に1回だけ取り直す
        break
    if status != 200:
        raise ApiError(502, "UPSTREAM_ERROR", "Databricks Model Serving returned an error",
                       upstream_status=status, upstream_body=resp_body[:500].decode("utf-8", "replace"))
    predictions = json.loads(resp_body)["predictions"]
    return {
        "served_model_name": headers.get("served-model-name"),
        "predictions": [
            {"zone_id": r["zone_id"], "pickup_hour": r["pickup_hour"], "prediction": _as_float(p)}
            for r, p in zip(records, predictions, strict=True)
        ],
    }


def lambda_handler(event, context):
    global _cold
    started = time.perf_counter()
    deadline = time.monotonic() + context.get_remaining_time_in_millis() / 1000 - DEADLINE_MARGIN_S
    api_request_id = (event.get("requestContext") or {}).get("requestId", "unknown")
    client_request_id = f"apigw-{api_request_id}"
    fields = {"api_request_id": api_request_id, "client_request_id": client_request_id,
              "lambda_cold_start": _cold, "serving_endpoint": SERVING_ENDPOINT}
    _cold = False
    timing: dict = {}
    try:
        records = _validate(event)
        fields["n_records"] = len(records)
        status, body = 200, _predict(records, client_request_id, deadline, timing)
    except ApiError as e:
        status = e.status
        body = {"error": {"code": e.code, "message": str(e)}}
        if e.details:
            body["error"]["details"] = e.details
        fields.update(error_code=e.code, upstream_status=e.upstream_status, upstream_body=e.upstream_body)
    except Exception:
        logger.exception("predict.unhandled_error", extra=fields)
        status, body = 500, {"error": {"code": "INTERNAL_ERROR", "message": "internal error"}}
        fields["error_code"] = "INTERNAL_ERROR"
    timing["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    if status == 200:
        body["timing_ms"] = timing
    logger.log(logging.ERROR if status >= 500 else logging.INFO, "predict.completed",
               extra={**fields, "status": status, "timing_ms": timing})
    return _respond(status, body, api_request_id)
