"""25日目の検証で手元のMacから実行するコマンド。

  replay   2025-07の乗車データを1時間分ずつAmazon S3に置く
  runs     ジョブの実行と投入の時刻を照合する
  compare  263ゾーンの予測を、直接呼び出しとAPI経由で比べる
  latency  直接呼び出しとAPI経由の応答時間を交互に測る
  errors   不正な入力を送り、返ったエラーを記録する
  probe    正しい入力を数回送る(障害を起こしたときに使う)
  trace    request_idでAmazon CloudWatch Logsを検索する
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.exceptions import ClientError
from databricks.sdk import WorkspaceClient

REGION = "ap-northeast-1"
JOB_NAME = "advent2026-feature-refresh"  # devターゲットでは先頭に"[dev <短い名前>] "が付く
ENDPOINT = "advent2026-demand"
SECRET_ID = "advent2026/databricks-sp"
LAMBDA_LOG_GROUP = "/aws/lambda/advent2026-predict"
API_LOG_GROUP = "/aws/apigateway/advent2026-api"
FEATURES = [f"advent2026.features.{n}" for n in
            ("pickups_1h", "pickups_avg_24h", "pickups_avg_168h", "pickups_same_hour_1w")]
REPORTS = Path("reports")
REPLAY_MONTH = "2025-07"  # 25_features.pyのreplay_monthと同じ月
TLC_CACHE = Path.home() / f".cache/advent2026/yellow_tripdata_{REPLAY_MONTH}.parquet"
TLC_URL = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{REPLAY_MONTH}.parquet"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append_csv(name: str, rows: list[dict]) -> None:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    df = pd.DataFrame(rows)
    if path.exists():
        # 回ごとに列が違う(timing_msの項目は呼び出しで変わる)ので、追記ではなく読み直して列をそろえる
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def safe_json(r: requests.Response) -> dict:
    try:
        body = r.json()
        return body if isinstance(body, dict) else {"body": body}
    except ValueError:
        return {}


def as_float(p) -> float:
    if isinstance(p, dict):  # handler.pyの_as_floatと同じ扱い
        p = next(iter(p.values()))
    return float(p)


# ---- Amazon S3への投入 ----

def cmd_replay(args) -> None:
    s3 = boto3.Session(profile_name=args.aws_profile, region_name=REGION).client("s3")
    if not TLC_CACHE.exists():
        TLC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(TLC_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(TLC_CACHE, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    table = pq.read_table(TLC_CACHE)
    hours = pc.floor_temporal(table["tpep_pickup_datetime"], unit="hour")
    start = datetime.fromisoformat(args.start)
    for i in range(args.hours):
        hour = start + timedelta(hours=i)
        key = f"trips/yellow_tripdata_{hour:%Y-%m-%dT%H}.parquet"
        try:
            s3.head_object(Bucket=args.bucket, Key=key)
            raise SystemExit(f"{key}は既にある。同じ名前の上書きではトリガーが動かないので、新しい時刻を指定する")
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NotFound"):
                raise
        part = table.filter(pc.equal(hours, pa.scalar(hour, type=hours.type)))
        buf = io.BytesIO()
        pq.write_table(part, buf, coerce_timestamps="us", allow_truncated_timestamps=True)
        started = utcnow()
        s3.put_object(Bucket=args.bucket, Key=key, Body=buf.getvalue())
        finished = utcnow()
        head = s3.head_object(Bucket=args.bucket, Key=key)
        row = {"key": key, "hour": hour.isoformat(), "rows": part.num_rows, "bytes": len(buf.getvalue()),
               "put_started_at": started, "put_finished_at": finished,
               "s3_last_modified": head["LastModified"].isoformat()}
        append_csv("25_puts.csv", [row])
        print(row)
        if i < args.hours - 1:
            time.sleep(args.interval)


# ---- ジョブの実行 ----

def ms_to_iso(ms: int | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="milliseconds") if ms else None


def find_job(w: WorkspaceClient):
    jobs = [j for j in w.jobs.list() if j.settings and j.settings.name and j.settings.name.endswith(JOB_NAME)]
    if len(jobs) != 1:
        raise SystemExit(f"名前が{JOB_NAME}で終わるジョブが{len(jobs)}件ある")
    return jobs[0]


def notebook_result(w: WorkspaceClient, task_run_id: int) -> dict:
    out = w.jobs.get_run_output(run_id=task_run_id)
    if out.notebook_output and out.notebook_output.result:
        return json.loads(out.notebook_output.result)
    return {}


def job_runs(w: WorkspaceClient, since_ms: int) -> pd.DataFrame:
    job = find_job(w)
    rows = []
    for run in w.jobs.list_runs(job_id=job.job_id, expand_tasks=True, start_time_from=since_ms):
        tasks = {t.task_key: t for t in run.tasks or []}
        feat = notebook_result(w, tasks["features"].run_id) if tasks.get("features") and tasks["features"].end_time else {}
        row = {
            "run_id": run.run_id,
            "trigger": run.trigger.value if run.trigger else None,
            "result": run.state.result_state.value if run.state and run.state.result_state else None,
            "run_start": ms_to_iso(run.start_time),
            "run_end": ms_to_iso(run.end_time),
            "files": [f.rsplit("/", 1)[-1] for f in feat.get("new_files", [])],
            "source_commit_ts": feat.get("source_commit_ts") or None,
            "rows_changed": feat.get("rows_changed"),
            "as_of": feat.get("as_of"),
        }
        for key in ("ingest", "features", "publish_online"):
            row[f"{key}_end"] = ms_to_iso(tasks[key].end_time) if key in tasks else None
        rows.append(row)
    return pd.DataFrame(rows)


def cmd_runs(args) -> None:
    w = WorkspaceClient(profile=args.profile)
    puts = pd.read_csv(REPORTS / "25_puts.csv")
    since = int(pd.Timestamp(puts["put_started_at"].min()).timestamp() * 1000) - 60_000
    runs = job_runs(w, since)
    if runs.empty:
        raise SystemExit("投入のあとに起動した実行がない")
    runs.to_csv(REPORTS / "25_runs.csv", index=False)
    print(runs.drop(columns="files").to_string(index=False))

    puts["file"] = puts["key"].str.rsplit("/", n=1).str[-1]
    merged = puts.merge(runs.explode("files").rename(columns={"files": "file"}), on="file", how="left")

    def ts(col: str) -> pd.Series:
        return pd.to_datetime(merged[col], utc=True)

    merged["put_to_run_start_s"] = (ts("run_start") - ts("put_finished_at")).dt.total_seconds()
    merged["run_start_to_commit_s"] = (ts("source_commit_ts") - ts("run_start")).dt.total_seconds()
    merged["commit_to_online_confirmed_s"] = (ts("publish_online_end") - ts("source_commit_ts")).dt.total_seconds()
    merged["put_to_online_confirmed_s"] = (ts("publish_online_end") - ts("put_finished_at")).dt.total_seconds()
    merged.to_csv(REPORTS / "25_put_to_online.csv", index=False)
    cols = ["file", "put_finished_at", "run_id", "result", "put_to_run_start_s", "run_start_to_commit_s",
            "commit_to_online_confirmed_s", "put_to_online_confirmed_s"]
    print(merged[cols].to_string(index=False))

    # 最後の実体化の時刻(14日目のpublish_onlineと同じAPIで読む)
    for name in FEATURES:
        for mf in w.feature_engineering.list_materialized_features(feature_name=name):
            if mf.is_online:
                print(name, mf.table_name, mf.last_materialization_time)


def latest_as_of(args) -> str:
    if args.hour:
        return args.hour
    w = WorkspaceClient(profile=args.profile)
    runs = job_runs(w, int((time.time() - 7 * 86400) * 1000))
    if runs.empty:
        raise SystemExit("成功した実行がない。--hourで時刻を指定する")
    ok = runs[(runs["result"] == "SUCCESS") & runs["as_of"].notna()].sort_values("run_start")
    if ok.empty:
        raise SystemExit("成功した実行がない。--hourで時刻を指定する")
    return ok.iloc[-1]["as_of"]


# ---- APIと直接呼び出し ----

def call_api(args, payload: dict | None, *, sign: bool = True, raw_body: bytes | None = None):
    body = raw_body if raw_body is not None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if sign:
        creds = boto3.Session(profile_name=args.api_profile, region_name=REGION).get_credentials()
        req = AWSRequest(method="POST", url=args.api_url, data=body, headers=headers)
        SigV4Auth(creds.get_frozen_credentials(), "execute-api", REGION).add_auth(req)
        headers = dict(req.headers)
    t0 = time.perf_counter()
    r = requests.post(args.api_url, data=body, headers=headers, timeout=60)  # 署名したものと同じ本文を送る
    return r, (time.perf_counter() - t0) * 1000


_token: dict = {}


def databricks_token(args) -> str:
    if _token.get("expires_at", 0) > time.time() + 300:
        return _token["value"]
    sm = boto3.Session(profile_name=args.aws_profile, region_name=REGION).client("secretsmanager")
    sec = json.loads(sm.get_secret_value(SecretId=SECRET_ID)["SecretString"])
    r = requests.post(f"{args.host}/oidc/v1/token", auth=(sec["client_id"], sec["client_secret"]),
                      data={"grant_type": "client_credentials", "scope": "all-apis"}, timeout=30)
    r.raise_for_status()
    tok = r.json()
    _token.update(value=tok["access_token"], expires_at=time.time() + tok["expires_in"])
    return _token["value"]


def call_direct(args, records: list[dict]):
    cols = [c for c in args.time_columns.split(",") if c]
    rows = [{"zone_id": r["zone_id"], **{c: r["pickup_hour"] for c in cols}} for r in records]
    token = databricks_token(args)  # トークンの取得は時間に含めない
    t0 = time.perf_counter()
    r = requests.post(
        f"{args.host}/serving-endpoints/{ENDPOINT}/invocations",
        headers={"Authorization": f"Bearer {token}"},
        json={"dataframe_records": rows, "client_request_id": f"direct-{uuid.uuid4().hex[:12]}"},
        timeout=600,
    )
    return r, (time.perf_counter() - t0) * 1000


def cmd_compare(args) -> None:
    hour = latest_as_of(args)
    records = [{"zone_id": z, "pickup_hour": hour} for z in range(1, 264)]
    api, _ = call_api(args, {"records": records})
    direct, _ = call_direct(args, records)
    api.raise_for_status()
    direct.raise_for_status()
    a = [p["prediction"] for p in api.json()["predictions"]]
    d = [as_float(p) for p in direct.json()["predictions"]]
    diffs = [abs(x - y) for x, y in zip(a, d, strict=True)]
    result = {
        "hour": hour, "zones": len(diffs), "exact_match": sum(x == y for x, y in zip(a, d)),
        "max_abs_diff": max(diffs), "api_served_model_name": api.json().get("served_model_name"),
        "direct_served_model_name": direct.headers.get("served-model-name"),
        "api_request_id": api.json().get("request_id"),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "25_compare.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def cmd_latency(args) -> None:
    hour = latest_as_of(args)
    records = [{"zone_id": 161, "pickup_hour": hour}]
    order = ["api", "direct"] if args.first == "api" else ["direct", "api"]
    rows = []
    for i in range(args.n):
        for kind in order:
            if kind == "api":
                r, ms = call_api(args, {"records": records})
                body = safe_json(r)
                timing = {f"lambda_{k}": v for k, v in (body.get("timing_ms") or {}).items()}
                rows.append({"label": args.label, "i": i, "kind": kind, "status": r.status_code, "client_ms": ms,
                             "request_id": body.get("request_id"), **timing})
            else:
                r, ms = call_direct(args, records)
                rows.append({"label": args.label, "i": i, "kind": kind, "status": r.status_code, "client_ms": ms})
            print(rows[-1])
        time.sleep(args.sleep)
    append_csv("25_latency.csv", rows)
    df = pd.DataFrame(rows)
    print(df[df["status"] == 200].groupby("kind")["client_ms"].describe(percentiles=[0.5, 0.95]).to_string())


def cmd_errors(args) -> None:
    hour = latest_as_of(args)
    ok = {"zone_id": 161, "pickup_hour": hour}
    cases = {
        "zone_0": {"records": [{**ok, "zone_id": 0}]},
        "zone_264": {"records": [{**ok, "zone_id": 264}]},
        "zone_string": {"records": [{**ok, "zone_id": "161"}]},
        "missing_pickup_hour": {"records": [{"zone_id": 161}]},
        "hour_not_on_the_hour": {"records": [{**ok, "pickup_hour": hour[:14] + "30:00"}]},
        "hour_with_timezone": {"records": [{**ok, "pickup_hour": hour + "Z"}]},
        "feature_override": {"records": [{**ok, "pickups_1h": 9999}]},
        "empty_records": {"records": []},
        "too_many_records": {"records": [ok] * 264},
        "not_json": b"zone_id=161",
        "unsigned": {"records": [ok]},
    }
    rows = []
    for name, payload in cases.items():
        raw = payload if isinstance(payload, bytes) else None
        r, ms = call_api(args, None if raw else payload, sign=name != "unsigned", raw_body=raw)
        body = safe_json(r)
        err = body.get("error") or {}
        rows.append({
            "case": name, "status": r.status_code, "code": err.get("code"),
            "message": err.get("message") or body.get("message"), "details": json.dumps(err.get("details")),
            "request_id": body.get("request_id"),
            "apigw_requestid": r.headers.get("apigw-requestid"),  # HTTP APIはリクエストIDをこのヘッダーで返す(署名のない403にも付いた)
        })
        print(rows[-1])
    append_csv("25_errors.csv", rows)


def cmd_probe(args) -> None:
    hour = latest_as_of(args)
    rows = []
    for i in range(args.n):
        r, ms = call_api(args, {"records": [{"zone_id": 161, "pickup_hour": hour}]})
        body = safe_json(r)
        rows.append({"label": args.label, "i": i, "status": r.status_code, "client_ms": ms,
                     "code": (body.get("error") or {}).get("code"), "request_id": body.get("request_id"),
                     "apigw_requestid": r.headers.get("apigw-requestid"), "at": utcnow()})
        print(rows[-1])
        time.sleep(2)
    append_csv("25_probe.csv", rows)


# ---- Amazon CloudWatch Logs ----

def insights(logs, group: str, query: str, start: int, end: int) -> dict:
    qid = logs.start_query(logGroupName=group, startTime=start, endTime=end, queryString=query)["queryId"]
    while True:
        res = logs.get_query_results(queryId=qid)
        if res["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            return res
        time.sleep(1)


def cmd_trace(args) -> None:
    logs = boto3.Session(profile_name=args.aws_profile, region_name=REGION).client("logs")
    end = int(time.time())
    start = end - args.minutes * 60
    rid = args.request_id
    queries = {
        LAMBDA_LOG_GROUP: (
            "fields @timestamp, level, message, requestId, status, error_code, upstream_status, "
            "lambda_cold_start, timing_ms.secret_ms, timing_ms.token_ms, timing_ms.databricks_ms, timing_ms.total_ms"
            f' | filter api_request_id = "{rid}" | sort @timestamp asc'
        ),
        API_LOG_GROUP: f'fields @timestamp, @message | filter requestId = "{rid}"',
    }
    for group, query in queries.items():
        res = insights(logs, group, query, start, end)
        print("==", group, res["status"])
        for row in res["results"]:
            print({f["field"]: f["value"] for f in row if f["field"] != "@ptr"})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE"), help="Databricks CLIのプロファイル")
    p.add_argument("--host", default=os.environ.get("DATABRICKS_HOST"), help="https://<workspace-url>")
    p.add_argument("--aws-profile", default=os.environ.get("AWS_ADMIN_PROFILE"),
                   help="Amazon S3、AWS Secrets Manager、Amazon CloudWatch Logsを使うプロファイル")
    p.add_argument("--api-profile", default=os.environ.get("AWS_API_PROFILE", "advent2026-api-client"))
    p.add_argument("--api-url", default=os.environ.get("API_URL"))
    p.add_argument("--time-columns", default=os.environ.get("TIME_COLUMNS", "target_hour"))
    p.add_argument("--hour", help="予測する時刻。省くと最後に成功した実行のas_of")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--bucket", required=True)
    r.add_argument("--start", required=True, help="例: 2025-07-01T00:00:00")
    r.add_argument("--hours", type=int, default=1)
    r.add_argument("--interval", type=int, default=600, help="ファイルのあいだの秒数")
    sub.add_parser("runs")
    sub.add_parser("compare")
    lat = sub.add_parser("latency")
    lat.add_argument("--n", type=int, default=50)
    lat.add_argument("--first", choices=["api", "direct"], default="api")
    lat.add_argument("--sleep", type=float, default=1.0)
    lat.add_argument("--label", default="warm")
    sub.add_parser("errors")
    pr = sub.add_parser("probe")
    pr.add_argument("--n", type=int, default=3)
    pr.add_argument("--label", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--request-id", required=True)
    t.add_argument("--minutes", type=int, default=60)
    args = p.parse_args()
    {"replay": cmd_replay, "runs": cmd_runs, "compare": cmd_compare, "latency": cmd_latency,
     "errors": cmd_errors, "probe": cmd_probe, "trace": cmd_trace}[args.cmd](args)


if __name__ == "__main__":
    main()
