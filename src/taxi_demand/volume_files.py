"""手元のファイルとUnity Catalogのボリュームのあいだで、Files APIを使ってファイルをやり取りする。

PYTHONPATH=src python -m taxi_demand.volume_files [--profile <profile>] <command> ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from databricks.sdk import WorkspaceClient

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
CACHE_DIR = Path.home() / ".cache" / "advent2026"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_tlc(months: list[str]) -> list[dict]:
    """TLCの月次Parquetを手元のキャッシュに保存する。保存済みのものは取得し直さない。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for month in months:
        name = f"yellow_tripdata_{month}.parquet"
        path = CACHE_DIR / name
        if not path.exists():
            urllib.request.urlretrieve(f"{TLC_BASE_URL}/trip-data/{name}", path)
        results.append({"local": str(path), "bytes": path.stat().st_size, "sha256": sha256_of(path)})
    return results


def upload(w: WorkspaceClient, files: list[Path], volume_dir: str, overwrite: bool) -> list[dict]:
    """手元のファイルをボリュームのディレクトリへ1つずつ置き、時間を測る。"""
    volume_dir = volume_dir.rstrip("/")
    w.files.create_directory(volume_dir)  # 既にあっても成功する
    results = []
    for path in files:
        remote = f"{volume_dir}/{path.name}"
        started = time.perf_counter()
        w.files.upload_from(file_path=remote, source_path=str(path), overwrite=overwrite)
        seconds = time.perf_counter() - started
        finished_at = now_utc()
        meta = w.files.get_metadata(remote)
        results.append(
            {
                "remote": remote,
                "local_bytes": path.stat().st_size,
                "remote_bytes": meta.content_length,
                "seconds": round(seconds, 2),
                "finished_at": finished_at,
                "sha256": sha256_of(path),
            }
        )
    return results


def download(w: WorkspaceClient, remotes: list[str], dest_dir: Path) -> list[dict]:
    """ボリュームのファイルを手元のディレクトリへ1つずつ取得し、時間を測る。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for remote in remotes:
        dest = dest_dir / remote.rsplit("/", 1)[-1]
        started = time.perf_counter()
        w.files.download_to(file_path=remote, destination=str(dest), overwrite=True)
        results.append(
            {
                "remote": remote,
                "local": str(dest),
                "bytes": dest.stat().st_size,
                "seconds": round(time.perf_counter() - started, 2),
                "sha256": sha256_of(dest),
            }
        )
    return results


def list_dir(w: WorkspaceClient, volume_dir: str) -> list[dict]:
    return [
        {
            "path": entry.path,
            "is_directory": entry.is_directory,
            "bytes": entry.file_size,
            "last_modified_ms": entry.last_modified,
        }
        for entry in w.files.list_directory_contents(volume_dir)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Unity Catalogのボリュームとファイルをやり取りする")
    parser.add_argument("--profile", default=None, help=".databrickscfgのプロファイル名。省略すると環境変数の設定を使う")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-tlc", help="TLCの月次Parquetを手元に保存する")
    p_fetch.add_argument("--months", nargs="+", default=[f"2025-{m:02d}" for m in range(1, 7)])

    p_up = sub.add_parser("upload", help="手元のファイルをボリュームのディレクトリへ置く")
    p_up.add_argument("files", nargs="+", type=Path)
    p_up.add_argument("--to", required=True, help="/Volumes/<catalog>/<schema>/<volume>/<dir>")
    p_up.add_argument("--overwrite", action="store_true")

    p_down = sub.add_parser("download", help="ボリュームのファイルを手元へ取得する")
    p_down.add_argument("remotes", nargs="+")
    p_down.add_argument("--dest", type=Path, default=Path("downloads"))

    p_ls = sub.add_parser("ls", help="ボリュームのディレクトリの中身を表示する")
    p_ls.add_argument("path")

    args = parser.parse_args()
    if args.command == "fetch-tlc":
        results = fetch_tlc(args.months)
    else:
        w = WorkspaceClient(profile=args.profile) if args.profile else WorkspaceClient()
        if args.command == "upload":
            results = upload(w, args.files, args.to, args.overwrite)
        elif args.command == "download":
            results = download(w, args.remotes, args.dest)
        else:
            results = list_dir(w, args.path)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
