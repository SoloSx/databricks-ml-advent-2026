"""Gitの資格情報とGit folderの状態を確かめる。手元のMacから実行する(21日目)。"""
from __future__ import annotations

import argparse
import json
import subprocess

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ObjectType


def list_credentials(w: WorkspaceClient) -> list[dict]:
    """登録したGitの資格情報。トークンそのものは返らない。"""
    return [
        {
            "credential_id": c.credential_id,
            "git_provider": c.git_provider,
            "name": c.name,
            "git_username": c.git_username,
            "is_default_for_provider": c.is_default_for_provider,
        }
        for c in w.git_credentials.list()
    ]


def remote_head(branch: str) -> str | None:
    """手元のクローンのoriginで、ブランチのHEADのコミットを引く。"""
    out = subprocess.run(
        ["git", "ls-remote", "origin", f"refs/heads/{branch}"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return out[0] if out else None


def folder_status(w: WorkspaceClient, path: str) -> dict:
    obj = w.workspace.get_status(path)
    is_git = obj.object_type == ObjectType.REPO or (obj.directory_info and obj.directory_info.is_git_folder)
    if not is_git:
        raise SystemExit(f"{path}はGit folderではない: {obj.object_type}")
    repo = w.repos.get(obj.object_id)
    head = remote_head(repo.branch) if repo.branch else None
    return {
        "path": path,
        "repo_id": repo.id,
        "url": repo.url,
        "branch": repo.branch,
        "head_commit_id": repo.head_commit_id,
        "matches_remote_head": repo.head_commit_id == head,
        "git_cli_enabled": repo.git_cli_enabled,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gitの資格情報とGit folderの状態")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("credentials")
    p = sub.add_parser("status")
    p.add_argument("paths", nargs="+")
    args = parser.parse_args()

    w = WorkspaceClient()
    if args.command == "credentials":
        result = list_credentials(w)
    else:
        result = [folder_status(w, path) for path in args.paths]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
