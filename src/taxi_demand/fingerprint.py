"""src/taxi_demandのコードの指紋。読み込んだコードとGitのコミットのコードを比べる(21日目)。"""
from __future__ import annotations

import hashlib
from pathlib import Path

PACKAGE_DIR = "src/taxi_demand"


def fingerprint(files: dict[str, bytes]) -> str:
    """相対パスと中身のSHA-256を、パスの順に並べてまとめたSHA-256。"""
    lines = [f"{path}\0{hashlib.sha256(body).hexdigest()}\n" for path, body in sorted(files.items())]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def read_package(repo_root: str) -> dict[str, bytes]:
    """チェックアウトの中のsrc/taxi_demandの.pyを、ルートからの相対パスをキーにして読む。"""
    root = Path(repo_root)
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted((root / PACKAGE_DIR).rglob("*.py"))
        if "__pycache__" not in p.parts
    }
