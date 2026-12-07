#!/usr/bin/env python3
"""Cross-platform installer and sync utility for the Context Anchor Antigravity plugin.

Copies only the runtime plugin bundle into ~/.gemini/config/plugins/context-anchor
(excluding .git, .github, tests, and __pycache__).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys

RUNTIME_FILES = (
    "plugin.json",
    "hooks.json",
    "README.md",
    "LICENSE",
    "assets/logo.svg",
    "scripts/context_anchor.py",
    "skills/context-anchor-inspect/SKILL.md",
)


def _default_target_dir() -> Path:
    return Path.home() / ".gemini" / "config" / "plugins" / "context-anchor"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_bundle(repo_root: Path, target_dir: Path) -> None:
    missing = [rel for rel in RUNTIME_FILES if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required plugin source files: {', '.join(missing)}")

    target_dir.mkdir(parents=True, exist_ok=True)
    for rel in RUNTIME_FILES:
        src = repo_root / rel
        dst = target_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Remove any stale bytecode or accidental non-runtime subdirectories in target scripts/
    pycache = target_dir / "scripts" / "__pycache__"
    if pycache.is_dir():
        shutil.rmtree(pycache, ignore_errors=True)


def check_bundle(repo_root: Path, target_dir: Path) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    for rel in RUNTIME_FILES:
        src = repo_root / rel
        dst = target_dir / rel
        if not src.is_file():
            diffs.append(f"missing in repo: {rel}")
        elif not dst.is_file():
            diffs.append(f"missing in target: {rel}")
        elif _sha256(src) != _sha256(dst):
            diffs.append(f"content differs: {rel}")
    return (len(diffs) == 0), diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install, verify, or remove the Context Anchor runtime plugin bundle."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=_default_target_dir(),
        help="Target plugin installation directory (default: ~/.gemini/config/plugins/context-anchor)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the installed bundle matches the repository runtime files byte-for-byte",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the installed plugin directory from --target",
    )
    ns = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    target_dir = ns.target.expanduser().resolve()

    if ns.uninstall:
        if target_dir.is_dir():
            shutil.rmtree(target_dir)
            print(f"Removed installed plugin directory: {target_dir}")
        else:
            print(f"Target directory does not exist (nothing to remove): {target_dir}")
        return 0

    if ns.check:
        ok, diffs = check_bundle(repo_root, target_dir)
        if ok:
            print(f"OK: Installed bundle matches repository runtime files ({target_dir})")
            return 0
        for item in diffs:
            print(f"DIFF: {item}", file=sys.stderr)
        return 1

    install_bundle(repo_root, target_dir)
    print(f"Installed Context Anchor runtime bundle ({len(RUNTIME_FILES)} files) to: {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
