"""Manage served model versions: ``churn-models list|activate <version>|rollback``.

Only the ``registry.json`` pointer changes; version directories are never modified.
A running API keeps its loaded model until ``POST /admin/reload`` (or a restart).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from churn_serving import model_store


def _list(root: Path) -> int:
    versions = model_store.list_versions(root)
    if not versions:
        print(f"no model versions in {root}; run `churn-train` first", file=sys.stderr)
        return 1
    active = model_store.active_version(root)
    for version in versions:
        meta_path = root / version / model_store.METADATA_FILE
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        auc = meta.get("metrics", {}).get("roc_auc")
        c = meta.get("params", {}).get("C")
        marker = "*" if version == active else " "
        details = []
        if c is not None:
            details.append(f"C={c}")
        if auc is not None:
            details.append(f"roc_auc={auc}")
        print(f"{marker} {version}  {'  '.join(details)}".rstrip())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn-models", description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="model store root (default: $CHURN_MODEL_DIR or artifacts/models)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list versions; '*' marks the active one")
    activate = sub.add_parser("activate", help="make VERSION the active model")
    activate.add_argument("version")
    sub.add_parser("rollback", help="re-activate the previously active version")
    args = parser.parse_args(argv)
    root = args.model_dir or model_store.store_root()

    if args.command == "list":
        return _list(root)
    try:
        if args.command == "activate":
            previous = model_store.active_version(root)
            model_store.set_active(args.version, root)
            print(f"active model: {args.version} (was {previous})")
        else:
            previous = model_store.active_version(root)
            version = model_store.rollback(root)
            print(f"rolled back: {previous} -> {version}")
    except KeyError as exc:  # KeyError wraps its message in quotes; unwrap it
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("POST /admin/reload (or restart the API) to serve the new version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
