"""CLI wrapper for the resumable local A-share corpus refresh."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantbox.data.ashare_bulk_refresh import (  # noqa: E402
    BulkRefreshError,
    load_manifest,
    refresh_corpus,
    summarise,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh locally cached A-share daily bars. Serial by design; "
            "the manifest is atomically saved after every symbol."
        )
    )
    parser.add_argument("--target", required=True, help="Required last bar YYYY-MM-DD")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--max-symbols", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Read the manifest and print status without fetching or writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest_path = (
        args.manifest
        or args.data_root / "_refresh_manifest_ashare_1d.json"
    )
    try:
        if args.status_only:
            from quantbox.data.ashare_bulk_refresh import discover_symbols

            result = summarise(
                discover_symbols(args.data_root),
                load_manifest(manifest_path),
                args.target,
            )
        else:
            result = refresh_corpus(
                data_root=args.data_root,
                target=args.target,
                manifest_path=manifest_path,
                max_symbols=args.max_symbols,
                chunk_size=args.chunk_size,
            )
    except BulkRefreshError as exc:
        print(f"[FAIL-CLOSED] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ready_for_strict_replay"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
