"""Lightweight process entry for the public OKX microstructure services."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from quantbox.paths import DATA_DIR


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _stream_name(value: str) -> str:
    from quantbox.data.okx_microstructure import normalize_stream_name

    try:
        return normalize_stream_name(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
    from quantbox.data.okx_microstructure import DEFAULT_STREAM_NAME

    parser = argparse.ArgumentParser(prog="quantbox perp-data")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("okx-micro-audit")
    audit.add_argument("--stream", type=_stream_name, default=DEFAULT_STREAM_NAME)
    watch = commands.add_parser("okx-micro-watch")
    watch.add_argument("--symbols", default="BTC/USDT,ETH/USDT")
    watch.add_argument("--bucket-seconds", type=_positive_int, default=5)
    watch.add_argument("--seconds", type=_nonnegative_float, default=0.0)
    watch.add_argument("--max-events", type=_nonnegative_int, default=0)
    watch.add_argument("--stream", type=_stream_name, default=DEFAULT_STREAM_NAME)
    return parser


def _emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv: Sequence[str] | None = None, *, root: str | Path = DATA_DIR) -> int:
    args = _parser().parse_args(argv)
    if args.command == "okx-micro-audit":
        from quantbox.data.okx_microstructure import audit_okx_microstructure

        report = audit_okx_microstructure(root, stream=args.stream)
        _emit(report)
        return 0 if report.get("passed") else 2

    from quantbox.data.okx_microstructure import (
        normalize_inst_id,
        run_okx_microstructure_watch,
        watch_lock_name,
    )
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock

    inst_ids = [
        normalize_inst_id(symbol)
        for symbol in str(args.symbols).split(",")
        if symbol.strip()
    ]
    lock = ProcessLock(Path(root) / "crypto_perp" / watch_lock_name(args.stream))
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        _emit({"ready": False, "reason": "already_running", "error": str(exc)})
        return 2
    try:
        result = run_okx_microstructure_watch(
            inst_ids=inst_ids,
            root=root,
            bucket_ms=args.bucket_seconds * 1000,
            max_seconds=args.seconds,
            max_events=args.max_events,
            stream=args.stream,
        )
        _emit(result)
        return 0 if result.get("ready") else 2
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
