"""Download or verify & unpack the open-source QuantBox A-share dataset into data/.

Usage:
    # Option A: download directly from GitHub Release and unpack into ./data/
    python scripts/setup_ashare_data.py --download

    # Option B: unpack a manually downloaded archive
    python scripts/setup_ashare_data.py --from-archive quantbox-ashare-data-v1.0.0.tar.gz

Notes:
    - Uses only Python standard library so it works before/after installing pip deps.
    - Extracts strictly inside <repo>/data/ and refuses path traversal / symlinks.
    - Existing files are skipped unless --overwrite is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import tarfile
import urllib.request

DEFAULT_REPO = "Miruko2/quantbox"
DEFAULT_TAG = "v1.0.0"
DEFAULT_ASSET = "quantbox-ashare-data-v1.0.0.tar.gz"
ALLOWED_TOP_DIRS = frozenset({"ashare", "etf", "pit", "events", "calendar"})


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "quantbox-setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  {done / 1048576:.1f} / {total / 1048576:.1f} MB ({pct:.1f}%)", end="", flush=True)
    if total > 0:
        print()
    tmp.replace(dest)


def safe_unpack(archive_path: pathlib.Path, data_dir: pathlib.Path, *, overwrite: bool) -> tuple[int, int]:
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = data_dir.resolve()
    extracted = 0
    skipped = 0

    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"Refusing non-regular tar member: {m.name}")
            rel = pathlib.PurePosixPath(m.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Refusing unsafe path in archive: {m.name}")
            parts = rel.parts
            if parts and parts[0] == "data":
                parts = parts[1:]
            if not parts:
                continue
            if parts[0] not in ALLOWED_TOP_DIRS:
                raise ValueError(f"Unexpected top-level dataset directory: {parts[0]} ({m.name})")
            target = (resolved_root / pathlib.Path(*parts)).resolve()
            if not target.is_relative_to(resolved_root):
                raise ValueError(f"Path escapes data directory: {m.name}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            if target.exists() and not overwrite:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            tmp_target = target.with_suffix(target.suffix + ".partial")
            with src, tmp_target.open("wb") as out:
                while True:
                    buf = src.read(1024 * 256)
                    if not buf:
                        break
                    out.write(buf)
            tmp_target.replace(target)
            extracted += 1
    return extracted, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description="Install QuantBox A-share historical dataset into data/")
    parser.add_argument("--download", action="store_true", help="Download dataset tarball from GitHub Releases")
    parser.add_argument("--from-archive", type=pathlib.Path, help="Local path to quantbox-ashare-data-*.tar.gz")
    parser.add_argument("--url", default=f"https://github.com/{DEFAULT_REPO}/releases/download/{DEFAULT_TAG}/{DEFAULT_ASSET}")
    parser.add_argument("--sha256", default="", help="Optional expected SHA256 hex digest of the archive")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files under data/")
    parser.add_argument("--keep-archive", action="store_true", help="Keep downloaded .tar.gz after unpacking")
    args = parser.parse_args()

    if not args.download and args.from_archive is None:
        parser.print_help()
        return 2

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"

    if args.from_archive is not None:
        archive_path = args.from_archive.resolve()
        if not archive_path.is_file():
            print(f"[ERROR] Archive not found: {archive_path}", file=sys.stderr)
            return 1
        downloaded = False
    else:
        archive_path = data_dir / "_tmp" / DEFAULT_ASSET
        download_file(args.url, archive_path)
        downloaded = True

    actual_sha = sha256_file(archive_path)
    print(f"Archive SHA256: {actual_sha}")
    if args.sha256 and actual_sha.lower() != args.sha256.strip().lower():
        print(f"[ERROR] SHA256 mismatch! Expected {args.sha256}", file=sys.stderr)
        return 1

    extracted, skipped = safe_unpack(archive_path, data_dir, overwrite=args.overwrite)
    print(f"Done! Extracted {extracted} files into {data_dir} (skipped {skipped} existing files).")

    if downloaded and not args.keep_archive:
        archive_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
