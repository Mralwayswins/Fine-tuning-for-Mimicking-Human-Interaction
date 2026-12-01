"""Package verified .ogg speech clips and manifests into a single ZIP archive.

Uses ZIP_STORED because .ogg streams are already compressed.
Paths default relative to the repository root and can be overridden via CLI flags.

Usage:
    python tts/01_package_dataset.py --voice-dir data/raw_voice --ids-file data/voice_ids.txt
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Package raw .ogg speech clips for cloud GPU training.")
    ap.add_argument("--voice-dir", type=Path, default=ROOT / "data" / "raw_voice")
    ap.add_argument("--ids-file", type=Path, default=ROOT / "data" / "voice_ids.txt")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "voice_manifest.jsonl")
    ap.add_argument("--ref-file", type=Path, default=ROOT / "data" / "voice_ref.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "tts" / "voice_raw.zip")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ids = [ln.strip() for ln in args.ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Clips to package: {len(ids)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    missing = 0
    written = 0
    total = 0

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, vid in enumerate(ids):
            src = args.voice_dir / f"{vid}.ogg"
            if not src.exists():
                missing += 1
                continue
            zf.write(src, arcname=f"clips/{vid}.ogg")
            written += 1
            total += src.stat().st_size
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(ids)} ... {total / 1e6:.0f} MB")

        zf.write(args.ids_file, arcname="voice_ids.txt")
        if args.manifest.exists():
            zf.write(args.manifest, arcname="voice_manifest.jsonl")
        if args.ref_file.exists():
            zf.write(args.ref_file, arcname="voice_ref.jsonl")

    print(f"Wrote {written} clips ({missing} missing) -> {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
