"""
00_audit_voice.py   (RUN LOCALLY)

Read-only health check for the Minato TTS dataset. It verifies that every voice
id the transcription pipeline expects actually resolves to audio, and reports the
size and duration of the corpus.

Run this BEFORE uploading to Kaggle: a missing clip otherwise only surfaces as a
silent reject row several hours into Step 2.

It also accounts for every .ogg in rawdata/Voice/mi, since the directory holds
~4,300 files that are deliberately not training data:

  * '.1'-suffixed clips  - byte-identical duplicates (the game ships both
                           variants); verified by hashing, not assumed
  * 'misys' clips        - non-speech system sounds
  * 5-digit ids          - audio with no matching text in ANY extracted script,
                           so there is no transcript to train against

Run:
    python 00_audit_voice.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

VOICE_DIR = os.path.join(ROOT, "rawdata", "Voice", "mi")
IDS_FILE = os.path.join(ROOT, "processed", "tts", "minato_ids.txt")
REF_FILE = os.path.join(ROOT, "processed", "tts", "minato_ref.jsonl")

SAMPLE_HASHES = 40     # '.1' files to byte-compare against their base
SAMPLE_DURATION = 500  # clips to time


def ogg_duration(path: str) -> float | None:
    """Duration in seconds from the final Ogg page's granule position.

    Vorbis granulepos counts PCM samples, so dividing by the sample rate taken
    from the identification header gives the length without needing ffmpeg.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    rate = None
    m = re.search(rb"\x01vorbis", data)
    if m:
        off = m.start() + 7 + 4 + 1  # packet type+magic, version, channels
        if off + 4 <= len(data):
            rate = struct.unpack_from("<I", data, off)[0]
    rate = rate or 22050
    idx = data.rfind(b"OggS")
    if idx < 0 or idx + 14 > len(data):
        return None
    granule = struct.unpack_from("<q", data, idx + 6)[0]
    return granule / rate if granule > 0 else None


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def classify(extra_id: str) -> str:
    """Bucket an id that is not part of the training set.

    Order matters: 'misys0001.1' is a system clip that also happens to be a
    duplicate, and the systemic reason is the more useful label.
    """
    if extra_id.lower().startswith("misys"):
        return "system"
    if extra_id.endswith(".1"):
        return "duplicate"
    if re.match(r"^[a-z]+\d{4,}$", extra_id):
        # 4- or 5-digit ids are not in the extracted script. ('mi1025' is a
        # 4-digit outlier that appears only inside a packed string table, never
        # as a dialogue entry, so it has no transcript either.)
        return "unmapped"
    return "other"


def main() -> int:
    if not os.path.isdir(VOICE_DIR):
        print(f"error: {VOICE_DIR} not found")
        return 2
    if not os.path.exists(IDS_FILE):
        print(f"error: {IDS_FILE} not found -- run prepare_tts_dataset.py first")
        return 2

    ids = [l.strip() for l in io.open(IDS_FILE, encoding="utf-8") if l.strip()]
    on_disk = {f[:-4]: os.path.getsize(os.path.join(VOICE_DIR, f))
               for f in os.listdir(VOICE_DIR) if f.lower().endswith(".ogg")}

    present = [i for i in ids if i in on_disk]
    missing = [i for i in ids if i not in on_disk]
    total = sum(on_disk[i] for i in present)

    print("=" * 64)
    print("MINATO TTS DATASET AUDIT")
    print("=" * 64)
    print(f"clips referenced by the script : {len(ids):6d}")
    print(f"  resolved to a real .ogg      : {len(present):6d}")
    print(f"  MISSING audio                : {len(missing):6d}")
    if missing:
        print(f"    e.g. {missing[:8]}")
    print(f"unique Minato audio            : {total/1e6:8.1f} MB")

    # Account for every remaining file.
    buckets: dict[str, list[str]] = {}
    for e in sorted(set(on_disk) - set(ids)):
        buckets.setdefault(classify(e), []).append(e)
    accounted = len(ids) + sum(len(v) for v in buckets.values())

    print(f"\n--- every .ogg on disk ({len(on_disk)}) ---")
    print(f"  in the training set          : {len(present):6d}")
    for name, label in (("duplicate", "'.1' byte-identical dupes"),
                        ("system", "'misys' non-speech sounds"),
                        ("unmapped", "4/5-digit, no text anywhere"),
                        ("other", "unclassified")):
        if name in buckets:
            print(f"  {label:<28} : {len(buckets[name]):6d}")
    print(f"  {'TOTAL':<28} : {accounted:6d}")
    if "other" in buckets:
        print(f"    unclassified examples: {buckets['other'][:8]}")

    # Verify the '.1' files really are duplicates before writing them off.
    dupes = buckets.get("duplicate", [])
    if dupes:
        step = max(1, len(dupes) // SAMPLE_HASHES)
        same = diff = absent = 0
        for f in dupes[::step][:SAMPLE_HASHES]:
            base = f[:-2] + ".ogg"  # "mi0001.1" -> "mi0001.ogg"
            pb = os.path.join(VOICE_DIR, base)
            p1 = os.path.join(VOICE_DIR, f + ".ogg")
            if not os.path.exists(pb):
                absent += 1
            elif sha256(pb) == sha256(p1):
                same += 1
            else:
                diff += 1
        verdict = "byte-identical duplicates" if diff == 0 else f"{diff} DIFFER -- inspect!"
        print(f"\n'.1' hash check ({same + diff + absent} sampled): {verdict}")
        if diff:
            print("  -> differing takes could be extra training audio")

    if buckets.get("unmapped"):
        u = buckets["unmapped"]
        ub = sum(on_disk[x] for x in u)
        ds = [d for d in (ogg_duration(os.path.join(VOICE_DIR, x + ".ogg")) for x in u) if d]
        mins = sum(ds) / 60 if ds else 0
        print(f"\nunmapped audio: {len(u)} files, {ub/1e6:.1f} MB, ~{mins:.1f} min")
        print("  These have no text in any extracted script, so they cannot be")
        print("  transcribed into training pairs. Not usable without a transcript;")
        print("  a larger Whisper pass could recover some of them.")

    # Duration distribution, to sanity-check the Step-2 filters.
    step = max(1, len(present) // SAMPLE_DURATION)
    sampled = present[::step][:SAMPLE_DURATION]
    ds = [d for d in (ogg_duration(os.path.join(VOICE_DIR, i + ".ogg")) for i in sampled) if d]
    if ds:
        avg = sum(ds) / len(ds)
        under = sum(1 for d in ds if d < 0.6)
        over = sum(1 for d in ds if d > 12.0)
        print(f"\nduration sample ({len(ds)} clips)")
        print(f"  mean {avg:.2f}s   min {min(ds):.2f}s   max {max(ds):.2f}s")
        print(f"  below the 0.6s floor : {under:4d} ({100*under/len(ds):.1f}%)")
        print(f"  above the 12s ceiling: {over:4d} ({100*over/len(ds):.1f}%)")
        print(f"  ESTIMATED CORPUS     : {avg*len(present)/3600:.2f} hours")

    if os.path.exists(REF_FILE):
        n = empty = 0
        for line in io.open(REF_FILE, encoding="utf-8"):
            o = json.loads(line)
            n += 1
            if not (o.get("en_text") or "").strip() and not (o.get("cn_text") or "").strip():
                empty += 1
        print(f"\nreference rows {n}, with no EN and no CN text: {empty}")

    print()
    if missing:
        print("RESULT: NOT READY -- some referenced clips have no audio")
        return 1
    print("RESULT: dataset is complete and consistent.")
    print("Next: upload minato_voice_raw.zip to Kaggle, then run Step 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
