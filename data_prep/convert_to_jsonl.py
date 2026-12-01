"""Convert legacy Llama-2 [INST] / <<SYS>> CSV datasets into ChatML JSONL.

Expected input row format:
    <s>[INST] <<SYS>> {system_prompt} <</SYS>> {user_input} [/INST] {assistant_response} </s>

Usage:
    python data_prep/convert_to_jsonl.py --input data/raw_dialogues.csv --output data/chat_data.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

SYSTEM_PATTERN = re.compile(r"<<SYS>>(.*?)<</SYS>>", re.DOTALL)
USER_PATTERN = re.compile(r"<</SYS>>(.*?)\[/INST\]", re.DOTALL)
ASSISTANT_PATTERN = re.compile(r"\[/INST\](.*?)</s>", re.DOTALL)


def parse_legacy_turn(raw_text: str) -> dict | None:
    """Extract (system, user, assistant) fields from one legacy Llama-2 prompt string."""
    sys_m = SYSTEM_PATTERN.search(raw_text)
    usr_m = USER_PATTERN.search(raw_text)
    ast_m = ASSISTANT_PATTERN.search(raw_text)
    if not (sys_m and usr_m and ast_m):
        return None
    return {
        "messages": [
            {"role": "system", "content": sys_m.group(1).strip()},
            {"role": "user", "content": usr_m.group(1).strip()},
            {"role": "assistant", "content": ast_m.group(1).strip()},
        ]
    }


def convert_csv_to_jsonl(
    input_path: Path,
    output_path: Path,
    *,
    encoding: str = "utf-16",
    skip_header: bool = True,
) -> tuple[int, int]:
    """Convert all valid rows from input CSV to UTF-8 JSONL. Returns (converted, failed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    errors = 0

    with input_path.open("r", encoding=encoding, newline="") as infile, output_path.open(
        "w", encoding="utf-8"
    ) as outfile:
        reader = csv.reader(infile)
        if skip_header:
            next(reader, None)

        for row in reader:
            if not row:
                continue
            record = parse_legacy_turn(row[0])
            if record is not None:
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                processed += 1
            else:
                errors += 1

    return processed, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert legacy Llama-2 CSV turns to ChatML JSONL.")
    ap.add_argument("--input", type=Path, default=Path("data/raw_dialogues.csv"))
    ap.add_argument("--output", type=Path, default=Path("data/chat_data.jsonl"))
    ap.add_argument("--encoding", default="utf-16", help="Input CSV text encoding (default: utf-16)")
    ap.add_argument("--no-header", action="store_true", help="Do not skip the first CSV row")
    args = ap.parse_args(argv)

    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2

    processed, errors = convert_csv_to_jsonl(
        args.input,
        args.output,
        encoding=args.encoding,
        skip_header=not args.no_header,
    )
    print(f"Converted {processed} rows -> {args.output} ({errors} skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
