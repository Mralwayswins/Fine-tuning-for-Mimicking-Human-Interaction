"""Offline unit tests for data conversion, audio auditing, and stub server helpers."""

from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_prep"))
sys.path.insert(0, str(ROOT / "agent"))

from convert_to_jsonl import convert_csv_to_jsonl, parse_legacy_turn  # noqa: E402
from build_db import tag_route  # noqa: E402
from stub_server import build_reply  # noqa: E402


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


audit_voice = _load_module("audit_voice", ROOT / "tts" / "00_audit_voice.py")


class TestDataPrep(unittest.TestCase):
    def test_parse_legacy_turn_extracts_all_roles(self):
        raw = "<s>[INST] <<SYS>> Be concise. <</SYS>> Hello! [/INST] Hi there. </s>"
        rec = parse_legacy_turn(raw)
        self.assertEqual(
            rec,
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello!"},
                    {"role": "assistant", "content": "Hi there."},
                ]
            },
        )

    def test_parse_legacy_turn_rejects_malformed_row(self):
        self.assertIsNone(parse_legacy_turn("incomplete row without markers"))

    def test_convert_csv_to_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.csv"
            dst = Path(tmp) / "out.jsonl"
            src.write_text(
                'text\n'
                '"<s>[INST] <<SYS>> Sys <</SYS>> Q1 [/INST] A1 </s>"\n'
                '"bad row"\n',
                encoding="utf-16",
            )
            ok, err = convert_csv_to_jsonl(src, dst, encoding="utf-16")
            self.assertEqual((ok, err), (1, 1))
            lines = dst.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"role": "assistant"', lines[0])


class TestAudioAudit(unittest.TestCase):
    def test_classify_priority(self):
        self.assertEqual(audit_voice.classify("misys0001.1"), "system")
        self.assertEqual(audit_voice.classify("mi0001.1"), "duplicate")
        self.assertEqual(audit_voice.classify("mi10250"), "unmapped")
        self.assertEqual(audit_voice.classify("custom"), "other")

    def test_ogg_duration_parses_vorbis_header_and_granule(self):
        # Construct minimal synthetic Ogg/Vorbis header (22050 Hz) + final OggS page (44100 samples = 2.0s)
        vorbis_ident = b"\x01vorbis" + struct.pack("<IBI", 0, 1, 22050)
        ogg_page = b"OggS" + b"\x00\x00" + struct.pack("<q", 44100) + b"\x00" * 16
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.ogg"
            p.write_bytes(vorbis_ident + ogg_page)
            dur = audit_voice.ogg_duration(str(p))
            self.assertIsNotNone(dur)
            self.assertAlmostEqual(dur, 2.0, places=4)


class TestAgentHelpers(unittest.TestCase):
    def test_tag_route_inference(self):
        self.assertEqual(tag_route("knowledge_base/route_kazari.md"), "kazari")
        self.assertEqual(tag_route("knowledge_base/route_yuzu.md"), "yuzu")
        self.assertEqual(tag_route("knowledge_base/world.md"), "common")

    def test_stub_server_reply_detects_lore(self):
        prompt = "--- NOTES ON YOUR LIFE (background knowledge) ---\nTea is at 4pm.\n"
        reply = build_reply(prompt)
        self.assertIn("I have my notes.", reply)
        self.assertIn("Tea is at 4pm.", reply)


if __name__ == "__main__":
    unittest.main()
