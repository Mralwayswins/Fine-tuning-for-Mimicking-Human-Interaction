"""
04_speak.py   (RUN LOCALLY, after downloading the trained model)

Minimal `speak(text)` helper that wraps the trained Minato VITS so the minato-bot
agent can voice a line. NOTE: this voice speaks JAPANESE (it was trained on the
original JP voice acting). To voice the English LLM replies you must either have
the LLM also emit a Japanese line, or swap to a cross-lingual cloner (XTTS).

Download from the Kaggle run and place together:
  tts/model/best_model.pth
  tts/model/config.json

Install locally (CPU inference is fine for single sentences):
  pip install coqui-tts cutlet unidic-lite

Usage:
  python 04_speak.py "おはよう。今日もよろしくね。"
"""
import os, sys

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PTH = os.path.join(MODEL_DIR, "best_model.pth")
CONFIG    = os.path.join(MODEL_DIR, "config.json")

_tts = None
def _get_tts():
    global _tts
    if _tts is None:
        from TTS.api import TTS
        _tts = TTS(model_path=MODEL_PTH, config_path=CONFIG,
                   progress_bar=False, gpu=False)
    return _tts

def speak(text: str, out_wav: str = "minato_out.wav") -> str:
    """Synthesize `text` (Japanese) to a wav file; returns the path."""
    _get_tts().tts_to_file(text=text, file_path=out_wav)
    return out_wav

if __name__ == "__main__":
    txt = sys.argv[1] if len(sys.argv) > 1 else "おはよう。今日もよろしくね。"
    path = speak(txt)
    print(f"wrote {path}")
