"""
02_transcribe_and_build.py   (RUN ON KAGGLE T4 GPU)

Turns the raw Minato .ogg clips into an LJSpeech-format VITS dataset:
  decode ogg->wav 22.05k mono 16-bit  ->  clean (trim/normalise/length-filter)
  ->  Whisper large-v3 (ja) transcript ->  metadata.csv (train/val split).

Why Whisper and not the English script: the audio is the ORIGINAL Japanese voice
acting; the extracted en_text is a translation that does not phonetically match
the waveform. VITS learns text->audio alignment, so the transcript MUST be the
actual Japanese being spoken. Whisper large-v3 (ja) gives us that.

Kaggle setup (Notebook -> Settings):
  - Accelerator: GPU T4 x1
  - Internet: ON  (needed for pip + model download)
  - Add data: your private "minato-voice-raw" dataset

Install (first cell of the notebook):
  !pip -q install faster-whisper soundfile librosa pydub
  !apt-get -qq install -y ffmpeg   # usually already present on Kaggle

Run:
  !python 02_transcribe_and_build.py

Output (write to /kaggle/working so it persists as notebook output):
  /kaggle/working/minato_ljspeech/wavs/mi####.wav
  /kaggle/working/minato_ljspeech/metadata.csv          (all rows)
  /kaggle/working/minato_ljspeech/metadata_train.csv    (95%)
  /kaggle/working/minato_ljspeech/metadata_val.csv      (5%)
  /kaggle/working/minato_ljspeech/rejects.csv           (what we dropped + why)
"""
import os, glob, csv, json, random, subprocess, sys

IN_DIR   = "/kaggle/input/minato-voice-raw/mi"
IDS_FILE = "/kaggle/input/minato-voice-raw/minato_ids.txt"
OUT_DIR  = "/kaggle/working/minato_ljspeech"
WAV_DIR  = os.path.join(OUT_DIR, "wavs")

SR              = 22050      # VITS standard sample rate
MIN_SEC         = 0.6        # drop sub-0.6s blips (VITS alignment instability)
MAX_SEC         = 12.0       # drop >12s (VRAM + alignment)
TARGET_LUFS     = -23.0      # broadcast loudness normalise
# Whisper confidence gates -- filter out non-speech vocalizations, breaths, and SFX with no
# real text; these throw them out so the model isn't trained on garbage alignment.
MAX_NOSPEECH    = 0.6
MIN_AVGLOGPROB  = -1.0
VAL_FRACTION    = 0.05
SEED            = 1234

def decode_clean(src_ogg, dst_wav):
    """ogg -> 22.05k mono 16-bit wav, silence-trimmed + loudness-normalised, via ffmpeg.
    Returns duration in seconds, or None if ffmpeg/probe fails."""
    af = (
        "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-50dB:"
        "detection=peak,areverse,"
        "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-50dB:"
        "detection=peak,areverse,"
        f"loudnorm=I={TARGET_LUFS}:TP=-2.0:LRA=11"
    )
    cmd = ["ffmpeg", "-y", "-i", src_ogg, "-af", af,
           "-ar", str(SR), "-ac", "1", "-sample_fmt", "s16", dst_wav]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst_wav):
        return None
    # probe duration
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", dst_wav],
        capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return None

def main():
    os.makedirs(WAV_DIR, exist_ok=True)
    from faster_whisper import WhisperModel

    print("loading Whisper large-v3 on GPU ...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    with open(IDS_FILE, encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    print(f"clips to process: {len(ids)}")

    kept, rejects = [], []
    for i, vid in enumerate(ids):
        src = os.path.join(IN_DIR, vid + ".ogg")
        if not os.path.exists(src):
            rejects.append((vid, "no_ogg", "")); continue
        dst = os.path.join(WAV_DIR, vid + ".wav")

        dur = decode_clean(src, dst)
        if dur is None:
            rejects.append((vid, "decode_fail", "")); continue
        if dur < MIN_SEC:
            rejects.append((vid, f"too_short_{dur:.2f}s", "")); os.remove(dst); continue
        if dur > MAX_SEC:
            rejects.append((vid, f"too_long_{dur:.2f}s", "")); os.remove(dst); continue

        # Whisper transcription on the cleaned wav
        segments, info = model.transcribe(
            dst, language="ja", beam_size=5,
            vad_filter=True, no_speech_threshold=MAX_NOSPEECH)
        seg_list = list(segments)
        text = "".join(s.text for s in seg_list).strip()
        if not text:
            rejects.append((vid, "empty_transcript", "")); os.remove(dst); continue
        avg_lp = sum(s.avg_logprob for s in seg_list) / len(seg_list)
        nosp   = sum(s.no_speech_prob for s in seg_list) / len(seg_list)
        if avg_lp < MIN_AVGLOGPROB:
            rejects.append((vid, f"lowconf_lp{avg_lp:.2f}", text)); os.remove(dst); continue
        if nosp > MAX_NOSPEECH:
            rejects.append((vid, f"nospeech_{nosp:.2f}", text)); os.remove(dst); continue

        kept.append((vid, text))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(ids)}  kept={len(kept)} rej={len(rejects)}")

    # ---- write LJSpeech metadata (id | text | text) ----
    def write_meta(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
            for vid, text in rows:
                w.writerow([vid, text, text])

    random.seed(SEED)
    random.shuffle(kept)
    n_val = max(1, int(len(kept) * VAL_FRACTION))
    val, train = kept[:n_val], kept[n_val:]
    # restore sorted order within each split for readability
    train.sort(); val.sort(); kept.sort()

    write_meta(os.path.join(OUT_DIR, "metadata.csv"), kept)
    write_meta(os.path.join(OUT_DIR, "metadata_train.csv"), train)
    write_meta(os.path.join(OUT_DIR, "metadata_val.csv"), val)
    with open(os.path.join(OUT_DIR, "rejects.csv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("voice_id", "reason", "text")] + rejects)

    print(f"\nDONE. kept={len(kept)}  train={len(train)}  val={len(val)}  rejected={len(rejects)}")
    print(f"dataset -> {OUT_DIR}")
    print("next: zip /kaggle/working/minato_ljspeech and feed it to 03_train_vits.py")

if __name__ == "__main__":
    main()
