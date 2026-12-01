"""
03_train_vits.py   (SUPERSEDED — use minato_step3_train.ipynb)

The notebook version now handles everything this script did, plus: wall-clock
time-boxing (fits inside Kaggle's ~9 h session as an unattended Save & Run All
commit), automatic resume from a previous version's output, warm start from the
LJSpeech English VITS, and DDP on T4 x2. Kept only as a plain-script reference.

Train a single-speaker Japanese VITS on the Minato LJSpeech dataset built by
02_transcribe_and_build.py. Uses Coqui TTS (the maintained `coqui-tts` fork).

Kaggle setup:
  - Accelerator: GPU T4 x1, Internet: ON
  - The dataset dir from step 2 lives at /kaggle/working/minato_ljspeech
    (or attach it as a dataset if you split steps across notebooks).

Install:
  !pip -q install coqui-tts cutlet unidic-lite
  # cutlet+unidic-lite = openjtalk-free JP g2p/romanisation that Coqui's
  # `japanese_phonemizer` (via `ja` phonemes) needs. fugashi pulls in with cutlet.

Run:
  !python 03_train_vits.py

Kaggle caps a session at ~9h/12h, so checkpoints land in OUT_PATH and you RESUME
across sessions with:
  !python 03_train_vits.py --continue_path /kaggle/working/vits_minato/<run-name>
(Coqui auto-detects the latest checkpoint in that folder.)

Outputs: /kaggle/working/vits_minato/<run>/best_model.pth + config.json
Download both, plus the speakers/phoneme cache, to serve with Coqui TTS.api.
"""
import os
from trainer import Trainer, TrainerArgs
from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits, VitsAudioConfig
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

DATA_PATH = "/kaggle/working/minato_ljspeech"
OUT_PATH  = "/kaggle/working/vits_minato"

def main():
    os.makedirs(OUT_PATH, exist_ok=True)

    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        meta_file_train="metadata_train.csv",
        meta_file_val="metadata_val.csv",
        path=DATA_PATH,
        language="ja",
    )

    audio_config = VitsAudioConfig(
        sample_rate=22050, win_length=1024, hop_length=256,
        num_mels=80, mel_fmin=0, mel_fmax=None,
    )

    config = VitsConfig(
        audio=audio_config,
        run_name="vits_minato_ja",
        batch_size=16,            # fits T4 16GB at 22.05k; drop to 12 if OOM
        eval_batch_size=8,
        batch_group_size=5,
        num_loader_workers=2,
        num_eval_loader_workers=2,
        run_eval=True,
        test_delay_epochs=-1,
        epochs=1000,
        use_phonemes=True,
        phonemizer="ja_jp_phonemizer",
        phoneme_language="ja",
        phoneme_cache_path=os.path.join(OUT_PATH, "phoneme_cache"),
        compute_input_seq_cache=True,
        print_step=50,
        save_step=1000,           # checkpoint every 1000 steps (Kaggle 9h cap)
        save_n_checkpoints=2,
        save_best_after=2000,
        print_eval=False,
        mixed_precision=True,     # fp16 -> bigger batch, faster on T4
        max_audio_len=22050 * 12, # 12s cap, matches the length filter in step 2
        output_path=OUT_PATH,
        datasets=[dataset_config],
        test_sentences=[
            "おはよう。今日もよろしくね。",
            "もう、しょうがないなあ。",
            "ご飯できたよ。早く来て。",
        ],
        # single speaker -> no speaker embedding / d-vectors
        use_speaker_embedding=False,
    )

    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    train_samples, eval_samples = load_tts_samples(
        dataset_config,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )

    model = Vits(config, ap, tokenizer, speaker_manager=None)

    trainer = Trainer(
        TrainerArgs(),               # pass --continue_path on the CLI to resume
        config, OUT_PATH,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()

if __name__ == "__main__":
    main()
