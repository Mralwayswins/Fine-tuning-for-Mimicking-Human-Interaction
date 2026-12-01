# Fine-Tuning for Mimicking Human Interaction

[![CI](https://github.com/Mralwayswins/Fine-tuning-for-Mimicking-Human-Interaction/actions/workflows/ci.yml/badge.svg)](https://github.com/Mralwayswins/Fine-tuning-for-Mimicking-Human-Interaction/actions/workflows/ci.yml)

End-to-end Python pipeline for persona-consistent conversational AI: dataset conversion, 4-bit QLoRA fine-tuning across Llama-2 and Llama-3 models, dual-collection RAG with prompt-cache-friendly streaming inference, and a Japanese VITS speech synthesis pipeline.

## Architecture

```text
[1. Data Prep]     Legacy [INST]/<<SYS>> CSV  -->  data_prep/convert_to_jsonl.py  -->  ChatML JSONL
                                                                                           |
[2. Fine-Tuning]   training/train_qlora_peft.py (4-bit NF4 + PEFT, 8 GB VRAM)              v
                   training/train_qlora_unsloth.py / notebooks/ (Llama-2 7B -> Llama-3 8B) --> GGUF / Ollama
                                                                                           |
[3. RAG Agent]     agent/build_db.py (CPU all-MiniLM-L6-v2 -> ChromaDB, route-tagged)      v
                   agent/agent_chat.py (lore + episodic memory + zero-duplication streaming fallback)
                                                                                           |
[4. Speech / TTS]  tts/00_audit_voice.py -> 02_transcribe_and_build.py (Whisper large-v3) -> 03_train_vits.py
```

## Key Engineering Highlights

- **Resource-constrained QLoRA training**: Supports both Unsloth (`adamw_8bit` + GGUF `Q4_K_M` export) and standard `transformers` + `peft` (`bitsandbytes` 4-bit NF4 double quantization + `paged_adamw_8bit`) to fit within an 8 GB VRAM local GPU (RTX 4060) or free Kaggle/Colab T4 GPUs.
- **Prompt-cache-stable RAG assembly** (`agent/prompts.py`): Separates the byte-identical static system prefix (`SHELL` + retrieved lore/memory) from volatile per-turn context (`location` / `time_of_day`), preserving provider-side prefix caching across turns.
- **Dual ChromaDB stores on CPU** (`agent/build_db.py`, `agent/agent_chat.py`): Indexes route-tagged background lore and persistent episodic chat history using CPU-pinned `all-MiniLM-L6-v2` embeddings so GPU VRAM stays reserved for generation.
- **Zero-duplication streaming fallback** (`agent/agent_chat.py`, `agent/llm_config.py`): Calls any OpenAI-compatible `/v1/chat/completions` endpoint with automatic local server probing (Ollama, LM Studio, llama.cpp, vLLM). Retries on fallback only if zero chunks have been emitted, preventing duplicated partial output.
- **Speech corpus auditing & VITS pipeline** (`tts/`): Includes a zero-dependency pure-Python Ogg Vorbis header/granule duration parser and SHA-256 deduplicator (`00_audit_voice.py`), ffmpeg silence trimming + EBU R128 (`-23 LUFS`) loudness normalization, Whisper `large-v3` confidence gating, and Coqui VITS training.

## Repository Structure

```text
data_prep/
  convert_to_jsonl.py                 Legacy Llama-2 CSV to ChatML JSONL converter
training/
  train_qlora_peft.py                 4-bit NF4 + PEFT QLoRA script (8 GB VRAM baseline)
  train_qlora_unsloth.py              Unsloth QLoRA + GGUF Q4_K_M export script
  Modelfile                           Ollama serving template (Llama-3.1-8B + LoRA adapter)
  notebooks/
    llama2_7b_qlora_baseline.ipynb    Cleaned Llama-2-7B QLoRA baseline notebook
    llama3_8b_unsloth_qlora.ipynb     Llama-3.1-8B 3-epoch (r=32, 90/10 eval split) notebook
agent/
  agent_chat.py                       Interactive RAG chat loop & streaming ChatEngine
  build_db.py                         CPU ChromaDB lore indexer with route metadata
  llm_config.py                       Environment-driven provider & fallback configuration
  prompts.py                          Static/volatile prompt builder & provider contracts
  stub_server.py                      Local OpenAI-compatible SSE mock server
  smoke_test.py                       Offline verification suite (no API key or GPU needed)
tts/
  00_audit_voice.py                   Pure-Python Ogg duration & SHA-256 duplicate auditor
  01_package_dataset.py               Speech archive packager for cloud GPU runs
  02_transcribe_and_build.py          ffmpeg cleanup + Whisper large-v3 LJSpeech builder
  03_train_vits.py                    Single-speaker Japanese VITS training script (Coqui TTS)
  04_speak.py                         CPU inference helper for trained VITS weights
tests/
  test_pipelines.py                   Unit tests for data prep, Ogg parser, and stub helpers
```

## Quick Start & Offline Verification

### 1. Run Offline Tests (No GPU or API Key Required)

```bash
pip install langchain-openai python-dotenv
python agent/smoke_test.py
python -m unittest discover -s tests -v
```

### 2. Test End-to-End Against the Local Mock SSE Server

```bash
# Install agent dependencies and build sample lore DB
pip install -r requirements.txt
python agent/build_db.py

# Terminal 1: start local mock OpenAI-compatible server
python agent/stub_server.py --port 8231

# Terminal 2: run the agent against the mock endpoint
export MINATO_BASE_URL=http://127.0.0.1:8231/v1
export MINATO_API_KEY=test-key
export MINATO_MODEL=stub-model
export MINATO_FALLBACK=off
python agent/agent_chat.py --show-config
```

### 3. Training Pipeline

Datasets and trained weights are excluded from version control. Place your ChatML JSONL file at `data/chat_data.jsonl` (or convert a legacy CSV with `data_prep/convert_to_jsonl.py`), then run:

```bash
# Standard Transformers + PEFT 4-bit NF4 QLoRA
python training/train_qlora_peft.py --dataset data/chat_data.jsonl --output-dir outputs/peft_run

# Or Unsloth QLoRA with GGUF export
python training/train_qlora_unsloth.py --dataset data/chat_data.jsonl --gguf-dir outputs/gguf_export
```

## Note on Data & Weights

Raw dialogue scripts, voice audio clips, Chroma vector stores, and binary weights (`.gguf`, `.safetensors`, `.pth`) are intentionally excluded via `.gitignore` to keep the repository lightweight and free of third-party copyrighted assets.

## License

MIT — see [LICENSE](LICENSE).
