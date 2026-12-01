"""4-bit QLoRA fine-tuning with Unsloth + GGUF (Q4_K_M) export.

Designed for consumer 8 GB VRAM GPUs (batch size 1, gradient accumulation 4,
adamw_8bit optimizer, Unsloth gradient checkpointing).

Usage:
    python training/train_qlora_unsloth.py \
        --dataset data/chat_data.jsonl \
        --output-dir outputs/unsloth_run \
        --gguf-dir outputs/gguf_export
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune a 4-bit Llama instruct model with Unsloth.")
    ap.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct-bnb-4bit")
    ap.add_argument("--dataset", type=Path, default=Path("data/chat_data.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/unsloth_run"))
    ap.add_argument("--gguf-dir", type=Path, default=Path("outputs/gguf_export"))
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--quant-method", default="q4_k_m")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    def formatting_prompts_func(examples):
        texts = [
            tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            for msg in examples["messages"]
        ]
        return {"text": texts}

    dataset = dataset.map(formatting_prompts_func, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(args.output_dir),
        ),
    )

    trainer.train()
    args.gguf_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(str(args.gguf_dir), tokenizer, quantization_method=args.quant_method)
    print(f"Training and GGUF export complete: {args.gguf_dir}")


if __name__ == "__main__":
    main()
