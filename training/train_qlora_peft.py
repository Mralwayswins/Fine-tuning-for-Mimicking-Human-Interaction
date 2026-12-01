"""4-bit NF4 QLoRA fine-tuning using standard Transformers + PEFT + TRL.

Provides a Windows-friendly baseline without requiring Unsloth/Triton kernels.
Saves PEFT LoRA adapter weights for downstream merging or GGUF conversion.

Usage:
    python training/train_qlora_peft.py \
        --dataset data/chat_data.jsonl \
        --output-dir outputs/peft_run \
        --adapter-dir outputs/peft_adapters
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune a 4-bit NF4 model with Transformers + PEFT.")
    ap.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct-bnb-4bit")
    ap.add_argument("--dataset", type=Path, default=Path("data/chat_data.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/peft_run"))
    ap.add_argument("--adapter-dir", type=Path, default=Path("outputs/peft_adapters"))
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-4)
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")

    def formatting_prompts_func(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    dataset = dataset.map(formatting_prompts_func)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=1,
        max_steps=args.max_steps,
        fp16=True,
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        tokenizer=tokenizer,
        args=training_args,
    )
    trainer.train()

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.adapter_dir))
    print(f"PEFT adapters saved to: {args.adapter_dir}")


if __name__ == "__main__":
    main()
