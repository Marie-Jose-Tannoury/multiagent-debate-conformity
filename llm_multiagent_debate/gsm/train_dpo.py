"""DPO fine-tuning with LoRA against harmful conformity.

Usage (venv_vllm with trl/peft installed by setup_train.sh, on a GPU node):
  python train_dpo.py --data runs/Qwen2.5-3B-Instruct/dpo \
      --output adapters/qwen3b-dpo

Trains LoRA adapters on Qwen2.5-3B-Instruct with TRL's DPOTrainer. With LoRA,
the reference model is the same base model with the adapters switched off,
so no second copy is loaded and it fits on one 24 GB RTX 3090.
"""
import argparse
import inspect

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def make_config(**kwargs):
    """DPOConfig with only the options this TRL version accepts."""
    accepted = inspect.signature(DPOConfig.__init__).parameters
    skipped = sorted(k for k in kwargs if k not in accepted)
    if skipped:
        print("DPOConfig: not supported by this TRL version, skipped:", skipped)
    return DPOConfig(**{k: v for k, v in kwargs.items() if k in accepted})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--data", required=True, help="folder with train.jsonl / eval.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--max_length", type=int, default=3072)
    p.add_argument("--grad_accum", type=int, default=16)
    args = p.parse_args()

    data = load_dataset("json", data_files={
        "train": f"{args.data}/train.jsonl", "eval": f"{args.data}/eval.jsonl"})
    keep = ["prompt", "chosen", "rejected"]
    data = data.remove_columns([c for c in data["train"].column_names if c not in keep])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)

    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")

    config = make_config(
        output_dir=args.output,
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=args.max_length,
        max_prompt_length=args.max_length - 1024,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to="none",
    )

    trainer_kwargs = dict(model=model, args=config, train_dataset=data["train"],
                          eval_dataset=data["eval"], peft_config=peft_config)
    # Newer TRL names the tokenizer argument processing_class.
    if "processing_class" in inspect.signature(DPOTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output)  # saves the LoRA adapter only (small)
    tokenizer.save_pretrained(args.output)
    print("Final eval:", trainer.evaluate())
    print(f"Adapter saved to {args.output}")


if __name__ == "__main__":
    main()
