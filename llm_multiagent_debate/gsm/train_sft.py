"""SFT control for the DPO experiment: same data, same LoRA, chosen answers only.

Usage (venv_vllm with trl/peft, on a GPU node):
  python train_sft.py --data runs/Qwen2.5-1.5B-Instruct/dpo --output adapters/qwen1.5b-sft

DPO learns from pairs (chosen vs rejected). This control trains on the chosen
answers alone, as ordinary supervised fine-tuning, with the loss on the
answer only. If SFT improves accuracy as much as DPO but does not reduce
conformity, the conformity reduction comes from learning what NOT to do
(the rejected answers), i.e. from DPO itself.
"""
import argparse
import inspect

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def make_config(**kwargs):
    """SFTConfig with only the options this TRL version accepts."""
    accepted = inspect.signature(SFTConfig.__init__).parameters
    skipped = sorted(k for k in kwargs if k not in accepted)
    if skipped:
        print("SFTConfig: not supported by this TRL version, skipped:", skipped)
    return SFTConfig(**{k: v for k, v in kwargs.items() if k in accepted})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data", required=True, help="folder with the DPO train.jsonl / eval.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--max_length", type=int, default=3072)
    p.add_argument("--grad_accum", type=int, default=16)
    args = p.parse_args()

    # Same pairs as DPO, keeping only the chosen answer, in TRL's
    # conversational prompt-completion format (loss on the completion only).
    data = load_dataset("json", data_files={
        "train": f"{args.data}/train.jsonl", "eval": f"{args.data}/eval.jsonl"})
    data = data.map(lambda ex: {"prompt": ex["prompt"], "completion": ex["chosen"]},
                    remove_columns=data["train"].column_names)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM")

    config = make_config(
        output_dir=args.output,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=args.max_length,
        completion_only_loss=True,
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
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print("Final eval:", trainer.evaluate())
    print(f"Adapter saved to {args.output}")


if __name__ == "__main__":
    main()
