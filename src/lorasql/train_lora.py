"""LoRA fine-tuning with TRL's SFTTrainer on prompt/completion data. The loss is computed on the SQL answer only.

    python -m lorasql.train_lora --train data/train.jsonl --val data/val.jsonl --out outputs/sql-lora

Needs a GPU for the default 0.5B base model (Colab T4 is enough). Only the adapter is saved (tens of MB), which is
what vLLM loads next to the base model. Written against transformers 5.x, TRL 1.x and PEFT 0.2x.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=DEFAULT_BASE, help="Hugging Face model id or a local directory")
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--val", default="data/val.jsonl")
    p.add_argument("--out", default="outputs/sql-lora")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when positive (useful for smoke tests)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--allow-cpu", action="store_true", help="train without a GPU (very slow for real models)")
    return p.parse_args(argv)


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_precision() -> dict:
    """bf16 where the GPU supports it; otherwise fp32 weights with fp16 autocast (T4); fp32 on CPU."""
    import torch

    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return {"dtype": torch.bfloat16, "bf16": True, "fp16": False, "device": "cuda"}
        return {"dtype": torch.float32, "bf16": False, "fp16": True, "device": "cuda"}
    return {"dtype": torch.float32, "bf16": False, "fp16": False, "device": "cpu"}


def build_trainer(args: argparse.Namespace):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    precision = pick_precision()
    if precision["device"] == "cpu" and not args.allow_cpu:
        raise SystemExit("No GPU found. Use a Colab GPU runtime (see notebooks/) or pass --allow-cpu for a tiny model.")

    def to_dataset(path: str | Path) -> Dataset:
        return Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in load_jsonl(path)])

    train_ds = to_dataset(args.train)
    val_ds = to_dataset(args.val) if args.val and Path(args.val).exists() else None

    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # a float below 1 is a fraction of total steps
        logging_steps=5,
        eval_strategy="epoch" if val_ds is not None and args.max_steps <= 0 else "no",
        save_strategy="no",  # the final adapter is saved explicitly below
        seed=args.seed,
        bf16=precision["bf16"],
        fp16=precision["fp16"],
        use_cpu=precision["device"] == "cpu",
        report_to="none",
        max_length=args.max_length,
        completion_only_loss=True,
        model_init_kwargs={"dtype": precision["dtype"]},
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    return SFTTrainer(model=args.base_model, args=config, train_dataset=train_ds, eval_dataset=val_ds, peft_config=peft_config)


def train(args: argparse.Namespace) -> dict:
    import peft
    import torch
    import transformers
    import trl

    started = time.time()
    trainer = build_trainer(args)
    trainer.train()
    out = Path(args.out)
    trainer.save_model(str(out))  # adapter weights and adapter_config.json only

    history = trainer.state.log_history
    train_losses = [h["loss"] for h in history if "loss" in h]
    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    summary = {
        "base_model": args.base_model,
        "adapter_dir": str(out),
        "train_examples": len(trainer.train_dataset),
        "eval_examples": len(trainer.eval_dataset) if trainer.eval_dataset is not None else 0,
        "first_logged_train_loss": train_losses[0] if train_losses else None,
        "last_logged_train_loss": train_losses[-1] if train_losses else None,
        "eval_losses": eval_losses,
        "global_steps": trainer.state.global_step,
        "seconds": round(time.time() - started, 1),
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("train", "val", "out")},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "trl": trl.__version__},
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(train(parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
