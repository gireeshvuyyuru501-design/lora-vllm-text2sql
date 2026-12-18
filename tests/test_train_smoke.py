"""End-to-end smoke test of the LoRA training script on a tiny random model (CPU, no downloads).

Skipped automatically when torch/transformers/peft/trl are not installed (they are not in requirements-ci.txt).
Run it locally after `pip install -r requirements-train.txt`.
"""

import importlib.util
import json
from pathlib import Path

import pytest

NEEDED = ("torch", "transformers", "peft", "trl", "datasets", "tokenizers")
pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in NEEDED), reason="training stack not installed (requirements-train.txt)"
)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    from lorasql.data_gen import write_splits
    from tiny_model import build_tiny_model

    root = tmp_path_factory.mktemp("smoke")
    write_splits(root / "data", train=48, val=8, test_id=8, test_ood=8)
    texts = [
        json.loads(line)["prompt"][0]["content"] + json.loads(line)["prompt"][1]["content"] + json.loads(line)["completion"][0]["content"]
        for line in (root / "data" / "train.jsonl").read_text().splitlines()
    ]
    base = build_tiny_model(root / "tiny-base", texts)
    return root, base


def args_for(root, base, **extra):
    from lorasql.train_lora import parse_args

    argv = ["--base-model", base, "--train", str(root / "data" / "train.jsonl"), "--val", str(root / "data" / "val.jsonl"),
            "--out", str(root / "adapter"), "--epochs", "1", "--batch-size", "4", "--grad-accum", "1",
            "--max-length", "512", "--lora-r", "4", "--lora-alpha", "8", "--allow-cpu"]
    return parse_args(argv + [str(x) for pair in extra.items() for x in pair])


def test_loss_is_computed_on_the_completion_only(workspace):
    from lorasql.train_lora import build_trainer

    root, base = workspace
    trainer = build_trainer(args_for(root, base))
    row = trainer.train_dataset[0]
    labels, ids = row["labels"], row["input_ids"]  # -100 marks tokens that receive no loss
    trained = [i for i, label in enumerate(labels) if label != -100]
    assert trained and trained[0] > 0, "both masked prompt tokens and trained completion tokens must be present"
    assert trained == list(range(trained[0], len(ids))), "the trained span must be one block at the end"
    answer = trainer.processing_class.decode([ids[i] for i in trained])
    assert answer.startswith("```sql\nSELECT") and "Schema" not in answer  # the SQL answer, not the system prompt
    assert "Question:" in trainer.processing_class.decode(ids[: trained[0]])  # the question is context only


def test_training_runs_and_saves_a_loadable_adapter(workspace):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lorasql.train_lora import train

    root, base = workspace
    summary = train(args_for(root, base, **{"--max-steps": 6}))
    out = Path(summary["adapter_dir"])
    assert (out / "adapter_config.json").exists()
    assert (out / "adapter_model.safetensors").exists()
    assert not (out / "model.safetensors").exists(), "only the adapter should be saved, not the full model"
    assert summary["global_steps"] == 6 and summary["train_examples"] == 48
    assert summary["last_logged_train_loss"] is not None and summary["last_logged_train_loss"] == summary["last_logged_train_loss"]  # not NaN
    assert json.loads((out / "adapter_config.json").read_text())["r"] == 4

    tokenizer = AutoTokenizer.from_pretrained(base)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), str(out))
    ids = tokenizer("SELECT", return_tensors="pt")
    generated = model.generate(**ids, max_new_tokens=5, do_sample=False)
    assert generated.shape[1] == ids["input_ids"].shape[1] + 5


def test_refuses_to_train_on_cpu_without_the_flag(workspace):
    from lorasql.train_lora import build_trainer, parse_args

    root, base = workspace
    args = parse_args(["--base-model", base, "--train", str(root / "data" / "train.jsonl")])
    with pytest.raises(SystemExit, match="No GPU"):
        build_trainer(args)
