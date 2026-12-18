# Screenshots to capture

Save PNGs in `docs/screenshots/` with exactly these names, from a real run on your machine or Colab. Do not edit them.

| File | What it shows |
| --- | --- |
| `01-tests-passing.png` | `pytest -q --ignore=tests/test_train_smoke.py` finishing with all tests passed |
| `02-data-generated.png` | `python -m lorasql.data_gen --out data` output with the split sizes |
| `03-training-loss.png` | the training log (or the `training_summary.json` contents) with the final loss and the GPU name from `nvidia-smi` |
| `04-vllm-models.png` | the vLLM log or `GET /v1/models` showing the base model and `sql-lora` |
| `05-eval-base-vs-lora.png` | the four `eval_model` reports (base and LoRA on `test_id` and `test_ood`) |
| `06-benchmark.png` | the `benchmark` table with the hardware named |

Never show your API key in a screenshot. Crop it out or use a throwaway key.
