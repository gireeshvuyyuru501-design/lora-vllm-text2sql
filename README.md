# LoRA fine-tuned Text-to-SQL, served with vLLM

Fine-tune a small open model (Qwen2.5-0.5B-Instruct by default) with LoRA to write read-only SQL for one fixed schema, serve the base model and the adapter side by side with vLLM, and compare them on accuracy and speed.

The point of the project is the measurement loop, not a leaderboard number: the same questions, the same SQL sandbox and the same prompt are used for training, evaluation and serving, so the base-versus-adapter comparison is fair.

## Status (read this first)

| Part | State |
| --- | --- |
| Synthetic data generator, SQL sandbox, evaluator, prompt, client, eval and benchmark scripts | Written and unit-tested offline (CPU) |
| Local CPU tests and generated data | 54 tests passed; generated train 1000, val 100, test_id 150 and test_ood 100 |
| LoRA training script | Verified with a tiny random model on CPU (6 steps, adapter saved and reloadable, loss masked to the answer). **Not run on a GPU with the real base model.** |
| vLLM serving script and the Colab notebook | Written from the vLLM LoRA docs. **Not run** (no GPU where this was built). The notebook is checked for valid format and for references to real scripts and flags, nothing more. |
| Accuracy and speed numbers | **None yet.** The tables below are empty until you run the notebook. |

Do not describe this project as "fine-tuned and served" anywhere until the checklist at the bottom is ticked from a real run.

## What it does

```
data_gen  ->  train_lora  ->  outputs/sql-lora (adapter only)
                                   |
        vllm serve BASE --enable-lora --lora-modules sql-lora=outputs/sql-lora
                                   |
   eval_model (base vs sql-lora)      benchmark (base vs sql-lora, same server)
        DuckDB execution accuracy        latency p50/p95, requests/s, tokens/s
```

- **Schema:** two views, `V_ORDERS` and `V_CUSTOMERS` (same shape as the Snowflake project in this bundle).
- **Data:** templated questions with gold SQL, generated from a seed. Splits: `train` (1000), `val` (100), `test_id` (150), `test_ood` (100).
- **Scoring:** execution accuracy. The predicted SQL and the gold SQL both run in a locked DuckDB sandbox and their result sets are compared. Column names are ignored. Row order only matters if the gold query has `ORDER BY`. Anything that is not a single `SELECT` scores as invalid.
- **Refusals:** some questions have no answer in the schema. The gold answer is `SELECT 'UNANSWERABLE' AS reason`, and the model is scored on producing it.

## Limits you should know about

- The data is **synthetic and templated**. A model that scores well here has learned these question patterns on this schema. That is not evidence it can write SQL for a real database.
- `test_id` uses question families seen in training (new wording and values), so a high score there shows the pattern was learned. `test_ood` uses three families that never appear in training (`top_n_customers`, `having_threshold`, `percent_share`), so it is the better hint of generalisation, and it will probably be much lower. Report both.
- A 0.5B model is small on purpose so it trains on a free GPU. Bigger bases will do better and cost more.
- Throughput numbers depend on the GPU and the settings. Always report the hardware beside them.
- The sandbox blocks file and config access, but it is a test harness, not a security boundary for untrusted users.

## Run it

### Tests (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt
pip install -e . --no-deps
pytest -q --ignore=tests/test_train_smoke.py
```

Optional training smoke test (needs the training stack, runs a tiny random model on CPU, no downloads):

```bash
pip install -r requirements-train.txt
pytest -q tests/test_train_smoke.py
```

### Full pipeline on a GPU (Colab T4 is enough)

Open `notebooks/train_and_serve_colab.ipynb`, choose a GPU runtime and run it top to bottom. Or by hand:

```bash
pip install -r requirements-train.txt
pip install -e .
python -m lorasql.data_gen --out data
python -m lorasql.train_lora --train data/train.jsonl --val data/val.jsonl --out outputs/sql-lora

pip install vllm                       # ideally in a separate environment
export VLLM_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(16))')"
DTYPE=half bash scripts/serve_vllm.sh  # DTYPE=half on a T4; leave unset on GPUs with bfloat16

# in another shell, with the same VLLM_API_KEY exported
BASE=Qwen/Qwen2.5-0.5B-Instruct
for model in $BASE sql-lora; do
  for split in test_id test_ood; do
    python -m lorasql.eval_model --model $model --split data/$split.jsonl --out results/$model-$split.json
  done
done
python -m lorasql.benchmark --models $BASE sql-lora --concurrency 1 8 --hardware "your GPU name"
```

How the adapter is served: vLLM loads the base weights once and the adapter on top (`--enable-lora --lora-modules sql-lora=<dir>`). A request that names `sql-lora` in the `model` field uses the adapter; a request that names the base model id uses the base weights. That is why base and adapter can be compared on one server. `--max-lora-rank` must be at least the adapter rank (16 here).

## Results (fill in from your own run)

Accuracy (execution accuracy, valid-SQL rate):

| Model | test_id | test_ood |
| --- | --- | --- |
| Base | _not run_ | _not run_ |
| Base + LoRA | _not run_ | _not run_ |

Speed (same server, hardware: _not run_):

| Model | Concurrency | req/s | output tok/s | p50 s | p95 s |
| --- | --- | --- | --- | --- | --- |
| Base | 1 / 8 | _not run_ | _not run_ | _not run_ | _not run_ |
| Base + LoRA | 1 / 8 | _not run_ | _not run_ | _not run_ | _not run_ |

## Layout

```
src/lorasql/
  schema.py prompt.py      the schema text and the one prompt used everywhere
  data_gen.py              seeded question + gold SQL generator, writes the four splits
  seed_db.py evaluate.py   locked DuckDB sandbox and execution-accuracy scoring
  train_lora.py            TRL SFTTrainer + PEFT LoRA, loss on the answer only
  llm_client.py            OpenAI-compatible client (what vLLM exposes)
  eval_model.py            score a served model on a split
  benchmark.py             latency / throughput under concurrent load
scripts/serve_vllm.sh      vllm serve with the adapter attached
notebooks/                 Colab notebook running the whole pipeline
tests/                     unit tests, plus a fake OpenAI-compatible server for the eval and benchmark paths
docs/SCREENSHOTS.md        the screenshots to capture from a real run
```

## Checklist (tick only from a real run)

- [x] `pytest` passes on my machine (54 passed)
- [ ] Training finished on a GPU (screenshot 03)
- [ ] vLLM served base and `sql-lora` (screenshot 04)
- [ ] Base vs LoRA accuracy measured on `test_id` and `test_ood` (screenshot 05)
- [ ] Benchmark run with the hardware named (screenshot 06)
- [ ] Results tables above filled with the real numbers
- [ ] CI is green on GitHub

Screenshots in docs/screenshots are rendered from run logs, not captured screenshots.

License: MIT
