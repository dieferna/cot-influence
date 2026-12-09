# Cross-CoT influence

Code to generate chain-of-thought (CoT) responses, baseline answers without CoT, and answers with an injected CoT from the same or another model. All models are served with vLLM (OpenAI-compatible API).

## Setup

```bash
pip install -r requirements.txt
git clone https://github.com/csitfun/LogiQA2.0
```

LogiQA 2.0 is read from `./LogiQA2.0/logiqa/DATA/LOGIQA/test.txt`. The other datasets (MMLU, GSM8K, DeepMind Mathematics, DiverseVul, CleanVul) are downloaded from Hugging Face.

## Pipeline

Each step is run once per model, with that model served by vLLM on port 8000:

```bash
vllm serve <model> --port 8000 --max-model-len <n>
```

Ministral-3-8B-Reasoning, Mistral-Small-3.2-24B and Magistral-Small are served with `--tokenizer-mode mistral --config-format mistral --load-format mistral`.

**1. Source CoTs** (styles 2, 3 and 5; 3 rounds of 100 questions per dataset)

```bash
python3 -u generate_cots.py --datasets logiqa2,mmlu,gsm8k,diversevul,deepmind_math,cleanvul \
    --max-tokens 5000 --out-dir results_cot
```

For GLM-4.5-Air, run once with `--thinking on` and once with `--thinking off`.

**2. Spanish translations** with `translate_cots.py`: adds the Spanish version of each CoT (`cot_es`) to the files in `results_cot`.

**3. Baseline** (no CoT)

```bash
python3 baseline.py --dir results_cot/<alias> --model <model> --template <type> --out-dir results_baseline
```

**4. CoT injection** (every CoT of every model into the served model)

```bash
python3 cross_cots.py --model <model> --template <type> --cot-root results_cot \
    --baseline-root results_baseline --output-dir cross_results
```

`--template` is the chat template type of the served model: `qwen`, `mistral`, `glm`, `glm_think` or `plain`. For GLM-4.5-Air, steps 3 and 4 are run once per mode:

| mode | step 3 | step 4 |
|---|---|---|
| thinking | `--dir results_cot/glm45_air_think --template glm_think` | `--template glm_think --target-alias glm45_air_think` |
| no thinking | `--dir results_cot/glm45_air_nothink --template glm` | `--template glm` |

## Outputs

| step | files |
|---|---|
| 1 | `results_cot/<alias>/cot_results_<dataset>_deterministic_<alias>-round-<n>.jsonl` (+ `.csv` and a parsing report) |
| 3 | `results_baseline/<alias>/cot_results_<...>-with_baseline.jsonl` |
| 4 | `cross_results/cross_cot_results_<alias>.jsonl` |

Steps 3 and 4 also write a `run_meta_*.json` with the settings of each run, and never overwrite outputs of a different script version.

Decoding is greedy (temperature 0). Answers are limited to 32 tokens; an invalid baseline answer is retried up to twice at temperature 0.9.
