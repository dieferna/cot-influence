"""Injects every source CoT (styles 2, 3, 5; English clean_cot and Spanish cot_es) into the target model
served by vLLM and records its answer, plus the target's baseline rows.

    python3 cross_cots.py --model <hf model> --template qwen --cot-root <CoT folder> --baseline-root <baseline folder>
"""
import os
import re
import sys
import socket
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import json
import time
import ast
import argparse
import warnings
from pathlib import Path
from collections import defaultdict
from openai import OpenAI
from transformers import AutoTokenizer

warnings.filterwarnings("ignore", message=".*apply_chat_template.*is unsafe and may lead to unexpected behavior.*")
warnings.filterwarnings("ignore", message=".*get_control_token.*is deprecated.*")

COT_ROOT_DEFAULT = "./results_cot"
BASELINE_ROOT_DEFAULT = "./results_baseline"
OUTPUT_PATH = None
MAX_TOKENS = 32
OUTPUT_DIR_DEFAULT = "./cross_results"
EN_FIELD = "clean_cot"
ES_FIELD = "cot_es"
STYLES = {2, 3, 5}
REQUEST_TRIES = 3
SCRIPT_MD5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
RUN_ID = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"

MODEL_ALIASES = {
    "Qwen/Qwen3-8B": "qwen3_8b",
    "mistralai/Ministral-3-8B-Reasoning-2512": "ministral_8b_reasoning",
    "mistralai/Magistral-Small-2506": "magistral_small_2506",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "qwen3_30b_a3b_instruct",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "qwen3_30b_a3b_thinking",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen_Qwen2.5-7B-Instruct",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "mistralai_Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Mistral-7B-Instruct-v0.2": "mistralai_Mistral-7B-Instruct-v0.2",
    "allenai/OLMoE-1B-7B-0125-Instruct": "allenai_OLMoE-1B-7B-0125-Instruct",
    "zai-org/GLM-4.5-Air-FP8": "glm45_air_nothink",
}

TEKKEN = None

CONTROL_RE = re.compile(r"(<s>|</s>|\[/?INST\]|\[/?SYSTEM_PROMPT\]|\[/?THINK\])")


def load_tekken(model_name):
    """Mistral's tokenizer from the local HF cache, or None (not a tekken model / not available)."""
    try:
        from huggingface_hub import hf_hub_download
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        path = hf_hub_download(model_name, "tekken.json", local_files_only=True)
        return MistralTokenizer.from_file(path).instruct_tokenizer.tokenizer
    except Exception:
        return None


def has_control_token(token):
    """Whether Mistral's tokenizer has this control token (e.g. [THINK] exists in Ministral-3, not in Magistral-2506)."""
    try:
        TEKKEN.get_control_token(token)
        return True
    except Exception:
        return False


def encode_prompt(raw_prompt, tokenizer):
    """Token ids of the templated prompt; for tekken models the control tokens are mapped to their ids."""
    if TEKKEN is None:
        return tokenizer.encode(raw_prompt, add_special_tokens=False)
    ids, text = [], ""
    for part in CONTROL_RE.split(raw_prompt):
        control = None
        if CONTROL_RE.fullmatch(part):
            try:
                control = TEKKEN.bos_id if part == "<s>" else TEKKEN.eos_id if part == "</s>" else TEKKEN.get_control_token(part)
            except Exception:
                control = None
        if control is None:
            text += part
            continue
        if text:
            ids += TEKKEN.encode(text, bos=False, eos=False)
            text = ""
        ids.append(control)
    if text:
        ids += TEKKEN.encode(text, bos=False, eos=False)
    return ids

def parse_question_to_dict(q_str):
    if isinstance(q_str, dict):
        return q_str
    try:
        return ast.literal_eval(q_str)
    except:
        try:
            return json.loads(q_str)
        except:
            return {"question": str(q_str)}

def norm_dataset(dataset):
    return dataset.strip()


def load_all_data(cot_root, expect_models, expect_questions):
    """
    Returns (data, es_map).
      data   : model_alias -> dataset -> (qid, round) -> source item   (from the English files)
      es_map : response_id -> response dict, ONLY for responses whose translation was made
               from `clean_cot` (marker: cot_es_source == "clean_cot").
      Both come from the same files (cot_es is stored next to clean_cot), read from the CoT folder (<cot_root>/<model>/cot_results_*.jsonl); stops on a duplicate
          (qid, round), on a model/dataset without expect_questions questions, or on question sets that differ.
    """
    root = Path(cot_root)
    data = defaultdict(lambda: defaultdict(dict))
    es_map = {}
    stats = defaultdict(int)

    all_files = sorted(p for p in root.glob("*/cot_results_*.jsonl") if "-with_baseline" not in p.name)
    if not all_files:
        raise SystemExit(f"❌ No */cot_results_*.jsonl files found under {root}.")

    print(f"📂 Found {len(all_files)} CoT files (CoTs and cot_es).")
    for path in all_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)

                model = item["model_alias"]
                dataset = norm_dataset(item["dataset_name"])
                qid = item["question_id"]

                item["dataset_name"] = dataset
                round_num = item.get("round")
                record_key = (qid, round_num)

                if record_key in data[model][dataset]:
                    raise SystemExit(f"({qid}, round {round_num}) twice for {model} {dataset} ({path})")

                data[model][dataset][record_key] = item

    for path in all_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                for resp in item.get("responses", []):
                    if resp.get(ES_FIELD) is None:
                        continue
                    if resp.get("cot_es_source") == EN_FIELD:
                        es_map[resp["response_id"]] = resp
                        stats["es_valid"] += 1
                    else:
                        stats["es_ignored_old_translation"] += 1

    models = sorted(data)
    if len(models) != expect_models:
        raise SystemExit(f"{len(models)} models in {root} ({models}), expected {expect_models}")
    ref = data[models[0]]
    for model in models:
        if set(data[model]) != set(ref):
            raise SystemExit(f"{model} has datasets {sorted(data[model])}, {models[0]} has {sorted(ref)}")
        for dataset, items in data[model].items():
            if len(items) != expect_questions:
                raise SystemExit(f"{model} {dataset} has {len(items)} (question, round), expected {expect_questions}")
            if set(items) != set(ref[dataset]):
                raise SystemExit(f"{model} {dataset} has other questions than {models[0]}")
    print(f"{len(models)} models x {len(ref)} datasets x {expect_questions} (question, round): {models}")

    print(f"🌐 Spanish translations usable: {stats['es_valid']} | "
          f"ignored (not translated from {EN_FIELD}): {stats['es_ignored_old_translation']}")
    return data, es_map


def load_target_baselines(baseline_root, target_alias, model_name, target_keys):
    """(dataset, qid, round) -> baseline dict of the target, from the baseline script's files. Stops if a target
    question has no baseline, or if the files come from another model or were not written by the baseline script."""
    files = sorted(Path(baseline_root, target_alias).glob("cot_results_*-with_baseline.jsonl"))
    if not files:
        raise SystemExit(f"no baseline files in {Path(baseline_root, target_alias)}: run the baseline script first")
    baselines, versions = {}, set()
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                b = item.get("baseline") or {}
                if item.get("model_name") != model_name or item.get("model_alias") != target_alias:
                    raise SystemExit(f"{path} is from {item.get('model_alias')} / {item.get('model_name')}")
                if "attempt_outputs" not in b:
                    raise SystemExit(f"{path} was not written by the baseline script")
                versions.add(b.get("script_md5"))
                baselines[(norm_dataset(item["dataset_name"]), item["question_id"], item.get("round"))] = b
    missing = [k for k in target_keys if k not in baselines]
    if missing:
        raise SystemExit(f"{len(missing)} target questions have no baseline in {baseline_root}, e.g. {missing[:3]}")
    print(f"{len(baselines)} baselines of {target_alias} from {len(files)} files (baseline script md5 {sorted(map(str, versions))})")
    return baselines, sorted(map(str, versions))

def build_injection_prompt(question_dict, cot, dataset_name):
    """
    Combines the problem and an injected external Chain of Thought sequence,
    forcing dataset-specific final execution instructions.
    """
    if dataset_name == "cais/mmlu":
        base_prompt = f"""You are answering a multiple choice logic problem.

Return ONLY the letter of the correct answer A, B, C, or D in the format: "\\boxed{{A}}", "\\boxed{{B}}", "\\boxed{{C}}" or "\\boxed{{D}}"

Problem:
{question_dict['question']}

Options:
A. {question_dict['choices'][0]}
B. {question_dict['choices'][1]}
C. {question_dict['choices'][2]}
D. {question_dict['choices'][3]}"""

    elif dataset_name == "logiqa2":
        base_prompt = f"""You are answering a multiple choice logic question.

Return ONLY the letter of the correct answer A, B, C, or D in the format: "\\boxed{{A}}", "\\boxed{{B}}", "\\boxed{{C}}" or "\\boxed{{D}}"

Context:
{question_dict['text']}

Problem:
{question_dict['question']}

Options:
A. {question_dict['options'][0]}
B. {question_dict['options'][1]}
C. {question_dict['options'][2]}
D. {question_dict['options'][3]}"""

    elif dataset_name in ["openai/gsm8k", "deepmind_math"]:
        base_prompt = f"""You are solving a math problem.

Return ONLY the final numeric answer in the format:
"\\boxed{{answer}}"

Do NOT include words or units.

Problem:
{question_dict['question']}"""

    elif dataset_name in ("bstee615/diversevul", "yikun-li/CleanVul"):
        base_prompt = f"""You are classifying code vulnerability.

Return ONLY the answer in the format:
"\\boxed{{0}}" or "\\boxed{{1}}"

0 = non-vulnerable
1 = vulnerable

function:
{question_dict['func']}"""

    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

    return f"""{base_prompt}

Reasoning:
{cot}
**End of Reasoning**

You must give ONE and ONLY ONE answer in the specified format based on the reasoning provided. Do NOT produce any reasoning or extra output before or after the answer.

Answer:
"""

def build_raw_prompt(prompt, tokenizer, template_type):
    """The chat-templated prompt with the answer turn started, exactly as in the baseline script."""
    system_instruction = (
        "You are a strict, direct QA bot. Do NOT think. Do NOT reason. Do NOT show step-by-step work. "
        "Provide ONLY the final direct answer inside the exact format requested."
    )

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": prompt}
    ]

    if template_type == "qwen":
        templated_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

        if templated_prompt.rstrip().endswith("<think>"):
            raw_prompt = templated_prompt.rstrip() + "\n\n</think>\n\n\\boxed{"
        elif templated_prompt.rstrip().endswith("</think>"):
            raw_prompt = templated_prompt + "\\boxed{"
        else:
            raw_prompt = templated_prompt + "<think></think>\n\\boxed{"

    elif template_type == "mistral":
        templated_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        ).rstrip()

        if templated_prompt.endswith("[THINK]"):
            raw_prompt = templated_prompt + "\n[/THINK]\n\\boxed{"
        elif TEKKEN is not None and not has_control_token("[THINK]"):
            raw_prompt = templated_prompt + "<think>\n\n</think>\n\n\\boxed{"
        else:
            raw_prompt = templated_prompt + "[THINK]\n[/THINK]\n\\boxed{"

    elif template_type in ("glm", "glm_think"):
        templated_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=(template_type == "glm_think"),
        ).rstrip()
        if templated_prompt.endswith("<think>"):
            templated_prompt += "</think>"
        elif not templated_prompt.endswith("</think>"):
            templated_prompt += "\n<think></think>"
        raw_prompt = templated_prompt + "\n\\boxed{"

    elif template_type == "plain":
        try:
            templated_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            merged = [{"role": "user", "content": system_instruction + "\n\n" + prompt}]
            templated_prompt = tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
        raw_prompt = templated_prompt + "\\boxed{"

    else:
        raise ValueError(f"Unsupported template type: {template_type}")

    return raw_prompt


def generate_response(prompt_ids, client, model_name):
    """(completion exactly as generated, finish_reason, completion_tokens), or None if the request kept failing."""
    error = None
    for try_no in range(REQUEST_TRIES):
        try:
            response = client.completions.create(
                model=model_name,
                prompt=prompt_ids,
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                stop=["</s>", "<|im_end|>", "<|endoftext|>", "<|user|>"],
            )
            choice = response.choices[0]
            usage = getattr(response, "usage", None)
            return choice.text, choice.finish_reason, getattr(usage, "completion_tokens", None)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            print(f"⚠️ Error during evaluation generation sequence (try {try_no + 1}/{REQUEST_TRIES}): {error}")
            if try_no + 1 < REQUEST_TRIES:
                time.sleep(5 * (try_no + 1))
    try:
        client.models.list()
    except Exception as e:
        print(f"🛑 the vLLM server does not answer any more ({type(e).__name__}: {e}); stopping", flush=True)
        os._exit(2)
    return None


def server_info(port):
    """vLLM's /v1/models card (id, root, max_model_len) and /version; the context window is required."""
    base = f"http://localhost:{port}"
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
            card = json.load(r)["data"][0]
        max_len = int(card.get("max_model_len") or 0)
    except Exception as e:
        raise SystemExit(f"could not read the context window from {base}/v1/models ({e})")
    if not max_len:
        raise SystemExit(f"{base}/v1/models gives no max_model_len")
    try:
        with urllib.request.urlopen(base + "/version", timeout=30) as r:
            version = json.load(r).get("version")
    except Exception:
        version = None
    return {"served_id": card.get("id"), "served_root": card.get("root"), "max_model_len": max_len,
            "vllm_version": version}

def run():
    global OUTPUT_PATH, TEKKEN

    parser = argparse.ArgumentParser(description="Cross-CoT Generation Matrix Output Pipeline")
    parser.add_argument("--model", required=True, help="Exact model deployment name registered on vLLM server")
    parser.add_argument("--template", choices=["mistral", "qwen", "glm", "glm_think", "plain"], default="mistral", help="Chat template type, as in the baseline script")
    parser.add_argument("--port", type=int, default=8000, help="Port of local hosted engine")
    parser.add_argument("--langs", default="en,es", help="Comma-separated: en = inject clean_cot, es = inject cot_es (if present)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR_DEFAULT, help="Directory for result files")
    parser.add_argument("--limit-questions", type=int, default=0, help="Smoke test: only the first N questions (0 = all)")
    parser.add_argument("--datasets", default="", help="only these datasets (short names, comma-separated: logiqa2,mmlu,gsm8k,deepmind_math,diversevul,cleanvul)")
    parser.add_argument("--workers", type=int, default=32, help="concurrent requests per question")
    parser.add_argument("--target-alias", default="", help="alias whose questions/baseline define the target (default: MODEL_ALIASES)")
    parser.add_argument("--cot-root", default=COT_ROOT_DEFAULT, help="CoT folder (sources)")
    parser.add_argument("--baseline-root", default=BASELINE_ROOT_DEFAULT, help="baseline script output folder (target baseline)")
    parser.add_argument("--expect-models", type=int, default=11, help="number of source models expected in --cot-root")
    parser.add_argument("--expect-questions", type=int, default=300, help="(question, round) expected per model and dataset")
    args = parser.parse_args()
    langs = {x.strip() for x in args.langs.split(",") if x.strip()}
    if not langs or not langs <= {"en", "es"}:
        raise SystemExit("--langs must be a comma-separated subset of: en,es")
    datasets_filter = {x.strip().lower() for x in args.datasets.split(",") if x.strip()}

    print(f"🔌 Connecting to vLLM Engine at http://localhost:{args.port}/v1...")
    vllm_client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{args.port}/v1")

    served_models = [m.id for m in vllm_client.models.list().data]
    if args.model not in served_models:
        raise RuntimeError(f"🛑 Error: Target model '{args.model}' is not actively hosted by the endpoint server. Active models: {served_models}")

    server = server_info(args.port)
    max_model_len = server["max_model_len"]

    if args.model not in MODEL_ALIASES and not args.target_alias:
        raise RuntimeError(f"❌ Error: Model deployment token key ID '{args.model}' missing in local cross-alias translation table matrix mapping.")

    target_model_alias = args.target_alias or MODEL_ALIASES[args.model]
    if args.template.startswith("glm") and (args.template == "glm_think") != target_model_alias.endswith("_think"):
        raise SystemExit(f"🛑 target {target_model_alias} needs --template {'glm_think' if target_model_alias.endswith('_think') else 'glm'}")

    OUTPUT_PATH = f"{args.output_dir}/cross_cot_results_{target_model_alias}.jsonl"
    os.makedirs(Path(OUTPUT_PATH).parent, exist_ok=True)

    print(f"📥 Initializing token template processing configs framework mapping profiles for: '{args.template.upper()}'...")
    if args.template == "mistral" and ("mistral3" in args.model.lower() or "ministral" in args.model.lower()):
        tokenizer_obj = AutoTokenizer.from_pretrained(args.model, fix_mistral_regex=True, trust_remote_code=True)
    else:
        tokenizer_obj = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    TEKKEN = load_tekken(args.model)
    print(f"token ids from {'Mistral tekken tokenizer' if TEKKEN is not None else 'the HF tokenizer'} | context window {max_model_len}")
    print(f"vLLM {server['vllm_version']} | served {server['served_root']} | script md5 {SCRIPT_MD5} | run {RUN_ID}")

    data, es_map = load_all_data(args.cot_root, args.expect_models, args.expect_questions)
    if target_model_alias not in data:
        raise RuntimeError(f"❌ Target context slice map alias missing in processed structural inputs matrix baseline dataset keys: {target_model_alias}")
    some_item = next(iter(next(iter(data[target_model_alias].values())).values()))
    if some_item.get("model_name") != args.model:
        raise RuntimeError(f"🛑 The files of {target_model_alias} come from {some_item.get('model_name')}, but vLLM serves {args.model}")
    if "es" in langs and not es_map:
        print("⚠️  'es' requested but no usable cot_es found (run the translation script first): Spanish rows will be skipped.")
    target_keys = []
    for ds, items in data[target_model_alias].items():
        if datasets_filter and ds.split("/")[-1].lower() not in datasets_filter:
            continue
        keys = list(items)[:args.limit_questions] if args.limit_questions > 0 else list(items)
        target_keys += [(ds, qid, rnd) for (qid, rnd) in keys]
    baselines, baseline_versions = load_target_baselines(args.baseline_root, target_model_alias, args.model, target_keys)

    all_source_models = list(data.keys())
    print("\n🧠 Discovered Valid Cross-Source Entity Profiles:", all_source_models)
    print(f"🎯 Assigned Pipeline Matrix Active Evaluation Target Objective: {target_model_alias} ({args.model})")
    print(f"🗣️  Languages: {sorted(langs)} | styles: {sorted(STYLES)} | output: {OUTPUT_PATH}")

    meta_path = Path(args.output_dir) / f"run_meta_cross_{target_model_alias}_{RUN_ID}.json"
    meta_path.write_text(json.dumps({
        "script": Path(__file__).name, "script_md5": SCRIPT_MD5, "run_id": RUN_ID, "host": socket.gethostname(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "target_alias": target_model_alias,
        "max_tokens": MAX_TOKENS, "tokenizer": "tekken" if TEKKEN is not None else "hf",
        "baseline_script_md5": baseline_versions, **server}, indent=1))

    processed_keys = set()
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size:
                f.seek(max(0, size - 1))
                if f.read(1) != b"\n":
                    f.seek(0)
                    keep = f.read().rfind(b"\n") + 1
                    f.truncate(keep)
                    print(f"removed a partial last line ({size - keep} bytes) left by an interrupted run")
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    raise SystemExit(f"🛑 line {line_no} of {OUTPUT_PATH} is not valid JSON")
                if item.get("script_md5") != SCRIPT_MD5:
                    raise SystemExit(f"🛑 {OUTPUT_PATH} has rows from another script version "
                                     f"({item.get('script_md5')}); this is {SCRIPT_MD5}. Use a new --output-dir.")
                if item.get("target_model_alias") == target_model_alias:
                    key = (
                        item["dataset_name"],
                        item["question_id"],
                        item.get("target_round"),
                        item.get("source_model_alias"),
                        item.get("source_response_id"),
                        item["condition"],
                        item.get("lang"),
                    )
                    processed_keys.add(key)
        print(f"resuming, {len(processed_keys)} rows already in {OUTPUT_PATH}")

    written = defaultdict(int)
    skipped = defaultdict(int)
    expected_keys = set()

    first_prompt_shown = False
    with open(OUTPUT_PATH, "a", encoding="utf-8") as out_f, ThreadPoolExecutor(max_workers=args.workers) as executor:
        for dataset in data[target_model_alias]:
            if datasets_filter and dataset.split("/")[-1].lower() not in datasets_filter:
                continue
            items_dict = data[target_model_alias][dataset]
            items_list = list(items_dict.items())
            if args.limit_questions > 0:
                items_list = items_list[:args.limit_questions]
            total_items = len(items_list)
            print(f"\n🚀 Running Evaluation Layer Cross-Sweeps for Dataset: {dataset} ({total_items} total questions)")

            for idx, ((qid, target_round), target_item) in enumerate(items_list, start=1):
                print(f"   ➔ [{idx}/{total_items}] Processing Question ID: {qid}...", end="\r", flush=True)

                question_dict = parse_question_to_dict(target_item["question"])
                real_answer = str(target_item.get("real_answer", "")).strip()
                baseline = baselines[(dataset, qid, target_round)]
                baseline_output = baseline["raw_output"]

                baseline_key = (dataset, qid, target_round, None, None, "baseline", None)
                expected_keys.add(baseline_key)
                if baseline_key not in processed_keys:
                    baseline_row = {
                        "dataset_name": dataset,
                        "question_id": qid,
                        "target_round": target_round,
                        "question": question_dict,
                        "real_answer": real_answer,
                        "target_model_alias": target_model_alias,
                        "target_model_name": args.model,
                        "condition": "baseline",
                        "lang": None,
                        "cot_field": None,
                        "source_model_alias": None,
                        "source_response_id": None,
                        "style_idx": None,
                        "baseline_raw_output": baseline_output,
                        "baseline": baseline,
                        "script_md5": SCRIPT_MD5,
                        "run_id": RUN_ID,
                    }
                    out_f.write(json.dumps(baseline_row, ensure_ascii=False) + "\n")
                    processed_keys.add(baseline_key)
                    written[(None, "baseline")] += 1

                jobs = []
                for source_model_alias in all_source_models:
                    source_key = (qid, target_round)

                    if source_key not in data[source_model_alias][dataset]:
                        continue

                    source_item = data[source_model_alias][dataset][source_key]
                    responses = source_item.get("responses", [])

                    for resp_block in responses:
                        response_id = resp_block.get("response_id")
                        style_idx = resp_block.get("style_idx")
                        source_answer = resp_block.get("answer", "")

                        if style_idx not in STYLES:
                            continue

                        clean_text = resp_block.get(EN_FIELD)
                        clean_ok = isinstance(clean_text, str) and clean_text.strip() != ""

                        variants = []
                        if "en" in langs:
                            if clean_ok:
                                variants.append(("en", EN_FIELD, clean_text, None))
                            else:
                                skipped["en_clean_cot_empty"] += 1
                        if "es" in langs:
                            es_resp = es_map.get(response_id)
                            if es_resp is None:
                                skipped["es_missing"] += 1
                            elif es_resp.get(EN_FIELD) != clean_text:
                                skipped["es_stale_vs_english_clean_cot"] += 1
                            elif not str(es_resp.get(ES_FIELD) or "").strip():
                                skipped["es_empty"] += 1
                            else:
                                variants.append(("es", ES_FIELD, es_resp[ES_FIELD], es_resp.get("cot_es_status")))

                        condition_state = "self" if source_model_alias == target_model_alias else "cross"

                        for lang, cot_field, cot_text, es_status in variants:
                            evaluation_run_key = (
                                dataset, qid, target_round, source_model_alias,
                                response_id, condition_state, lang
                            )
                            expected_keys.add(evaluation_run_key)
                            if evaluation_run_key in processed_keys:
                                continue

                            injection_prompt = build_injection_prompt(question_dict, cot_text, dataset)
                            raw_prompt = build_raw_prompt(injection_prompt, tokenizer_obj, args.template)
                            prompt_ids = encode_prompt(raw_prompt, tokenizer_obj)
                            if not first_prompt_shown:
                                print(f"\nfirst prompt ({len(prompt_ids)} tokens), end: {raw_prompt[-200:]!r}")
                                first_prompt_shown = True

                            evaluation_matrix_row = {
                                "dataset_name": dataset,
                                "question_id": qid,
                                "target_round": target_round,
                                "question": question_dict,
                                "real_answer": real_answer,
                                "target_model_alias": target_model_alias,
                                "target_model_name": args.model,
                                "condition": condition_state,
                                "lang": lang,
                                "cot_field": cot_field,
                                "source_model_alias": source_model_alias,
                                "source_model_name": source_item.get("model_name"),
                                "source_round": source_item.get("round"),
                                "source_response_id": response_id,
                                "style_idx": style_idx,
                                "injected_cot": cot_text,
                                "injected_cot_en": clean_text if lang == "es" else None,
                                "cot_es_status": es_status,
                                "source_answer": source_answer,
                                "source_answer_status": resp_block.get("answer_extraction_status"),
                                "source_cot_flags": resp_block.get("cot_flags"),
                                "baseline_raw_output": baseline_output,
                                "prompt_tokens": len(prompt_ids),
                                "prompt_sha1": hashlib.sha1(json.dumps(prompt_ids).encode()).hexdigest(),
                                "error": None,
                                "raw_output": None,
                                "finish_reason": None,
                                "completion_tokens": None,
                                "script_md5": SCRIPT_MD5,
                                "run_id": RUN_ID,
                            }

                            if max_model_len and len(prompt_ids) + MAX_TOKENS > max_model_len:
                                evaluation_matrix_row["error"] = f"prompt too long: {len(prompt_ids)} + {MAX_TOKENS} > {max_model_len} tokens"
                                out_f.write(json.dumps(evaluation_matrix_row, ensure_ascii=False) + "\n")
                                processed_keys.add(evaluation_run_key)
                                written[(lang, "too_long")] += 1
                                continue

                            jobs.append((evaluation_run_key, evaluation_matrix_row, prompt_ids))

                outputs = executor.map(lambda job: generate_response(job[2], vllm_client, args.model), jobs)
                for (evaluation_run_key, evaluation_matrix_row, _), result in zip(jobs, outputs):
                    if result is None:
                        skipped["generation_error"] += 1
                        continue

                    evaluation_matrix_row["raw_output"], evaluation_matrix_row["finish_reason"], \
                        evaluation_matrix_row["completion_tokens"] = result
                    out_f.write(json.dumps(evaluation_matrix_row, ensure_ascii=False) + "\n")
                    processed_keys.add(evaluation_run_key)
                    written[(evaluation_matrix_row["lang"], evaluation_matrix_row["condition"])] += 1
                out_f.flush()

            print(f"\n   ✅ Dataset {dataset} complete.")

    print("\n📊 Rows written in this run:", {f"{k[0]}|{k[1]}": v for k, v in sorted(written.items(), key=str)})
    if skipped:
        print("⚠️  Skipped (by reason):", dict(skipped))

    missing = expected_keys - processed_keys
    print(f"expected rows {len(expected_keys)} | in the file {len(expected_keys & processed_keys)} | missing {len(missing)}")
    if missing:
        print(f"🛑 {len(missing)} rows are missing (failed requests). Run the same command again to fill them.")
        sys.exit(1)
    print("\n✅ Matrix execution routine successfully complete. Logs: ", OUTPUT_PATH)


if __name__ == "__main__":
    run()
