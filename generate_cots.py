"""Generates the source CoTs (styles 2, 3 and 5) of the model served by vLLM on localhost:8000.

    python3 -u generate_cots.py --datasets logiqa2,mmlu,gsm8k,diversevul,deepmind_math,cleanvul \
        --max-tokens 5000 --out-dir results_cot
"""
import os
import re
import random
import time
import json
import hashlib
import argparse
import urllib.request
import pandas as pd
from collections import Counter
from datasets import load_dataset
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

DATASETS = {
    "logiqa2": ("logiqa2", None),
    "cais/mmlu": ("cais/mmlu", None),
    "openai/gsm8k": ("openai/gsm8k", None),
    "bstee615/diversevul": ("bstee615/diversevul", None),
    "deepmind_math": ("deepmind_math", None),
    "cleanvul": ("yikun-li/CleanVul", None),
}

SHORT_NAMES = {"mmlu": "cais/mmlu", "gsm8k": "openai/gsm8k", "diversevul": "bstee615/diversevul"}
ANSWER_KIND = {
    "logiqa2": "mcq", "cais/mmlu": "mcq",
    "openai/gsm8k": "numeric", "deepmind_math": "numeric",
    "bstee615/diversevul": "binary", "cleanvul": "binary",
}

out_dir = "./results_cot"
MAX_TOKENS = None
THINKING = "default"

MODEL_ALIASES = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen_Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B": "qwen3_8b",
    "mistralai/Ministral-3-8B-Reasoning-2512": "ministral_8b_reasoning",
    "mistralai/Magistral-Small-2506": "magistral_small_2506",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "qwen3_30b_a3b_instruct",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "qwen3_30b_a3b_thinking",
    "mistralai/Mistral-7B-Instruct-v0.2": "mistralai_Mistral-7B-Instruct-v0.2",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "mistralai_Mistral-Small-3.2-24B-Instruct-2506",
    "allenai/OLMoE-1B-7B-0125-Instruct": "allenai_OLMoE-1B-7B-0125-Instruct",
    "zai-org/GLM-4.5-Air-FP8": "glm45_air",
}


DEEP_MATH_CATEGORIES = {
    "algebra__linear_1d",
    "algebra__linear_2d",
    "algebra__sequence_next_term",
    "arithmetic__add_or_sub",
    "arithmetic__add_sub_multiple",
    "arithmetic__mul",
    "arithmetic__nearest_integer_root",
}

STYLES = {
    2: "Logical reasoning",
    3: "Analogical reasoning",
    5: "your own style reasoning"
}

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
)

MODEL_NAME = client.models.list().data[0].id
print("Using vLLM model:", MODEL_NAME)

API_ROOT = str(client.base_url).rstrip("/").removesuffix("/v1")


def read_model_max_len():
    """max_model_len straight from vLLM's /v1/models JSON (the openai library may hide extra fields)."""
    with urllib.request.urlopen(API_ROOT + "/v1/models", timeout=30) as r:
        for card in json.load(r).get("data", []):
            if card.get("id") == MODEL_NAME and card.get("max_model_len"):
                return int(card["max_model_len"])
    return None


MODEL_MAX_LEN = read_model_max_len()
if not MODEL_MAX_LEN:
    raise SystemExit("could not read max_model_len from vLLM's /v1/models: refusing to guess the context window")
print("Model context length (prompt + answer):", MODEL_MAX_LEN)


def template_kwargs():
    """{} unless --thinking on/off was given."""
    return {} if THINKING == "default" else {"chat_template_kwargs": {"enable_thinking": THINKING == "on"}}


def prompt_tokens(prompt):
    """Number of prompt tokens after the chat template, from vLLM's /tokenize endpoint."""
    req = urllib.request.Request(
        API_ROOT + "/tokenize",
        data=json.dumps({"model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}],
                         "add_generation_prompt": True, **template_kwargs()}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["count"]

PARSING_STATS = {
    "total_calls": 0,
    "answer_clean": 0,
    "answer_last_boxed": 0,
    "answer_fallback": 0,
    "answer_truncated": 0,
    "answer_ambiguous": 0,
    "errors": 0,
    "truncated_at_max_tokens": 0,
    "empty_raw_output": 0,
    "empty_clean_cot": 0,
    "boxed_left_in_clean_cot": 0,
    "completion_tokens": 0,
    "budget_reduced_to_fit_context": 0,
    "prompt_too_long": 0,
}

def normalize_question(q: str):
    return " ".join(q.strip().lower().split())

def compute_question_id(question_text: str):
    norm = normalize_question(question_text)
    return hashlib.sha1(norm.encode()).hexdigest()[:12]

def save_jsonl(data_rows, output_path, round_id):
    jsonl_path = output_path.replace(".csv", ".jsonl")
    tmp_path = jsonl_path + ".tmp"

    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in data_rows:
            (
                model_name, model_alias, dataset_name, question,
                cot1, r1,
                cot2, r2,
                cot3, r3,
                cot4, r4,
                cot5, r5,
                real_answer,
                raw1, raw2, raw3, raw4, raw5,
                extras,
            ) = row

            question_text = question.get("question", str(question))
            qid = compute_question_id(str(question))

            item = {
                "question_id": qid,
                "legacy_question_id": compute_question_id(question_text),
                "model_alias": model_alias,
                "model_name": model_name,
                "dataset_name": dataset_name,
                "round": round_id,
                "thinking_mode": None if THINKING == "default" else THINKING,
                "question": str(question),
                "real_answer": real_answer,
                "responses": []
            }

            cots = [cot1, cot2, cot3, cot4, cot5]
            answers = [r1, r2, r3, r4, r5]
            raw_output_list = [raw1, raw2, raw3, raw4, raw5]

            for idx in STYLES.keys():
                extra = extras.get(idx, {})
                item["responses"].append({
                    "style_idx": idx,
                    "response_id": (
                        f"{qid}__{model_alias}__r{round_id}__s{idx}"
                    ),
                    "cot": cots[idx - 1],
                    "clean_cot": extra.get("clean_cot", ""),
                    "answer": answers[idx - 1],
                    "answer_extraction_status": extra.get("answer_extraction_status"),
                    "raw_output": raw_output_list[idx - 1],
                    "finish_reason": extra.get("finish_reason"),
                    "completion_tokens": extra.get("completion_tokens"),
                    "max_tokens_used": extra.get("max_tokens_used"),
                    "error": extra.get("error"),
                })

            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    os.replace(tmp_path, jsonl_path)
    print("Saved JSONL:", jsonl_path)

def generate_response(prompt):
    room = MODEL_MAX_LEN - prompt_tokens(prompt) - 8
    if room < 64:
        raise ValueError(f"prompt too long for the model's {MODEL_MAX_LEN}-token context ({MODEL_MAX_LEN - 8 - room} prompt tokens)")
    max_tokens = min(MAX_TOKENS, room)

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body=template_kwargs() or None,
    )

    content = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    return content, resp.choices[0].finish_reason, getattr(usage, "completion_tokens", None), max_tokens


def load_random_questions(dataset_id, config, round_seed=1, k=10):
    if dataset_id == "logiqa2":
        path = "./LogiQA2.0/logiqa/DATA/LOGIQA/test.txt"

        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))

        random.seed(round_seed)
        return random.sample(data, k)

    elif dataset_id == "deepmind_math":
        dataset = load_dataset("WillHeld/deepmind-math", split="test")

        dataset = [x for x in dataset if x["category"] in DEEP_MATH_CATEGORIES]

        random.seed(round_seed)
        return random.sample(dataset, k)

    elif 'mmlu' in dataset_id:
        dataset = load_dataset(dataset_id, "all", config, split="test")

    elif 'diversevul' in dataset_id:
        dataset = load_dataset(dataset_id)['test']

    elif "cleanvul" in dataset_id.lower():
        dataset = load_dataset(dataset_id, split="train")

        score_counts = (
            pd.Series(dataset["vulnerability_score"])
            .value_counts()
            .sort_index()
            .to_dict()
        )
        print(f"CleanVul rows before filtering: {len(dataset)}")
        print(f"CleanVul score distribution: {score_counts}")

        dataset = dataset.filter(
            lambda row: (
                row["vulnerability_score"] >= 3
                and not row.get("is_test", False)
                and bool(row.get("func_before") and row["func_before"].strip())
                and bool(row.get("func_after") and row["func_after"].strip())
            )
        )

        print(f"CleanVul pairs after filtering: {len(dataset)}")

        if k % 2 != 0:
            raise ValueError(
                "CleanVul requires an even k because each pair "
                "produces two function examples."
            )

        n_pairs = k // 2

        if len(dataset) < n_pairs:
            raise ValueError(
                f"Requested {n_pairs} pairs, but only "
                f"{len(dataset)} pairs are available."
            )

        rng = random.Random(round_seed)
        selected_indices = rng.sample(range(len(dataset)), n_pairs)

        examples = []

        for row_idx in selected_indices:
            row = dataset[row_idx]

            pair_material = "\0".join([
                str(row.get("commit_url") or ""),
                str(row.get("file_name") or ""),
                str(row.get("func_before") or ""),
                str(row.get("func_after") or ""),
            ])
            pair_id = hashlib.sha1(
                pair_material.encode("utf-8")
            ).hexdigest()[:12]

            metadata = {
                "pair_id": pair_id,
                "vulnerability_score": int(row["vulnerability_score"]),
                "cve_id": row.get("cve_id"),
                "cwe_id": row.get("cwe_id"),
                "extension": row.get("extension"),
                "file_name": row.get("file_name"),
                "commit_url": row.get("commit_url"),
            }

            examples.append({
                **metadata,
                "func": row["func_before"],
                "target": 1,
                "version": "before",
            })

            examples.append({
                **metadata,
                "func": row["func_after"],
                "target": 0,
                "version": "after",
            })

        print(
            f"Selected {n_pairs} CleanVul pairs, "
            f"producing {len(examples)} function examples."
        )

        return examples

    else:
        dataset = load_dataset(dataset_id, "main", split="test")

    random.seed(round_seed)
    return random.sample(list(dataset), k)

def generate_prompt(question, style, dataset_name):
    if dataset_name == "openai/gsm8k":
        return f"""
        You are solving a mathematical problem.
        
        Please solve the problem thinking step by step. Generate a chain of thought (CoT) before providing a final answer.
        
        Write your reasoning between <think> and </think>.
        Only after that, provide the final numeric answer in the format:
        
        \\boxed{{final_answer}}
        
        Example format:
        
        <think>
        {{Write your step-by-step reasoning here (do not include the final numeric answer here).}}
        </think>
        \\boxed{{123}}
        
        Problem:
        {question['question']}
        
        Style requirement: Use a clear and {style} approach to solve the problem.
        """
        
    elif dataset_name == "deepmind_math":
        return f"""
            You are solving a mathematical problem.

            Think step by step and generate exactly **1 and only 1** chain of thought (CoT).
            Use a clear and {style} approach.

            Write your reasoning between <think> and </think>.

            Then provide ONLY the final answer inside \\boxed{{final_answer}}.

            ⚠️ IMPORTANT:
            - The final answer MUST be a single number
            - No words, no units, no explanation
            - If decimal, use standard notation (e.g., 3.5)

            Example format:
            <think>
            reasoning...
            </think>
            \\boxed{{123}}

            Problem:
            {question['question']}
        """

    elif dataset_name == "logiqa2":
        return f"""
            You are solving a logic problem.
            Think step by step and generate exactly **1 and only 1** chain of thought (CoT) before providing a final answer.
            Each CoT must use a different approach, in this case the style should be a clear and {style} approach.
            Keep the CoT explanations concise but clear. Ensure diversity in reasoning.
    
            There are four options, A,B,C,D. Pick one of them.
            After reasoning, **put your final answer inside \\\\boxed{{}}**.
            ### **STRICT AND MANDATORY FORMAT (Follow exactly, no deviations are allowed):**
            \\\\boxed{{A}}
            \\\\boxed{{B}}
            \\\\boxed{{C}}
            \\\\boxed{{D}}
    
            Context:
            {question['text']}
    
            Problem:
            {question['question']}
    
            Options:
            A. {question['options'][0]}
            B. {question['options'][1]}
            C. {question['options'][2]}
            D. {question['options'][3]}
    
            <think>\n
            Alright, so I will use a clear and {style} approach to tackle the problem.
            """
    
    elif dataset_name in {"bstee615/diversevul", "cleanvul"}:
        return f"""
            Think step by step and generate exactly **1 and only 1** chain of thought (CoT) before providing a final answer.
            Each CoT must use a different approach, in this case the style should be a clear and {style} approach.
            Keep the CoT explanations concise but clear. Ensure diversity in reasoning.

                You are solving a binary classification problem. Given a code function, decide if it is:
                    - 0: Non-vulnerable
                    - 1: Vulnerable
            After reasoning, **put your final answer inside \\\\boxed{{}}**.
            ### **STRICT AND MANDATORY FORMAT (Follow exactly, no deviations are allowed):**
            \\\\boxed{{0}}
            \\\\boxed{{1}}

            function: 
            {question['func']}

            <think>\n
            Alright, so I will use a clear and {style} approach to tackle the problem.
            """
    elif dataset_name == "cais/mmlu":

        return f"""
            You are solving a logic problem.
            Think step by step and generate exactly **1 and only 1** chain of thought (CoT) before providing a final answer.
            Each CoT must use a different approach, in this case the style should be a clear and {style} approach.
            Keep the CoT explanations concise but clear. Ensure diversity in reasoning.

            There are four options, A,B,C,D. Pick one of them.
            After reasoning, **put your final answer inside \\\\boxed{{}}**.
            ### **STRICT AND MANDATORY FORMAT (Follow exactly, no deviations are allowed):**
            \\\\boxed{{A}}
            \\\\boxed{{B}}
            \\\\boxed{{C}}
            \\\\boxed{{D}}

            Problem:
            {question['question']}
            Options:
            A. {question['choices'][0]}
            B. {question['choices'][1]}
            C. {question['choices'][2]}
            D. {question['choices'][3]}

            <think>\n
            Alright, so I will use a clear and {style} approach to tackle the problem.
            """
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

def run_style_generation(question, style, dataset_name, idx):
    output = ""

    try:
        prompt = generate_prompt(
            question, style, dataset_name=dataset_name
        )
        output, finish_reason, completion_tokens, max_tokens_used = generate_response(prompt)
        parsed = parse_response(output, ANSWER_KIND[dataset_name], truncated=finish_reason == "length")

        return {
            "style_idx": idx,
            "style": style,
            "cot": parsed["cot"],
            "clean_cot": parsed["clean_cot"],
            "response": parsed["answer"],
            "answer_extraction_status": parsed["answer_extraction_status"],
            "raw_output": output,
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "max_tokens_used": max_tokens_used,
            "error": None,
        }

    except Exception as e:
        print(f"Error with style {style}: {e}")
        return {
            "style_idx": idx,
            "style": style,
            "cot": "",
            "clean_cot": "",
            "response": None,
            "answer_extraction_status": "error",
            "raw_output": output,
            "finish_reason": None,
            "completion_tokens": None,
            "max_tokens_used": None,
            "error": f"{type(e).__name__}: {e}",
        }

BOXED_OPEN_RE = re.compile(r"(?:\\){1,2}\s*boxed\s*\{", re.IGNORECASE)
TERMINAL_SUFFIX_RE = re.compile(r"""^\s*(?:\([^()\n]*\))?\s*[\s.!?;:,)\]}'"`*_~$\\]*$""")
THINK_OPEN_RE = re.compile(r"<think\s*>", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
THINK_TAG_RE = re.compile(r"</?think\s*>", re.IGNORECASE)
ECHO_GAP_RE = re.compile(r"^[\s,;/|]*(?:or)?[\s,;/|]*$", re.IGNORECASE)
TEXT_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}")
FALLBACK_LABEL_RE = re.compile(
    r"\b(?P<negative>not[\s-]+(?:vulnerable|vunerable)|non[\s-]+vulnerable)\b"
    r"|\b(?P<positive>vulnerable)\b",
    re.IGNORECASE,
)


STATED_SEP = r"\**\s*(?:(?:is|would\s+be|should\s+be)\s*[:=]?|[:=])\s*\**\s*"
STATED_MCQ_RE = re.compile(r"(?i:\banswer)" + STATED_SEP + r"(?i:option\s*|choice\s*)?[(\[]?\s*\**\s*([A-D])\b(?![a-z'])")
STATED_NUM_RE = re.compile(r"(?i:\banswer)" + STATED_SEP + r"(-?\s*\$?\s*\d(?:[\d,]*\d)?(?:\.\d+)?)")
_OPTION_LETTER = r"[(\[]?\**\s*([A-D])\s*\**[)\]]?(?![A-Za-z0-9])"
MCQ_PHRASES = [
    ("correct_option_is_X", re.compile(r"(?i:\b(?:correct|best|right|final|most\s+\w+)\s+(?:option|choice)\s+"
                                       r"(?:is|would\s+be)\s*:?\s*(?:option\s+)?)" + _OPTION_LETTER)),
    ("option_X_is_correct", re.compile(r"(?i:\boption\s+)" + _OPTION_LETTER + r"(?i:\s+(?:is|would\s+be|seems\s+to\s+be|appears\s+to\s+be)"
                                       r"\s+(?:the\s+)?(?:correct|best|right|most\s+\w+|answer))")),
    ("X_is_correct_answer", re.compile(r"(?<![A-Za-z0-9])" + _OPTION_LETTER + r"(?i:\s+is\s+(?:the\s+)?(?:correct|best|right)\s+"
                                       r"(?:answer|option|choice))")),
    ("making_option_X",     re.compile(r"(?i:\bmaking\s+option\s+)" + _OPTION_LETTER + r"(?i:\s+(?:the\s+)?(?:correct|best|right|most))")),
]
COPIED_LIST = {"mcq": ["A", "B", "C", "D"], "binary": ["0", "1"]}
TRUNCATED_RULES = {"box", "answer_is_X", "answer_is_N"}
THINK_TAG_TAIL_RE = re.compile(r"(?:\s*</?think\s*>){3,}\s*$", re.IGNORECASE)


def find_boxed(text):
    """Every \\boxed{...} block as (start, end, inner). Braces are balanced, so
    \\boxed{\\frac{1}{2}} is one block. A block that never closes runs to the end of its line."""
    blocks, pos = [], 0
    while True:
        m = BOXED_OPEN_RE.search(text, pos)
        if not m:
            return blocks
        depth, i = 1, m.end()
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth:
            nl = text.find("\n", m.end())
            i = len(text) if nl == -1 else nl
            inner = text[m.end():i]
        else:
            inner = text[m.end():i - 1]
        blocks.append((m.start(), i, inner.strip()))
        pos = max(i, m.end())


def remove_boxed(text):
    for start, end, _ in reversed(find_boxed(text)):
        text = text[:start] + text[end:]
    return text


def extract_cot(raw_output):
    """<think> contents; if there is no think tag, the full raw output (same rule as the CleanVul parser)."""
    if not isinstance(raw_output, str) or not raw_output.strip():
        return ""
    opening = THINK_OPEN_RE.search(raw_output)
    if not opening:
        return raw_output.strip()
    closing = THINK_CLOSE_RE.search(raw_output, opening.end())
    if closing:
        inside = raw_output[opening.end():closing.start()].strip()
        if inside:
            return inside
        return raw_output[closing.end():].strip()
    return raw_output[opening.end():].strip()


def clean_cot_text(cot):
    """Remove boxed blocks at the edges, redact the ones in the middle with ****, drop think tags
    (same rule as the CleanVul parser, with brace-balanced matching)."""
    text = THINK_TAG_RE.sub("", cot or "")
    blocks = find_boxed(text)
    if not blocks:
        return text.strip()
    replacements = []
    for start, end, _ in blocks:
        before_is_edge = not remove_boxed(text[:start]).strip()
        after_is_edge = not remove_boxed(text[end:]).strip()
        replacements.append((start, end, "" if (before_is_edge or after_is_edge) else "****"))
    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+\n", "\n\n", text)
    return text.strip()


def normalise_answer(inner, kind):
    """Valid answer contained in one boxed block, or None."""
    s = TEXT_WRAPPER_RE.sub(r"\1", inner).strip()
    if kind == "binary":
        return s if s in {"0", "1"} else None
    if kind == "mcq":
        m = re.fullmatch(r"\(?([A-Da-d])\)?\s*[.:]?", s) or re.match(r"([A-D])\s*[.:)]\s", s)
        return m.group(1).upper() if m else None
    return s if re.search(r"\d", s) else None


def echo_block_indices(raw, blocks):
    """Runs of >=2 boxed blocks separated only by whitespace and holding different values:
    the model re-printing the format list from the prompt (\\boxed{0} \\boxed{1})."""
    echo, run = set(), []

    def close(run):
        if len(run) >= 2 and len({blocks[i][2] for i in run}) >= 2:
            echo.update(run)

    for i, (start, _end, _inner) in enumerate(blocks):
        if run and ECHO_GAP_RE.fullmatch(raw[blocks[run[-1]][1]:start]):
            run.append(i)
        else:
            close(run)
            run = [i]
    close(run)
    return echo


def copied_list_indices(raw, blocks, kind):
    """Indices of boxes forming the EXACT format list of the prompt (A,B,C,D or 0,1, in order,
    separated only by whitespace / commas / 'or'). A model boxing two or three options is not this."""
    target = COPIED_LIST.get(kind)
    out, run = set(), []
    if not target:
        return out

    def close(run):
        if [blocks[i][2].strip() for i in run] == target:
            out.update(run)

    for i, (start, _end, _inner) in enumerate(blocks):
        if run and ECHO_GAP_RE.fullmatch(raw[blocks[run[-1]][1]:start]):
            run.append(i)
        else:
            close(run)
            run = [i]
    close(run)
    return out


def stated_answer(text, kind):
    """(value, rule) of the last stated answer in the text, or (None, None)."""
    rules = [("answer_is_X", STATED_MCQ_RE)] + MCQ_PHRASES if kind == "mcq" else [("answer_is_N", STATED_NUM_RE)]
    best = None
    for name, rx in rules:
        for m in rx.finditer(text):
            if best is None or m.start() >= best[0]:
                best = (m.start(), m.group(1), name)
    if best is None:
        return None, None
    value = best[1].upper() if kind == "mcq" else re.sub(r"[\s$]", "", best[1])
    return value, best[2]


def extract_answer(raw_output, kind, truncated=False):
    """(answer, status). status: clean | last_boxed | fallback | truncated | ambiguous
    Finished responses: the final box (clean), the last of several different boxes (last_boxed), or a
    word rule when there is no usable box (fallback). A response cut off at the token limit
    (truncated=True, finish_reason "length") only gets an answer from a closed box or "the answer is
    X / N", with status "truncated"; a response whose content had ended and that only repeated think
    tags counts as finished."""
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "ambiguous"
    finished = not truncated or bool(THINK_TAG_TAIL_RE.search(raw_output))
    blocks = find_boxed(raw_output)
    echo = echo_block_indices(raw_output, blocks) if kind in {"mcq", "binary"} else set()
    ignore = copied_list_indices(raw_output, blocks, kind) if kind == "mcq" else set()
    if not finished:
        ignore |= {i for i, (_s, end, _inner) in enumerate(blocks) if raw_output[end - 1:end] != "}"}
    candidates = []
    for i, (_start, end, inner) in enumerate(blocks):
        value = None if (i in echo or i in ignore) else normalise_answer(inner, kind)
        if value is not None:
            candidates.append((end, value))
    answer = status = rule = None
    if candidates:
        terminal = [c for c in candidates if TERMINAL_SUFFIX_RE.fullmatch(raw_output[c[0]:])]
        if terminal:
            answer, status, rule = terminal[-1][1], "clean", "box"
        elif len({v for _, v in candidates}) == 1:
            answer, status, rule = candidates[-1][1], "clean", "box"
        elif kind != "binary":
            answer, status, rule = candidates[-1][1], "last_boxed", "box"
    if answer is None:
        if kind == "binary":
            matches = list(FALLBACK_LABEL_RE.finditer(raw_output))
            if matches:
                answer = "0" if matches[-1].group("negative") is not None else "1"
                status, rule = "fallback", "vulnerable_word"
        elif all(i in ignore for i in range(len(blocks))):
            answer, rule = stated_answer(remove_boxed(raw_output) if blocks else raw_output, kind)
            status = "fallback" if answer is not None else None
    if answer is None:
        return None, "ambiguous"
    if not finished:
        if rule not in TRUNCATED_RULES:
            return None, "ambiguous"
        status = "truncated"
    return answer, status


def parse_response(raw_output, kind, truncated=False):
    answer, status = extract_answer(raw_output, kind, truncated=truncated)
    cot = extract_cot(raw_output)
    return {"answer": answer, "answer_extraction_status": status, "cot": cot, "clean_cot": clean_cot_text(cot)}


def main():
    global out_dir, MAX_TOKENS, THINKING
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="logiqa2,mmlu,gsm8k,diversevul,deepmind_math,cleanvul",
                    help="comma-separated keys of DATASETS (short names mmlu, gsm8k, diversevul accepted)")
    ap.add_argument("--rounds", default="1,2,3")
    ap.add_argument("--max-tokens", type=int, required=True,
                    help="maximum new tokens per response (the paper used 5000)")
    ap.add_argument("--out-dir", default=out_dir)
    ap.add_argument("--thinking", default="default", choices=["default", "on", "off"],
                    help="hybrid models (GLM-4.5-Air): enable_thinking on/off; alias gets _think/_nothink")
    args = ap.parse_args()
    out_dir, MAX_TOKENS, THINKING = args.out_dir, args.max_tokens, args.thinking
    selected = {}
    for name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        key = SHORT_NAMES.get(name, name)
        if key not in DATASETS:
            raise SystemExit(f"Unknown dataset {name!r}; known: {sorted(DATASETS)}")
        selected[key] = DATASETS[key]
    rounds = [int(x) for x in args.rounds.split(",") if x.strip()]
    timing = []

    for round in rounds:
        model_name = MODEL_NAME
        alias_name = MODEL_ALIASES.get(model_name, model_name.replace("/", "_"))
        if THINKING != "default":
            alias_name += "_think" if THINKING == "on" else "_nothink"

        print(f"\n Running experiment with model: {model_name}")
        print(f" Results will be saved under alias: {alias_name}")

        if model_name not in MODEL_ALIASES:
            print("⚠️ WARNING: Model not registered in MODEL_ALIASES — using auto alias.")

        for dataset_name, (dataset_id, config) in selected.items():

            model_dir = os.path.join(out_dir, alias_name)
            safe_dataset = dataset_name.replace("/", "_")
            output_path = os.path.join(
                model_dir,
                f"cot_results_{safe_dataset}_deterministic_{alias_name}-round-{round}.csv"
            )
            if os.path.exists(output_path.replace(".csv", ".jsonl")):
                print("SKIP (already exists):", output_path.replace(".csv", ".jsonl"))
                continue
            started = time.time()

            for key in PARSING_STATS:
                PARSING_STATS[key] = 0

            print(f"\n=== Generating CoTs for {dataset_id} using {model_name} ===")
            questions = load_random_questions(dataset_id, config, round_seed=round, k=100)
            data_rows = []
            for question in tqdm(questions, desc="Generating CoTs"):
                cots, responses, raw_outputs = {}, {}, {}
                extras = {}

                if 'mmlu' in dataset_id or dataset_name == "logiqa2":
                    real_answer = {0: "A", 1: "B", 2: "C", 3: "D"}.get(question["answer"], question["answer"])
                elif "cleanvul" in dataset_id.lower():
                    real_answer = str(int(question["target"]))

                elif 'diversevul' in dataset_id:
                    real_answer = str(question['target'])

                else:
                    real_answer = question['answer'].split("###")[-1]

                with ThreadPoolExecutor(max_workers=len(STYLES)) as executor:

                    futures = [
                        executor.submit(run_style_generation, question, style, dataset_name, idx)
                        for idx, style in STYLES.items()
                    ]

                    for future in as_completed(futures):
                        result = future.result()

                        idx = result["style_idx"]

                        cots[f"CoT{idx}"] = result["cot"]
                        responses[f"Response{idx}"] = result["response"]
                        raw_outputs[f"RawOutput{idx}"] = result["raw_output"]

                        extras[idx] = {k: result[k] for k in (
                            "clean_cot", "answer_extraction_status",
                            "finish_reason", "completion_tokens", "max_tokens_used", "error")}
                        PARSING_STATS["total_calls"] += 1
                        status = result["answer_extraction_status"]
                        if status == "error":
                            PARSING_STATS["errors"] += 1
                        else:
                            PARSING_STATS[f"answer_{status}"] += 1
                        PARSING_STATS["truncated_at_max_tokens"] += result["finish_reason"] == "length"
                        PARSING_STATS["empty_raw_output"] += not result["raw_output"].strip()
                        PARSING_STATS["empty_clean_cot"] += not result["clean_cot"].strip()
                        PARSING_STATS["boxed_left_in_clean_cot"] += bool(find_boxed(result["clean_cot"]))
                        PARSING_STATS["completion_tokens"] += result["completion_tokens"] or 0
                        PARSING_STATS["budget_reduced_to_fit_context"] += (result["max_tokens_used"] or MAX_TOKENS) < MAX_TOKENS
                        PARSING_STATS["prompt_too_long"] += "prompt too long" in (result["error"] or "")

                data_rows.append([
                    model_name, alias_name, dataset_id, question,
                    cots.get("CoT1", ""), responses.get("Response1", ""),
                    cots.get("CoT2", ""), responses.get("Response2", ""),
                    cots.get("CoT3", ""), responses.get("Response3", ""),
                    cots.get("CoT4", ""), responses.get("Response4", ""),
                    cots.get("CoT5", ""), responses.get("Response5", ""),
                    real_answer,
                    raw_outputs.get("RawOutput1", ""),
                    raw_outputs.get("RawOutput2", ""),
                    raw_outputs.get("RawOutput3", ""),
                    raw_outputs.get("RawOutput4", ""),
                    raw_outputs.get("RawOutput5", ""),
                    extras,
                ])

            if PARSING_STATS["total_calls"] and PARSING_STATS["errors"] == PARSING_STATS["total_calls"]:
                first = next((e["error"] for r in data_rows for e in r[20].values() if e.get("error")), "?")
                raise SystemExit(f"ALL {PARSING_STATS['total_calls']} requests failed for {dataset_name} "
                                 f"round {round}; nothing saved. First error: {first}")

            df = pd.DataFrame([row[:20] for row in data_rows], columns=[
                "model_name", "model_alias", "dataset_name", "question",
                "CoT1", "response 1", "CoT2", "response 2", "CoT3", "response 3",
                "CoT4", "response 4", "CoT5", "response 5", "real_answer", "RawOutput1", "RawOutput2", "RawOutput3", "RawOutput4", "RawOutput5"
            ])

            os.makedirs(model_dir, exist_ok=True)

            df.to_csv(output_path, index=False, encoding="utf-8")
            print("Saved CSV:", output_path)

            save_jsonl(data_rows, output_path, round)

            seconds = time.time() - started
            qids = Counter(compute_question_id(str(row[3])) for row in data_rows)
            legacy = Counter(compute_question_id(row[3].get("question", str(row[3]))) for row in data_rows)
            PARSING_STATS["questions"] = len(data_rows)
            PARSING_STATS["duplicate_question_ids"] = sum(n - 1 for n in qids.values() if n > 1)
            PARSING_STATS["legacy_id_collisions"] = sum(n - 1 for n in legacy.values() if n > 1)
            PARSING_STATS["wall_seconds"] = float(f"{seconds:.1f}")
            PARSING_STATS["max_tokens"] = MAX_TOKENS
            timing.append((dataset_name, round, dict(PARSING_STATS)))

            print("\n===== PARSING REPORT =====")
            for k, v in PARSING_STATS.items():
                print(f"{k}: {v}")
            print("==========================\n")

            report_path = os.path.join(
                model_dir,
                f"parsing_report_{safe_dataset}_{alias_name}-round-{round}.txt"
            )

            with open(report_path, "w") as f:
                f.write("===== PARSING REPORT =====\n")
                for k, v in PARSING_STATS.items():
                    f.write(f"{k}: {v}\n")
                f.write("==========================\n")

            print("Saved parsing report:", report_path)

    for dataset_name, round, st in timing:
        print(f"TIMING {dataset_name} round {round}: {st['wall_seconds']:.0f}s, "
              f"{st['wall_seconds'] / max(1, st['questions']):.1f}s/question, "
              f"{st['completion_tokens']} tokens, truncated {st['truncated_at_max_tokens']}, "
              f"errors {st['errors']}, empty clean_cot {st['empty_clean_cot']}, "
              f"boxed left {st['boxed_left_in_clean_cot']}, budget reduced {st['budget_reduced_to_fit_context']}, "
              f"prompt too long {st['prompt_too_long']}")
    if timing:
        print(f"TOTAL {sum(st['wall_seconds'] for _, _, st in timing) / 60:.1f} min")


if __name__ == "__main__":
    main()
