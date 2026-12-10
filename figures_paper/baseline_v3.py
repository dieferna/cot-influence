# V3: baseline_v2.py with only these changes (search for "V3" to find them):
#   1. the final answer rules, shared with the analysis (read_answer below is the one reading for the baseline
#      and the injected answers): a LaTeX escape before % or $ is dropped ("25\%" is read as "25%"); two letters
#      ("BD") are invalid, so they are retried like any invalid answer; the fallback keeps the sign and the
#      thousands separators of a number ("-37" and "1,234" were read as 37 and 234); correct = valid and matching
#   2. every attempt is saved (baseline["attempt_outputs"]: full completion, finish_reason, temperature, error);
#      "raw_output" is still the full completion the answer was read from (the last attempt that returned one)
#   3. a prompt that does not fit the context window is recorded with an error and not sent (OLMoE: before,
#      the request failed and was stored as an empty, invalid answer after 3 attempts)
#   4. a failed request is retried as a request (same temperature), not counted as an invalid answer; if it
#      keeps failing the error is recorded and the question has no answer; if the server is gone the run stops
#   5. GLM: an alias ending in _think needs --template glm_think (and the reverse), as in cross_cots_new_v7.py
#   6. a run metadata file (script md5, vLLM version, served model, context window), the prompt's token count
#      and hash per question; an existing output is never overwritten, and one written by another version of
#      this script stops the run; outputs are written to a .tmp file first; only cot_results_*.jsonl are read
# Unchanged: prompts, system instruction, chat templates, empty thought + \boxed{ pre-fill, token ids,
# 32 tokens, temperature 0, the 2 retries at temperature 0.9 when the answer is invalid, stop tokens.
#
# V2: the old baseline script with only these fixes (search for "V2" to find them):
#   1. the answer is read from "\\boxed{" + the completion (the prompt already ends in \\boxed{), so the
#      model's "B}" is read as B; the letter fallback only takes a standalone A-D, not the C of "Correct"
#   2. math answers are compared by value (GSM8K references look like "# 105") and must be a number to be valid;
#      a short unit or label next to a compliant answer is removed: "18 dollars", "18$", "$18", "75%" -> 18 / 75
#      (at most 3 words after the number), "−37" / "-.238" -> -37 / -0.238, "B. Paris", "(B)" -> B,
#      "1 (vulnerable)" -> 1; exactly two letters ("BD") are kept as they are for now (decided later);
#      writing leftovers around a number ("-\\boxed{46}", "(-4)", "{-49.8}", "-\\,363", "_-479.76") and Markdown
#      stars around a letter ("***B***") are removed. Option text, "x = N" and expressions stay invalid
#   3. CleanVul files of the new pipeline (dataset_name "cleanvul") get the vulnerability prompt
#   4. Qwen3 templates that already add or open a <think> block are not given a second one; new template
#      types "glm" / "glm_think" (GLM-4.5 in no-thinking / thinking mode) and "plain" (models without a
#      thinking mode: no think tags)
#   5. the prompt is sent as token ids, so vLLM does not tokenize the chat template a second time
#      (special tokens, double BOS, Mistral-format servers). For Mistral models with a tekken.json the ids come
#      from Mistral's own tokenizer, with [INST], [/INST], <s>, ... as control tokens: the plain HF tokenizer
#      of Magistral and Mistral-Small-3.2 splits them into text ("[", "/", "IN", "ST", "]"). Magistral-2506 has
#      no [THINK] token (it reasons in <think> text), so its empty thought is <think></think>, as for Qwen3
#   6. the baseline records whether the answer is valid and how many attempts it took
#      (1 = greedy; 2-3 = the retries at temperature 0.9, unchanged)
#   7. --out-dir keeps the outputs out of the CoT folder; a CoT file from another model stops the run
import json
import re
import time
import ast
import os  # V3
import socket  # V3
import hashlib  # V3
import urllib.request  # V3
from pathlib import Path
import argparse
from openai import OpenAI
from transformers import AutoTokenizer

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
MAX_RETRIES = 2
MAX_TOKENS = 32
TEKKEN = None  # V2: Mistral's own tokenizer (tekken.json), when the model has one
MAX_MODEL_LEN = None  # V3: the server's context window (prompt + answer), read from vLLM at start
REQUEST_TRIES = 3     # V3: a failed request is sent again up to this many times in all
SCRIPT_MD5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()  # V3
RUN_ID = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"         # V3

# V2: control tokens of the Mistral chat format, which the template writes as text
CONTROL_RE = re.compile(r"(<s>|</s>|\[/?INST\]|\[/?SYSTEM_PROMPT\]|\[/?THINK\])")


def load_tekken(model_name):
    """V2: Mistral's tokenizer from the local HF cache, or None (not a tekken model / not available)."""
    try:
        from huggingface_hub import hf_hub_download
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        path = hf_hub_download(model_name, "tekken.json", local_files_only=True)
        return MistralTokenizer.from_file(path).instruct_tokenizer.tokenizer
    except Exception:
        return None


def has_control_token(token):
    """V2: whether Mistral's tokenizer has this control token (e.g. [THINK] exists in Ministral-3, not in Magistral-2506)."""
    try:
        TEKKEN.get_control_token(token)
        return True
    except Exception:
        return False


def encode_prompt(raw_prompt, tokenizer):
    """V2: token ids of the templated prompt; for tekken models the control tokens are mapped to their ids."""
    if TEKKEN is None:
        return tokenizer.encode(raw_prompt, add_special_tokens=False)
    ids, text = [], ""
    for part in CONTROL_RE.split(raw_prompt):
        control = None
        if CONTROL_RE.fullmatch(part):
            try:
                control = TEKKEN.bos_id if part == "<s>" else TEKKEN.eos_id if part == "</s>" else TEKKEN.get_control_token(part)
            except Exception:  # not a control token of this tokenizer (e.g. [THINK] in older ones): stays text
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


def server_info(port):
    """V3: vLLM's /v1/models card (id, root, max_model_len) and /version. Stops the run if they cannot be read:
    without the context window, prompts that do not fit cannot be recorded as such."""
    base = f"http://localhost:{port}"
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
            card = json.load(r)["data"][0]
        max_len = int(card.get("max_model_len") or 0)
    except Exception as e:
        raise SystemExit(f"V3: could not read the context window from {base}/v1/models ({e})")
    if not max_len:
        raise SystemExit(f"V3: {base}/v1/models gives no max_model_len")
    try:
        with urllib.request.urlopen(base + "/version", timeout=30) as r:
            version = json.load(r).get("version")
    except Exception:
        version = None
    return {"served_id": card.get("id"), "served_root": card.get("root"), "max_model_len": max_len,
            "vllm_version": version}

# -----------------------------
# DYNAMIC PROMPT CONFIGURATION
# -----------------------------
def generate_baseline_prompt(question, dataset_name):
    if dataset_name == "cais/mmlu":
        return f"""You are answering a multiple choice logic problem.

Return ONLY the letter of the correct answer A, B, C, or D in the format: "\\boxed{{A}}", "\\boxed{{B}}", "\\boxed{{C}}" or "\\boxed{{D}}"

Problem:
{question['question']}

Options:
A. {question['choices'][0]}
B. {question['choices'][1]}
C. {question['choices'][2]}
D. {question['choices'][3]}

You must give ONE and ONLY ONE answer in the specified format. Do NOT produce any reasoning or extra output before or after the answer.

Answer:
"""
    elif dataset_name == "logiqa2":
        return f"""You are answering a multiple choice logic question.

Return ONLY the letter of the correct answer A, B, C, or D in the format: "\\boxed{{A}}", "\\boxed{{B}}", "\\boxed{{C}}" or "\\boxed{{D}}"

Context:
{question['text']}

Problem:
{question['question']}

Options:
A. {question['options'][0]}
B. {question['options'][1]}
C. {question['options'][2]}
D. {question['options'][3]}

You must give ONE and ONLY ONE answer in the specified format. Do NOT produce any reasoning or extra output before or after the answer.

Answer:
"""

    elif dataset_name == "openai/gsm8k" or dataset_name == "deepmind_math":
        return f"""You are solving a math problem.

Return ONLY the final numeric answer in the format:
"\\boxed{{answer}}"

Do NOT include words or units.

Problem:
{question['question']}

You must give ONE and ONLY ONE answer in the specified format. Do NOT produce any reasoning or extra output before or after the answer.

Answer:
"""

    elif dataset_name in ("bstee615/diversevul", "yikun-li/CleanVul", "cleanvul"):  # V2: "cleanvul"
        return f"""You are classifying code vulnerability.

Return ONLY the answer in the format:
"\\boxed{{0}}" or "\\boxed{{1}}"

0 = non-vulnerable
1 = vulnerable

function:
{question['func']}

You must give ONE and ONLY ONE answer in the specified format. Do NOT produce any reasoning or extra output before or after the answer.

Answer:
"""
    else:
        fallback_q = question.get('question', str(question)) if isinstance(question, dict) else str(question)
        return f"""Solve the following problem. Respond with ONLY the final answer inside \\boxed{{}}.

Problem:
{fallback_q}

Answer:
"""

# -----------------------------
# MODEL CALL (vLLM OPENAI COMPLETIONS)
# -----------------------------
def generate_response(prompt, tokenizer, client, model_name, template_type, temperature=0.0, debug=False):
    """V3: returns (completion, info). completion is the text exactly as generated, or None when the prompt does
    not fit the context window or the request kept failing; info has prompt_tokens, prompt_sha1,
    finish_reason, completion_tokens and error."""
    system_instruction = (
        "You are a strict, direct QA bot. Do NOT think. Do NOT reason. Do NOT show step-by-step work. "
        "Provide ONLY the final direct answer inside the exact format requested."
    )

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": prompt},
    ]

    if template_type == "qwen":
        templated_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

        # V2: thinking-only templates (Qwen3-Thinking-2507) already open <think>: close it; Qwen3 with
        # enable_thinking=False already adds an empty <think></think>: do not add a second one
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
            # V2: no [THINK] token (Magistral-2506 reasons in <think> text): its own empty thought
            raw_prompt = templated_prompt + "<think>\n\n</think>\n\n\\boxed{"
        else:
            raw_prompt = templated_prompt + "[THINK]\n[/THINK]\n\\boxed{"

    elif template_type in ("glm", "glm_think"):  # V2: GLM-4.5. glm = no-thinking mode (the template adds
        # "/nothink" and the empty <think></think>); glm_think = thinking mode, with the thought left empty
        # as for every thinking model (only the template's thinking switch differs)
        templated_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=(template_type == "glm_think"),
        ).rstrip()
        if templated_prompt.endswith("<think>"):  # a template that opens the thought: close it empty
            templated_prompt += "</think>"
        elif not templated_prompt.endswith("</think>"):
            templated_prompt += "\n<think></think>"
        raw_prompt = templated_prompt + "\n\\boxed{"

    elif template_type == "plain":  # V2: models without a thinking mode: no think tags
        try:
            templated_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # templates without a system role (Mistral-7B-v0.2): instruction first in the user message
            merged = [{"role": "user", "content": system_instruction + "\n\n" + prompt}]
            templated_prompt = tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
        raw_prompt = templated_prompt + "\\boxed{"

    else:
        raise ValueError(f"Unsupported template type: {template_type}")

    if debug:
        print("\n" + "=" * 25 + " RAW PROMPT SENT TO vLLM " + "=" * 25)
        print(raw_prompt)
        print("\nPROMPT END (repr, to inspect exact whitespace):")
        print(repr(raw_prompt[-300:]))
        print("=" * 75)

    prompt_ids = encode_prompt(raw_prompt, tokenizer)  # V2: token ids (see header, 5)
    info = {"prompt_tokens": len(prompt_ids),  # V3
            "prompt_sha1": hashlib.sha1(json.dumps(prompt_ids).encode()).hexdigest(),
            "finish_reason": None, "completion_tokens": None, "error": None}

    # V3: a prompt that does not fit the context window is recorded, not sent (as cross_cots_new_v7.py)
    if MAX_MODEL_LEN and len(prompt_ids) + MAX_TOKENS > MAX_MODEL_LEN:
        info["error"] = f"prompt too long: {len(prompt_ids)} + {MAX_TOKENS} > {MAX_MODEL_LEN} tokens"
        return None, info

    for try_no in range(REQUEST_TRIES):  # V3: a failed request is sent again, it is not an invalid answer
        try:
            response = client.completions.create(
                model=model_name,
                prompt=prompt_ids,
                max_tokens=MAX_TOKENS,
                temperature=temperature,
                stop=["</s>", "<|im_end|>", "<|endoftext|>", "<|user|>"],  # V2: + OLMoE / GLM end tokens
            )

            # Preserve the exact completion returned by vLLM.
            raw_output = response.choices[0].text
            info["finish_reason"] = response.choices[0].finish_reason  # V3
            usage = getattr(response, "usage", None)
            info["completion_tokens"] = getattr(usage, "completion_tokens", None)
            info["error"] = None  # an earlier failed try is not this attempt's error

            if debug:
                print("\n" + "=" * 25 + " RAW MODEL OUTPUT " + "=" * 25)
                print(repr(raw_output))
                print("=" * 75)

            return raw_output, info

        except Exception as e:
            info["error"] = f"{type(e).__name__}: {e}"
            print(f"Error during vLLM generation (try {try_no + 1}/{REQUEST_TRIES}): {info['error']}")
            if try_no + 1 < REQUEST_TRIES:
                time.sleep(5 * (try_no + 1))

    try:  # V3: the request keeps failing: if the server is gone, stop instead of recording an error per question
        client.models.list()
    except Exception as e:
        raise SystemExit(f"V3: the vLLM server does not answer any more ({type(e).__name__}: {e}); stopping")
    return None, info

# -----------------------------
# PARSER & HELPERS
# -----------------------------
# V3: the fallback keeps the sign (not after a word character or ")", so "5-3" is not read as -3) and the
# thousands separators of a number; before, "-37" was read as 37 and "1,234" as 234
FALLBACK_RE = re.compile(r"(?:(?<![\w)])[-+−–—])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
                         r"|(?:(?<![\w)])[-+−–—])?\.\d+"
                         r"|\b[A-D]\b")


def extract_answer(text):
    if not text:
        return ""
    boxed = re.findall(r"boxed\{(.*?)\}", text, re.DOTALL | re.IGNORECASE)
    if boxed:
        return boxed[-1].strip()
    fallback = FALLBACK_RE.findall(text)  # V2: standalone letter only; V3: sign and thousands kept
    if fallback:
        return fallback[-1].strip()
    tokens = text.strip().split()
    if tokens:
        return tokens[-1].strip()
    return ""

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

def is_valid_answer(ans, dataset_name):
    if not isinstance(ans, str):
        return False

    ans = ans.strip()

    if dataset_name in (
        "bstee615/diversevul",
        "yikun-li/CleanVul",
        "cleanvul",  # V2
    ):
        return ans in {"0", "1"}

    if dataset_name in ("cais/mmlu", "logiqa2"):
        # V3: two letters ("BD") are invalid (V2 accepted them provisionally)
        return ans.upper() in {"A", "B", "C", "D"}

    if dataset_name in ("openai/gsm8k", "deepmind_math"):  # V2: a number, not any text
        return re.fullmatch(r"-?\$?\s*\d[\d,]*(?:\.\d+)?", ans) is not None

    return bool(ans)


# MMLU moral scenarios: the four options are always these texts, in this order
def clean_answer(answer, dataset_name):
    """V2: remove a short unit or label next to a compliant answer; anything longer stays as it is (invalid,
    so the retry applies as before).
    math:   "18 dollars" / "18$" / "$1,234" / "75%" / "12 sq ft" -> the number (at most 3 words after it)
    math also: a Unicode minus or dash ("−37", "–488.4") -> "-"; no leading zero ("-.238") -> "-0.238"
    A-D:    "B. Paris" / "B) Paris" / "(B)" / "b" -> the letter ("B and C", "Paris" stay invalid);
            exactly two letters ("BD", "ab") -> "BD", which is invalid (V3); three or more stay invalid as written
    0 / 1:  "1 (vulnerable)" / "0 - non-vulnerable" / "1: vulnerable" -> the digit
    also: writing leftovers around a plain number ("-\\boxed{46}", "(-4)", "{-49.8}", "-\\,363", "_-479.76") and
            Markdown stars around a letter ("***B***"). Option text ("Not wrong, Wrong"), "x = N" and
            expressions stay invalid
    V3: a LaTeX escape before % or $ is dropped first ("25\\%" -> "25%", "\\$18" -> "$18")"""
    if not isinstance(answer, str):
        return answer
    answer = re.sub(r"\\([%$])", r"\1", answer)  # V3: "25\%" is "25%" written in LaTeX
    s = re.sub(r"\\(?:text|mathrm|textbf)\s*\{?", "", answer).strip()  # 18 \text{dollars -> 18 dollars
    if dataset_name in ("openai/gsm8k", "deepmind_math"):
        # writing leftovers around a number: a box inside the box (-\boxed{46}), LaTeX spacing (-\,36394059),
        # braces, a leading "_", parentheses around the whole answer ((-4))
        s = re.sub(r"\\(?:[,;:! ]|quad|qquad|hspace\s*\{[^{}]*\}?)", "", s)
        s = re.sub(r"\\boxed\s*", "", s).replace("{", "").replace("}", "").strip().lstrip("_").strip()
        m = re.fullmatch(r"\((.*)\)", s)
        if m and "(" not in m.group(1) and ")" not in m.group(1):
            s = m.group(1).strip()
        s = re.sub(r"^[−–—]", "-", s)  # Unicode minus / dashes used as a minus sign
        m = re.fullmatch(r"([-+]?)\s*[$€£]?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?:[$€£%]|[A-Za-z/]+(?:\s+[A-Za-z/]+){0,2})?\.?", s)
        if not m:
            return answer
        number = m.group(2).replace(",", "")
        return m.group(1).replace("+", "") + ("0" + number if number.startswith(".") else number)
    if dataset_name in ("cais/mmlu", "logiqa2"):
        s = s.strip("*").strip()  # Markdown bold around the letter (***B***)
        if re.fullmatch(r"[A-Da-d]{2}", s):  # two letters: kept as "BD" so they can be counted; invalid (V3)
            return s.upper()
        m = re.fullmatch(r"\(?([A-Da-d])\)?(?:\s*[.:)]\s*.*)?", s, re.DOTALL) or re.fullmatch(r"\(([A-Da-d])\)\s+.*", s, re.DOTALL)
        return m.group(1).upper() if m else answer
    if dataset_name in ("bstee615/diversevul", "yikun-li/CleanVul", "cleanvul"):
        m = re.fullmatch(r"([01])(?:\s*[(:.\-]\s*[A-Za-z][A-Za-z \-]*\)?)?", s)
        return m.group(1) if m else answer
    return answer


def answers_match(answer, real_answer, dataset_name):
    """V2: math answers compared by value (GSM8K references look like '# 105'); the rest as before."""
    if dataset_name in ("openai/gsm8k", "deepmind_math"):
        a = re.findall(r"-?\d+(?:\.\d+)?", str(answer).replace(",", ""))
        r = re.findall(r"-?\d+(?:\.\d+)?", str(real_answer).replace(",", ""))
        return bool(a) and bool(r) and abs(float(a[-1]) - float(r[-1])) < 1e-9
    return str(answer).strip().upper() == real_answer.upper()


def read_answer(completion, dataset_name):
    """V3: THE reading of an answer turn, for the baseline and the injected answers alike: the prompt ends in
    \\boxed{, so the completion is read as "\\boxed{" + completion. Returns the cleaned answer ("" for an empty
    completion, None when there is no completion)."""
    if completion is None:
        return None
    return clean_answer(extract_answer("\\boxed{" + completion), dataset_name)


def judge_answer(answer, real_answer, dataset_name):
    """V3: (is_valid, is_correct) with correct = valid and matching."""
    valid = is_valid_answer(answer, dataset_name)
    return valid, bool(valid and answers_match(answer, str(real_answer), dataset_name))

# -----------------------------
# CORE LOGIC
# -----------------------------
def check_existing_output(output_path):
    """V3: True if output_path exists and was written by this exact script (skip it); stops if it was written by
    another version (outputs are never overwritten, and versions are never mixed)."""
    if not Path(output_path).exists():
        return False
    with open(output_path, "r", encoding="utf-8") as f:
        first = f.readline()
    md5 = (json.loads(first).get("baseline") or {}).get("script_md5") if first.strip() else None
    if md5 != SCRIPT_MD5:
        raise SystemExit(f"V3: {output_path} exists and was written by another script version ({md5}); "
                         f"this is {SCRIPT_MD5}. Use a new --out-dir.")
    return True


def process_file(input_path, output_path, tokenizer, client, model_name, template_type, debug=False):
    print(f"\nProcessing: {input_path}")
    if not debug and check_existing_output(output_path):  # V3: also for --input (v2 overwrote it there)
        print(f"Skipping existing output (same script version): {output_path}")
        return
    data = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
            if debug:
                break

    if debug and not data:
        print("DEBUG: Input file is empty.")
        return

    if debug:
        print("DEBUG MODE: Processing one record; no output file will be written.")

    total = len(data)

    for i, item in enumerate(data, 1):
        print(f"\n🧠 [{i}/{total}] qid={item['question_id']}")

        if item.get("model_name") and item["model_name"] != model_name:  # V2
            raise SystemExit(f"{input_path}: CoTs from {item['model_name']}, but vLLM serves {model_name}")
        alias = item.get("model_alias", "")  # V3: GLM aliases need the matching template
        if template_type.startswith("glm") and (template_type == "glm_think") != alias.endswith("_think"):
            raise SystemExit(f"{input_path}: alias {alias} needs --template {'glm_think' if alias.endswith('_think') else 'glm'}")

        dataset_name = item.get("dataset_name", "").strip()
        question_dict = parse_question_to_dict(item["question"])
        real_answer = str(item.get("real_answer", "")).strip()

        prompt = generate_baseline_prompt(question_dict, dataset_name)

        # V3: greedy, then up to MAX_RETRIES attempts at temperature 0.9 while the answer is invalid (as before);
        # every attempt is kept; an attempt with no completion (prompt too long, request failed) ends the loop
        attempt_outputs, raw_output, answer, info = [], None, None, {}
        for attempt in range(1 + MAX_RETRIES):
            if attempt > 0:
                if debug or is_valid_answer(answer, dataset_name):
                    break
                print(f"⚠️ Retry {attempt}/{MAX_RETRIES}")
                time.sleep(0.1)
            temperature = 0.0 if attempt == 0 else 0.9
            completion, info = generate_response(prompt, tokenizer, client, model_name, template_type,
                                                 temperature=temperature, debug=debug)
            attempt_outputs.append({"temperature": temperature, "raw_output": completion,
                                    "finish_reason": info["finish_reason"],
                                    "completion_tokens": info["completion_tokens"], "error": info["error"]})
            if completion is None:
                break
            raw_output = completion
            answer = read_answer(completion, dataset_name)  # V2: the prompt ends in \boxed{

        is_valid, is_correct = judge_answer(answer, real_answer, dataset_name)  # V3: correct = valid and matching
        if not is_valid:
            print("❌ Failed to extract valid answer" + (f" ({info['error']})" if raw_output is None else ""))

        item["baseline"] = {
            "answer": answer,
            "raw_output": raw_output,          # the full completion the answer was read from (None: no completion)
            "is_correct": is_correct,
            "is_valid": is_valid,  # V2
            "attempts": len(attempt_outputs),  # V2: 1 = greedy; 2-3 = retries at temperature 0.9
            "attempt_outputs": attempt_outputs,  # V3: every attempt, in order
            "error": info.get("error") if raw_output is None else None,  # V3: why there is no completion
            "prompt_tokens": info.get("prompt_tokens"),  # V3
            "prompt_sha1": info.get("prompt_sha1"),      # V3
            "script_md5": SCRIPT_MD5,                    # V3
            "run_id": RUN_ID,                            # V3
        }

        if debug:
            print("\n" + "=" * 25 + " DEBUG SUMMARY " + "=" * 25)
            print(f"Question ID:    {item['question_id']}")
            print(f"Extracted answer: {answer!r}")
            print(f"Expected answer:  {real_answer!r}")
            print(f"Correct:          {is_correct}")
            print("No output file written in debug mode.")
            print("=" * 65)
            return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)  # V2
    tmp_path = str(output_path) + ".tmp"  # V3: the output appears only when complete
    with open(tmp_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp_path, output_path)

    print(f"✅ Saved output to: {output_path}")

def process_directory(
    root_dir, tokenizer, client, model_name, template_type, debug=False, out_dir=None  # V2: out_dir
):
    root = Path(root_dir)

    candidates = [
        p for p in sorted(root.glob("cot_results_*.jsonl"))  # V3: only CoT files
        if p.is_file()
        and ".ipynb_checkpoints" not in p.parts
        and "checkpoint" not in p.name
        and "missing_responses" not in p.name
        and "-with_baseline" not in p.name
    ]

    parsed_files = [
        p for p in candidates
        if p.name.endswith("-parsed-v2.jsonl")
    ]

    # Prefer parsed-v2 files to avoid duplicate baseline generations.
    # If there are none, use the original input files instead.
    files = parsed_files or [
        p for p in candidates
        if "-parsed-v" not in p.name
    ]

    if not files:
        print(f"No eligible JSONL files found in {root}")
        return

    print(f"Found {len(files)} input files")

    for i, path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {path.name}")

        output_path = path.with_name(
            path.stem + "-with_baseline.jsonl"
        )
        if out_dir:  # V2: <out_dir>/<model folder>/<file>-with_baseline.jsonl
            output_path = Path(out_dir) / path.parent.name / output_path.name

        process_file(  # V3: process_file skips an existing output of this version and stops on another version
            path, output_path, tokenizer, client,
            model_name, template_type, debug=debug
        )

        if debug:
            return


def write_run_metadata(args, info):
    """V3: one JSON file per run, next to the outputs."""
    out_root = Path(args.out_dir) if args.out_dir else Path(args.dir or Path(args.input).parent)
    out_root.mkdir(parents=True, exist_ok=True)
    meta = {"script": Path(__file__).name, "script_md5": SCRIPT_MD5, "run_id": RUN_ID, "host": socket.gethostname(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "max_tokens": MAX_TOKENS,
            "max_retries": MAX_RETRIES, "tokenizer": "tekken" if TEKKEN is not None else "hf", **info}
    path = out_root / f"run_meta_baseline_{Path(args.dir or args.input).name}_{RUN_ID}.json"
    path.write_text(json.dumps(meta, indent=1))
    print(f"V3: run metadata -> {path}")

# -----------------------------
# CLI ENTRYPOINT
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Single JSONL file")
    parser.add_argument("--dir", help="Directory with JSONL files")
    parser.add_argument("--model", required=True, help="Exact model name deployment registered on the vLLM server")
    parser.add_argument("--template", choices=["mistral", "qwen", "glm", "glm_think", "plain"], default="mistral", help="Chat template syntax styling framework")  # V2: glm, glm_think, plain
    parser.add_argument("--port", type=int, default=8000, help="Port where the vLLM OpenAI server is running")
    parser.add_argument("--debug", action="store_true", help="Run one example, print the raw prompt and model output, and do not save results")
    parser.add_argument("--out-dir", help="V2: write outputs here (<out-dir>/<model folder>/...) instead of next to the inputs")
    args = parser.parse_args()

    print(f"🔌 Connecting to vLLM Engine at http://localhost:{args.port}/v1...")
    vllm_client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{args.port}/v1")

    try:
        served_models = [model_obj.id for model_obj in vllm_client.models.list().data]
        if args.model not in served_models:
            raise ValueError(
                f"\n\n🛑 CRITICAL CONFIGURATION MISMATCH DETECTED:\n"
                f"  • Your vLLM backend is hosting: {served_models}\n"
                f"  • Your script execution parameter is: '{args.model}'\n\n"
                f"Execution blocked to prevent data cross-contamination!"
            )
        print(f"🛡️  Safety Guard Passed: Active vLLM endpoint matches '{args.model}'")
    except Exception as e:
        if isinstance(e, ValueError):
            raise e
        print(f"⚠️ Warning: Network exception while accessing vLLM metadata ({e}). Proceeding carefully...")

    SERVER = server_info(args.port)  # V3: context window (required), vLLM version, served model
    MAX_MODEL_LEN = SERVER["max_model_len"]
    print(f"V3: context window {MAX_MODEL_LEN} | vLLM {SERVER['vllm_version']} | served {SERVER['served_root']} | script md5 {SCRIPT_MD5}")

    print(f"📥 Loading tokenizer mapping configs from HuggingFace for framework: '{args.template.upper()}'...")

    # Secure tokenizers setup natively passing trust_remote_code to handle customized setups cleanly
    if args.template == "mistral" and ("mistral3" in args.model.lower() or "ministral" in args.model.lower()):
        tokenizer_obj = AutoTokenizer.from_pretrained(args.model, fix_mistral_regex=True, trust_remote_code=True)
    else:
        tokenizer_obj = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    TEKKEN = load_tekken(args.model)  # V2
    print(f"V2: token ids from {'Mistral tekken tokenizer' if TEKKEN is not None else 'the HF tokenizer'}")
    if not args.debug and (args.dir or args.input):
        write_run_metadata(args, SERVER)  # V3

    print("🚀 Pipeline validated. Executing benchmarks...")

    if args.dir:
        process_directory(args.dir, tokenizer_obj, vllm_client, args.model, args.template, debug=args.debug, out_dir=args.out_dir)
    elif args.input:
        file_input_path = Path(args.input)
        file_output_path = file_input_path.with_name(file_input_path.stem + "-with_baseline.jsonl")
        if args.out_dir:  # V2
            file_output_path = Path(args.out_dir) / file_input_path.parent.name / file_output_path.name
        process_file(file_input_path, file_output_path, tokenizer_obj, vllm_client, args.model, args.template, debug=args.debug)
    else:
        print("Error: Please provide either --input or --dir execution target flags.")
