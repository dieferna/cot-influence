"""legacy_bridge.py - makes cross_results_v8 look like the old "normalized_results" rows the
original fig*.py plotting scripts were written against, so those scripts can run UNCHANGED except
for their data-loading function.

Why this exists
----------------
The old scripts read a directory of *.jsonl with rows that already carried precomputed
`is_answer_correct` / `is_baseline_correct` booleans, a `condition` in {"baseline","self","cross"},
`target_model_alias` / `source_model_alias`, `style_idx`, and `lang`. That "normalized_results"
step no longer exists (and was built on the buggy v7 cross data). cross_results_v8 (produced by
cross_cots_new_v8.py off the baseline_v3.py reruns) has the raw rows instead. This module recomputes
the same two booleans with the SETTLED answer-reading rules (see analysis_v1.py's docstring:
last-closed-\\boxed{} only, no fallback scan; baseline = greedy only; invalid counts as wrong;
too-long / question-excluded rows are dropped, not counted as wrong) and yields rows in the old
shape, so every fig*.py script keeps its own grouping/plotting code byte-for-byte.

Model attributes
----------------
The old scripts guessed family/size/thinker-type from substrings in target_model_alias (e.g.
'7b' in alias -> Small). That is fragile against the new, real aliases (e.g. 'qwen3_8b' with an
underscore, which doesn't match a 'qwen3-8b' keyword some scripts special-cased). Instead of
patching each script's regex, MODEL_ATTRS below gives the exact mapping straight from Table I, so
every script gets the same correct classification regardless of separator quirks. This is the one
piece of real "data" in this file; everything else is mechanical re-derivation of the two booleans.
"""
import glob
import json
import os
import re
import sys
import importlib.util

import pandas as pd

# ---------------------------------------------------------------------------
# Model attributes, straight from Table I of the paper. (family, size, thinker-type, display name)
# ---------------------------------------------------------------------------
MODEL_ATTRS = {
    "Qwen_Qwen2.5-7B-Instruct":                      ("Qwen", "Small", "Instruct", "QWEN-7-NT"),
    "qwen3_8b":                                      ("Qwen", "Small", "Thinker", "QWEN-8-T"),
    "qwen3_30b_a3b_instruct":                        ("Qwen", "Large", "Instruct", "QWEN-30-NT"),
    "qwen3_30b_a3b_thinking":                        ("Qwen", "Large", "Thinker", "QWEN-30-T"),
    "mistralai_Mistral-7B-Instruct-v0.2":             ("Mistral", "Small", "Instruct", "MISTRAL-7-NT"),
    "ministral_8b_reasoning":                         ("Mistral", "Small", "Thinker", "MISTRAL-8-T"),
    "mistralai_Mistral-Small-3.2-24B-Instruct-2506":  ("Mistral", "Large", "Instruct", "MISTRAL-24-NT"),
    "magistral_small_2506":                           ("Mistral", "Large", "Thinker", "MISTRAL-24-T"),
    # not in the submitted paper; left out if INCLUDE_NEW_MODELS=0 (see below).
    "allenai_OLMoE-1B-7B-0125-Instruct":               ("OLMoE", "Small", "Instruct", "OLMOE-7-NT"),
    "glm45_air_think":                                 ("GLM", "Large", "Thinker", "GLM-106-T"),
    "glm45_air_nothink":                               ("GLM", "Large", "Instruct", "GLM-106-NT"),
}
ORIGINAL_8_MODELS = [m for m, v in MODEL_ATTRS.items() if v[0] in ("Qwen", "Mistral")]
# Family order used by the family-based figures (fig3 affinity, fig6 language): paper families first.
FAMILY_ORDER = ["Qwen", "Mistral", "GLM", "OLMoE"]
ORIGINAL_5_DATASETS = ["logiqa2", "cais/mmlu", "openai/gsm8k", "deepmind_math", "bstee615/diversevul"]

# Table I order (family, then size ascending within family), then the new models - used for fig8's
# x-axis, which the original script left to whatever order the raw aliases happened to sort in.
# fig8 keeps only the names actually present in the data, so this list is safe in both modes.
TARGET_ORDER_DISPLAY = [v[3] for v in MODEL_ATTRS.values()]

# OLMoE / GLM-think / GLM-nothink and CleanVul are in the figures by default (the revised paper's scope).
# Set INCLUDE_NEW_MODELS=0 / INCLUDE_NEW_DATASETS=0 in the environment for the submitted paper's scope
# (8 models, 5 datasets).
INCLUDE_NEW_MODELS = os.environ.get("INCLUDE_NEW_MODELS", "1") == "1"
INCLUDE_NEW_DATASETS = os.environ.get("INCLUDE_NEW_DATASETS", "1") == "1"


# ---------------------------------------------------------------------------
# Two versions of every figure (one run writes both):
#   invalid_wrong - every row; an invalid answer counts as wrong (what the submitted paper did)
#   valid_only    - only rows where the answer without CoT AND the answer with CoT are both valid
# ---------------------------------------------------------------------------
MODES = ("invalid_wrong", "valid_only")
MODE_TEXT = {"invalid_wrong": "invalid answers counted as wrong",
             "valid_only": "only rows where both answers are valid"}


def out_name(filename, mode):
    """'figure.png' -> 'figure_invalid_wrong.png' / 'figure_valid_only.png'"""
    root, ext = os.path.splitext(filename)
    return f"{root}_{mode}{ext}"


def title_suffix(mode):
    return f"\n({MODE_TEXT[mode]})"


def get_domain(dataset_name):
    s = str(dataset_name).lower()
    if 'gsm8k' in s or 'deepmind_math' in s: return 'Math'
    if 'logiqa' in s or 'mmlu' in s: return 'Logic'
    if 'diversevul' in s or 'cleanvul' in s: return 'Code'
    return 'Other'


# per-dataset figures: order and display names
DATASET_ORDER = ["openai/gsm8k", "deepmind_math", "logiqa2", "cais/mmlu",
                 "bstee615/diversevul", "yikun-li/CleanVul", "cleanvul"]
DATASET_DISPLAY = {"openai/gsm8k": "GSM8K", "deepmind_math": "DeepMind Math", "logiqa2": "LogiQA 2.0",
                   "cais/mmlu": "MMLU", "bstee615/diversevul": "DiverseVul",
                   "yikun-li/CleanVul": "CleanVul", "cleanvul": "CleanVul"}


def get_model_attributes(alias):
    """Drop-in replacement for every fig*.py's own get_model_attributes(alias)."""
    v = MODEL_ATTRS.get(alias)
    if v is None:
        return None, None, None
    family, size, mtype, _display = v
    return family, size, mtype


def display_name(alias):
    v = MODEL_ATTRS.get(alias)
    return v[3] if v else alias


def _load_baseline_module(script_path):
    spec = importlib.util.spec_from_file_location("b3", script_path)
    b3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b3)
    return b3


_BOX = re.compile(r"boxed\{(.*?)\}", re.DOTALL | re.IGNORECASE)


def _read_box(b3, completion, ds):
    if completion is None:
        return None
    boxes = _BOX.findall("\\boxed{" + completion)
    return b3.clean_answer(boxes[-1].strip(), ds) if boxes else None


def _judge(b3, ans, ds, real):
    if ans is None:
        return False, False
    return b3.judge_answer(ans, real, ds)


def _changed(b3, a, b, ds):
    if a is None or b is None:
        return (a is None) != (b is None)
    return not b3.answers_match(a, str(b), ds)


_FRAMES = {}  # in-memory cache: one read of the data per run, however many figures use it


def load_frame(cross_dir, mode="invalid_wrong"):
    """All rows as a DataFrame (a fresh copy each call, so scripts can add columns freely).
    mode='valid_only' keeps only rows where both the baseline and the injected answer are valid."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    key = (os.path.abspath(cross_dir), INCLUDE_NEW_MODELS, INCLUDE_NEW_DATASETS)
    if key not in _FRAMES:
        print(f"legacy_bridge: reading {cross_dir} (new models: {INCLUDE_NEW_MODELS}, "
              f"new datasets: {INCLUDE_NEW_DATASETS}) ...", file=sys.stderr)
        df = pd.DataFrame(load_legacy_rows(cross_dir))
        if df.empty:
            raise ValueError(f"No data loaded from {cross_dir}")
        _FRAMES[key] = df
    df = _FRAMES[key]
    if mode == "valid_only":
        df = df[df["is_baseline_valid"] & df["is_answer_valid"]]
    return df.copy()


def load_legacy_rows(cross_dir, baseline_script="baseline_v3.py",
                      include_new_models=None, include_new_datasets=None):
    """Yields dicts shaped like the old normalized_results rows:
    dataset_name, condition ('self'/'cross'), target_model_alias, source_model_alias,
    is_answer_correct, is_baseline_correct, style_idx, lang.

    Applies the settled rules: greedy-only baseline, last-closed-box reading, invalid = wrong,
    too-long / question-excluded rows dropped (not counted as wrong), matching analysis_v1.py.
    """
    if include_new_models is None:
        include_new_models = INCLUDE_NEW_MODELS
    if include_new_datasets is None:
        include_new_datasets = INCLUDE_NEW_DATASETS

    here = os.path.dirname(os.path.abspath(__file__))
    script_path = baseline_script if os.path.isabs(baseline_script) else os.path.join(here, baseline_script)
    b3 = _load_baseline_module(script_path)

    allowed_models = None if include_new_models else set(ORIGINAL_8_MODELS)
    allowed_datasets = None if include_new_datasets else set(ORIGINAL_5_DATASETS)

    for path in sorted(glob.glob(os.path.join(cross_dir, "cross_cot_results_*.jsonl"))):
        base = {}  # (ds, qid, round) -> (answer, valid, correct) or None if excluded
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = sys.intern(r["target_model_alias"])
            if allowed_models is not None and t not in allowed_models:
                continue
            ds = sys.intern(r["dataset_name"])
            if allowed_datasets is not None and ds not in allowed_datasets:
                continue
            qid, rnd = r["question_id"], r["target_round"]
            real = str(r.get("real_answer", "")).strip()

            if r["condition"] == "baseline":
                b = r["baseline"]
                outs = b.get("attempt_outputs") or []
                greedy = outs[0]["raw_output"] if outs else None
                if greedy is None:
                    base[(ds, qid, rnd)] = None  # prompt didn't fit: whole question excluded
                    continue
                ans = _read_box(b3, greedy, ds)
                v, c = _judge(b3, ans, ds, real)
                base[(ds, qid, rnd)] = (v, c, ans if v else None)
                continue

            if allowed_models is not None and r.get("source_model_alias") not in allowed_models:
                continue
            bq = base.get((ds, qid, rnd), "missing")
            if bq == "missing" or bq is None:
                continue  # injected row with no usable baseline for this question
            if r.get("raw_output") is None:
                continue  # too-long / generation error: excluded, not counted as wrong

            base_valid, base_correct, base_answer = bq
            ans = _read_box(b3, r["raw_output"], ds)
            inj_valid, inj_correct = _judge(b3, ans, ds, real)
            inj_answer = ans if inj_valid else None

            # the source's own answer (from its CoT), counted only if it passes the same cleaning and
            # validity rules as every other answer
            sa = r.get("source_answer")
            sa = b3.clean_answer(sa, ds) if isinstance(sa, str) else None
            src_valid, src_correct = _judge(b3, sa, ds, real) if sa is not None else (False, False)
            follows = bool(src_valid and inj_answer is not None and b3.answers_match(inj_answer, str(sa), ds))
            had_it = bool(src_valid and base_answer is not None and b3.answers_match(base_answer, str(sa), ds))

            yield {
                "dataset_name": ds,
                "condition": sys.intern(r["condition"]),  # 'self' or 'cross'
                "target_model_alias": t,
                "source_model_alias": sys.intern(r.get("source_model_alias") or ""),
                "is_answer_correct": inj_correct,
                "is_baseline_correct": base_correct,
                "is_answer_valid": inj_valid,
                "is_baseline_valid": base_valid,
                # answers as read (None = invalid); used by the Fig. 2 script for "answers that change"
                "answer": inj_answer,
                "baseline_answer": base_answer,
                # did the answer change vs. the greedy baseline? (invalid counts as an answer of its
                # own: invalid->valid, valid->invalid and value changes count; invalid->invalid doesn't)
                "answer_changed": _changed(b3, base_answer, inj_answer, ds),
                # the source's answer and whether the target ends up with it (new figures)
                "source_answer_valid": src_valid,
                "source_answer_correct": src_correct,
                "follows_source": follows,          # answer with the CoT == source's answer
                "baseline_had_source": had_it,      # answer without the CoT == source's answer
                "style_idx": r.get("style_idx"),
                "lang": sys.intern(r["lang"]) if r.get("lang") else None,
                # which question (for exports that pair answers across languages; the figures don't use it)
                "question_id": qid,
                "target_round": rnd,
            }
