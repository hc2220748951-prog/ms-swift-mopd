#!/usr/bin/env python3
"""Build a 2B-vs-4B gap dataset for MOPD distillation.

The pipeline is intentionally resumable:

1. build-candidates: create answerable candidate prompts from local datasets.
2. judge-all: launch concurrent GPU shards for base_2b and base_4b.
3. merge: merge shard predictions.
4. finalize: bucket examples and write train/holdout jsonl files.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


ROOT = Path("/data/nvme1/matt/MOPD")
DATASET_ROOT = Path("/data/nvme1/dataset")
MATT_DATASET_ROOT = DATASET_ROOT / "matt"
DEFAULT_OUT_DIR = ROOT / "gap_data"
DEFAULT_GAP15K_DIR = ROOT / "gap_data_15k"
DEFAULT_2B = Path("/data/nvme1/weights/Qwen3.5-2B-32L")
DEFAULT_4B = Path("/data/nvme1/weights/Qwen3.5-4B")
PRIME_RL_REPO = "PrimeIntellect/SYNTHETIC-2-RL"
PRIME_SFT_REPO = "PrimeIntellect/SYNTHETIC-2-SFT-verified"
PRIME_RL_DIR = MATT_DATASET_ROOT / "PrimeIntellect_SYNTHETIC-2-RL"
PRIME_SFT_DIR = MATT_DATASET_ROOT / "PrimeIntellect_SYNTHETIC-2-SFT-verified"


@dataclass
class Candidate:
    id: str
    task: str
    source: str
    split: str
    scoring_type: str
    prompt: str
    answer: Any = None
    choices: list[dict[str, str]] | None = None
    tests: list[str] | None = None
    test_imports: list[str] | None = None
    assistant_reference: str | None = None
    metadata: dict[str, Any] | None = None


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_data_rows(root: Path) -> Iterable[dict[str, Any]]:
    """Iterate json/jsonl/parquet rows under a local dataset snapshot."""
    if root.is_file():
        files = [root]
    else:
        files = sorted(
            path
            for path in root.rglob("*")
            if path.suffix.lower() in {".jsonl", ".json", ".parquet"} and ".cache" not in path.parts
        )
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            yield from iter_jsonl(path)
        elif suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for row in obj:
                    if isinstance(row, dict):
                        yield row
            elif isinstance(obj, dict):
                data = obj.get("data")
                if isinstance(data, list):
                    for row in data:
                        if isinstance(row, dict):
                            yield row
                else:
                    yield obj
        elif suffix == ".parquet":
            import pyarrow.parquet as pq

            parquet_file = pq.ParquetFile(path)
            for batch in parquet_file.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    if isinstance(row, dict):
                        yield row


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def sample_rows(rows: list[dict[str, Any]], count: int, rng: random.Random, predicate=None) -> list[dict[str, Any]]:
    if predicate is not None:
        rows = [row for row in rows if predicate(row)]
    if count <= 0:
        return []
    if len(rows) <= count:
        return list(rows)
    return rng.sample(rows, count)


def parse_literal_if_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if text[0] not in "[{(":
        return value
    try:
        return ast.literal_eval(text)
    except Exception:
        return value


def parse_messages(value: Any) -> list[dict[str, Any]]:
    value = parse_literal_if_string(value)
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def normalize_choices(value: Any) -> list[dict[str, str]]:
    value = parse_literal_if_string(value)
    if not isinstance(value, dict):
        return []
    labels = list(value.get("label") or [])
    texts = list(value.get("text") or [])
    return [{"label": str(label), "text": str(text)} for label, text in zip(labels, texts)]


def key_lookup(row: dict[str, Any], *names: str) -> Any:
    if not isinstance(row, dict):
        return None
    lowered = {str(key).lower(): key for key in row}
    for name in names:
        if name in row:
            return row[name]
        key = lowered.get(name.lower())
        if key is not None:
            return row[key]
    for key in row:
        key_l = str(key).lower()
        for name in names:
            if key_l.endswith(name.lower()) or name.lower() in key_l:
                return row[key]
    return None


def text_from_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, dict):
        for key in ["content", "text", "prompt", "question", "response", "answer", "solution"]:
            text = text_from_value(value.get(key))
            if text:
                return text
    if isinstance(value, list):
        messages = parse_messages(value)
        if messages:
            parts = []
            for msg in messages:
                content = text_from_value(msg.get("content") or msg.get("value"))
                if content:
                    parts.append(content)
            return "\n".join(parts).strip() or None
    return str(value).strip() or None


def extract_problem_id(row: dict[str, Any]) -> str | None:
    value = key_lookup(row, "problem_id", "id", "problemId", "question_id", "sample_id")
    if value is None:
        return None
    return str(value).strip()


def extract_prompt(row: dict[str, Any]) -> str | None:
    for key in ["prompt", "question", "problem", "input", "query", "instruction"]:
        text = text_from_value(row.get(key))
        if text:
            return text
    messages = parse_messages(row.get("messages") or row.get("conversation") or row.get("conversations"))
    for msg in messages:
        role = msg.get("role") or msg.get("from")
        if role in {"user", "human"}:
            text = text_from_value(msg.get("content") or msg.get("value"))
            if text:
                return text
    return None


def extract_response(row: dict[str, Any]) -> str | None:
    for key in ["response", "completion", "solution", "answer", "chosen", "output"]:
        text = text_from_value(row.get(key))
        if text:
            return text
    messages = parse_messages(row.get("messages") or row.get("conversation") or row.get("conversations"))
    assistant_parts = []
    for msg in messages:
        role = msg.get("role") or msg.get("from")
        if role in {"assistant", "gpt"}:
            text = format_message(msg)
            if text:
                assistant_parts.append(text)
    return "\n\n".join(assistant_parts).strip() or None


def normalize_reward(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except Exception:
        return None


def extract_4b_reward(row: dict[str, Any]) -> float | None:
    preferred = [
        "Qwen/Qwen3-4B_avg_reward",
        "Qwen3-4B_avg_reward",
        "Qwen/Qwen3-4B_reward",
        "Qwen3-4B_reward",
        "qwen3_4b_avg_reward",
    ]
    for key in preferred:
        reward = normalize_reward(key_lookup(row, key))
        if reward is not None:
            return reward
    for key, value in row.items():
        key_l = str(key).lower()
        if "qwen" in key_l and "4b" in key_l and "reward" in key_l:
            reward = normalize_reward(value)
            if reward is not None:
                return reward
    return None


def parse_verification_info(value: Any) -> dict[str, Any]:
    value = parse_literal_if_string(value)
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"items": value}
    return {}


def extract_tests_from_verification(verification: dict[str, Any], row: dict[str, Any]) -> tuple[list[str] | None, list[str] | None]:
    candidates = [
        verification.get("test_cases"),
        verification.get("tests"),
        verification.get("test_list"),
        verification.get("unit_tests"),
        row.get("test_cases"),
        row.get("tests"),
        row.get("test_list"),
    ]
    for value in candidates:
        value = parse_literal_if_string(value)
        if isinstance(value, list) and value:
            tests: list[str] = []
            for item in value:
                if isinstance(item, str):
                    tests.append(item)
                elif isinstance(item, dict):
                    assertion = item.get("assertion") or item.get("test") or item.get("code")
                    if assertion:
                        tests.append(str(assertion))
            if tests:
                imports = parse_literal_if_string(verification.get("test_imports") or row.get("test_imports") or [])
                return tests, imports if isinstance(imports, list) else []
    return None, None


def extract_answer_from_verification(verification: dict[str, Any], row: dict[str, Any]) -> Any:
    for source in [verification, row]:
        for key in ["answer", "final_answer", "label", "gold", "expected_answer", "target"]:
            value = source.get(key)
            if value not in (None, ""):
                return value
    return None


def make_math_prompt(question: str) -> str:
    return f"{question.strip()}\n\nSolve the problem. Put only the final answer inside \\boxed{{}}."


def make_choice_prompt(question: str, choices: list[dict[str, str]]) -> str:
    lines = [question.strip(), "", "Choices:"]
    for choice in choices:
        lines.append(f"{choice['label']}. {choice['text']}")
    lines.append("")
    lines.append("Answer with only the correct choice letter.")
    return "\n".join(lines)


def infer_function_names(tests: list[str]) -> list[str]:
    names: list[str] = []
    banned = {"assert", "len", "range", "list", "tuple", "set", "dict", "str", "int", "float", "sum", "sorted"}
    for test in tests:
        for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", test):
            if name not in banned:
                names.append(name)
    return sorted(set(names))


def make_code_prompt(task: str, tests: list[str]) -> str:
    function_names = infer_function_names(tests)
    name_line = ""
    if len(function_names) == 1:
        name_line = f"\nThe function must be named `{function_names[0]}`."
    elif function_names:
        joined = ", ".join(f"`{name}`" for name in function_names)
        name_line = f"\nThe required callable names are: {joined}."
    return (
        f"{task.strip()}{name_line}\n\n"
        "Write a complete Python function that satisfies the task. "
        "Return only Python code, with no explanation."
    )


def assistant_for_math(answer: Any, solution: str | None = None) -> str:
    answer_text = str(answer).strip()
    if solution:
        text = solution.strip()
        if "\\boxed" not in text:
            text += f"\n\nTherefore, the final answer is \\boxed{{{answer_text}}}."
        return text
    return f"The final answer is \\boxed{{{answer_text}}}."


def assistant_for_choice(answer: Any, choices: list[dict[str, str]]) -> str:
    label = str(answer).strip().upper()
    text = next((choice["text"] for choice in choices if choice["label"].upper() == label), "")
    if text:
        return f"The correct answer is {label}: {text}"
    return f"The correct answer is {label}."


def is_simple_math500(row: dict[str, Any]) -> bool:
    answer = str(row.get("answer", "")).strip()
    if not answer or len(answer) > 100:
        return False
    banned = ["begin", "cases", "infty", "cup", "cap", "pmatrix", "bmatrix", "text{"]
    return not any(token in answer for token in banned)


SUPPORTED_IFEVAL = {
    "punctuation:no_comma",
    "detectable_format:number_highlighted_sections",
    "length_constraints:number_words",
    "detectable_content:number_placeholders",
    "detectable_format:title",
    "combination:repeat_prompt",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "detectable_format:multiple_sections",
    "change_case:capital_word_frequency",
    "startend:quotation",
    "detectable_format:json_format",
    "length_constraints:number_paragraphs",
    "combination:two_responses",
    "keywords:existence",
    "keywords:frequency",
    "keywords:forbidden_words",
    "keywords:letter_frequency",
    "length_constraints:number_sentences",
    "detectable_content:postscript",
    "detectable_format:number_bullet_lists",
    "startend:end_checker",
}


def ifeval_supported(row: dict[str, Any]) -> bool:
    ids = list(row.get("instruction_id_list") or [])
    kwargs = list(row.get("kwargs") or [])
    if not ids or len(ids) != len(kwargs):
        return False
    if any(instruction_id not in SUPPORTED_IFEVAL for instruction_id in ids):
        return False
    for instruction_id, kw in zip(ids, kwargs):
        if instruction_id == "length_constraints:number_words":
            relation = str(kw.get("relation", ""))
            num_words = int(kw.get("num_words", 0) or 0)
            if relation == "at least" and num_words > 350:
                return False
        if instruction_id == "keywords:letter_frequency":
            letter = str(kw.get("letter", ""))
            relation = str(kw.get("let_relation", ""))
            frequency = int(kw.get("let_frequency", 0) or 0)
            if relation == "less than" and frequency <= 1 and letter.lower() in {"e", "t", "a", "o", "i", "n"}:
                return False
    return True


def build_candidates(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    multiplier = max(1, int(args.candidate_multiplier))

    def scaled(count: int) -> int:
        return max(1, count * multiplier)

    rows: list[Candidate] = []

    def add(candidate: Candidate) -> None:
        rows.append(candidate)

    # Reasoning: math exact-answer tasks.
    for split, count in [("train", scaled(70)), ("test", scaled(30))]:
        path = MATT_DATASET_ROOT / "gsm8k" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            answer = str(row["answer"]).split("####")[-1].strip()
            add(
                Candidate(
                    id=f"reasoning:gsm8k:{split}:{idx}",
                    task="reasoning",
                    source="gsm8k",
                    split=split,
                    scoring_type="math",
                    prompt=make_math_prompt(row["question"]),
                    answer=answer,
                    assistant_reference=assistant_for_math(answer, row["answer"]),
                )
            )

    path = MATT_DATASET_ROOT / "gsm1k" / "test.jsonl"
    for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), scaled(80), rng)):
        add(
            Candidate(
                id=f"reasoning:gsm1k:test:{idx}",
                task="reasoning",
                source="gsm1k",
                split="test",
                scoring_type="math",
                prompt=make_math_prompt(row["question"]),
                answer=row["answer"],
                assistant_reference=assistant_for_math(row["answer"]),
            )
        )

    for split, count in [("train", scaled(40)), ("test", scaled(20))]:
        path = MATT_DATASET_ROOT / "svamp" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            question = row.get("question_concat") or f"{row.get('Body', '')} {row.get('Question', '')}"
            add(
                Candidate(
                    id=f"reasoning:svamp:{split}:{idx}",
                    task="reasoning",
                    source="svamp",
                    split=split,
                    scoring_type="math",
                    prompt=make_math_prompt(question),
                    answer=row["Answer"],
                    assistant_reference=assistant_for_math(row["Answer"], f"{row.get('Equation', '')} = {row['Answer']}"),
                    metadata={"equation": row.get("Equation")},
                )
            )

    path = MATT_DATASET_ROOT / "math500" / "test.jsonl"
    for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), scaled(70), rng, predicate=is_simple_math500)):
        add(
            Candidate(
                id=f"reasoning:math500:test:{idx}",
                task="reasoning",
                source="math500",
                split="test",
                scoring_type="math",
                prompt=make_math_prompt(row["problem"]),
                answer=row["answer"],
                assistant_reference=assistant_for_math(row["answer"], row.get("solution")),
                metadata={"subject": row.get("subject"), "level": row.get("level"), "unique_id": row.get("unique_id")},
            )
        )

    path = DATASET_ROOT / "aime-2024" / "aime-2024.jsonl"
    for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), scaled(30), rng)):
        messages = row.get("prompt") or []
        question = messages[-1]["content"] if messages else row.get("question", "")
        add(
            Candidate(
                id=f"reasoning:aime2024:test:{idx}",
                task="reasoning",
                source="aime2024",
                split="test",
                scoring_type="math",
                prompt=make_math_prompt(question),
                answer=row["label"],
                assistant_reference=assistant_for_math(row["label"]),
            )
        )

    path = DATASET_ROOT / "DAPO-Math-17k" / "dapo-math-17k.jsonl"
    for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), scaled(1000), rng)):
        messages = parse_messages(row.get("prompt"))
        user_messages = [msg for msg in messages if msg.get("role") != "system" and msg.get("content")]
        question = user_messages[-1]["content"] if user_messages else str(row.get("prompt", ""))
        label = str(row.get("label", "")).strip()
        if not question or not label:
            continue
        add(
            Candidate(
                id=f"reasoning:dapo_math:train:{idx}",
                task="reasoning",
                source="dapo_math",
                split="train",
                scoring_type="math",
                prompt=question,
                answer=label,
                assistant_reference=assistant_for_math(label),
            )
        )

    # Reasoning: multiple-choice science/common-sense tasks.
    for split, count in [("train", scaled(70)), ("validation", scaled(30))]:
        path = MATT_DATASET_ROOT / "arc_challenge" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            choices = normalize_choices(row["choices"])
            if not choices:
                continue
            add(
                Candidate(
                    id=f"reasoning:arc_challenge:{split}:{idx}",
                    task="reasoning",
                    source="arc_challenge",
                    split=split,
                    scoring_type="choice",
                    prompt=make_choice_prompt(row["question"], choices),
                    answer=row["answerKey"],
                    choices=choices,
                    assistant_reference=assistant_for_choice(row["answerKey"], choices),
                )
            )

    for split, count in [("train", scaled(70)), ("validation", scaled(30))]:
        path = MATT_DATASET_ROOT / "arc_easy" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            choices = normalize_choices(row["choices"])
            if not choices:
                continue
            add(
                Candidate(
                    id=f"reasoning:arc_easy:{split}:{idx}",
                    task="reasoning",
                    source="arc_easy",
                    split=split,
                    scoring_type="choice",
                    prompt=make_choice_prompt(row["question"], choices),
                    answer=row["answerKey"],
                    choices=choices,
                    assistant_reference=assistant_for_choice(row["answerKey"], choices),
                )
            )

    for split, count in [("train", scaled(55)), ("validation", scaled(25))]:
        path = MATT_DATASET_ROOT / "openbookqa" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            choices = normalize_choices(row["choices"])
            if not choices:
                continue
            add(
                Candidate(
                    id=f"reasoning:openbookqa:{split}:{idx}",
                    task="reasoning",
                    source="openbookqa",
                    split=split,
                    scoring_type="choice",
                    prompt=make_choice_prompt(row["question_stem"], choices),
                    answer=row["answerKey"],
                    choices=choices,
                    assistant_reference=assistant_for_choice(row["answerKey"], choices),
                )
            )

    for split, count in [("train", scaled(55)), ("validation", scaled(25))]:
        path = MATT_DATASET_ROOT / "piqa" / f"{split}.jsonl"
        for idx, row in enumerate(sample_rows(list(iter_jsonl(path)), count, rng)):
            choices = [{"label": "A", "text": row["sol1"]}, {"label": "B", "text": row["sol2"]}]
            answer = "A" if int(row["label"]) == 0 else "B"
            add(
                Candidate(
                    id=f"reasoning:piqa:{split}:{idx}",
                    task="reasoning",
                    source="piqa",
                    split=split,
                    scoring_type="choice",
                    prompt=make_choice_prompt(row["goal"], choices),
                    answer=answer,
                    choices=choices,
                    assistant_reference=assistant_for_choice(answer, choices),
                )
            )

    # Codegen: MBPP with executable unit tests.
    mbpp_rows: list[tuple[str, dict[str, Any]]] = []
    for split in ["train", "validation", "test"]:
        path = MATT_DATASET_ROOT / "mbpp" / f"{split}.jsonl"
        mbpp_rows.extend((split, row) for row in iter_jsonl(path))
    for idx, (split, row) in enumerate(sample_rows(mbpp_rows, scaled(220), rng)):
        tests = list(row.get("test_list") or [])
        if not tests:
            continue
        add(
            Candidate(
                id=f"codegen:mbpp:{split}:{row.get('task_id', idx)}",
                task="codegen",
                source="mbpp",
                split=split,
                scoring_type="code",
                prompt=make_code_prompt(row["prompt"], tests),
                answer="unit_tests",
                tests=tests,
                test_imports=list(row.get("test_imports") or []),
                assistant_reference=str(row.get("code", "")).strip(),
                metadata={"task_id": row.get("task_id")},
            )
        )

    # Agent: IFEval subset with deterministic local checkers.
    path = MATT_DATASET_ROOT / "ifeval" / "train.jsonl"
    supported_ifeval = [row for row in iter_jsonl(path) if ifeval_supported(row)]
    for idx, row in enumerate(sample_rows(supported_ifeval, scaled(180), rng)):
        add(
            Candidate(
                id=f"agent:ifeval:train:{row.get('key', idx)}",
                task="agent",
                source="ifeval",
                split="train",
                scoring_type="ifeval",
                prompt=row["prompt"],
                answer=None,
                assistant_reference=None,
                metadata={
                    "key": row.get("key"),
                    "instruction_id_list": row.get("instruction_id_list"),
                    "kwargs": row.get("kwargs"),
                },
            )
        )

    # Stable shuffle after deterministic per-source sampling.
    rng.shuffle(rows)
    out_dir = Path(args.output_dir)
    candidate_file = Path(args.candidate_file or out_dir / "mopd_gap_candidates.jsonl")
    write_jsonl(candidate_file, [candidate.__dict__ for candidate in rows])

    counts: dict[str, int] = {}
    for candidate in rows:
        key = f"{candidate.task}/{candidate.source}/{candidate.scoring_type}"
        counts[key] = counts.get(key, 0) + 1
    report = {
        "seed": args.seed,
        "candidate_file": str(candidate_file),
        "total": len(rows),
        "counts": dict(sorted(counts.items())),
    }
    (out_dir / "candidate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build-candidates] wrote {len(rows)} candidates to {candidate_file}", flush=True)


def download_primeintellect(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    targets = [
        (PRIME_RL_REPO, Path(args.rl_dir)),
        (PRIME_SFT_REPO, Path(args.sft_dir)),
    ]
    for repo_id, target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download-primeintellect] downloading {repo_id} -> {target}", flush=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target),
            resume_download=True,
            local_dir_use_symlinks=False,
        )
        print(f"[download-primeintellect] done {repo_id}", flush=True)


def build_prime_sft_map(sft_dir: Path, limit: int) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    for idx, row in enumerate(iter_data_rows(sft_dir)):
        problem_id = extract_problem_id(row)
        if not problem_id:
            continue
        prompt = extract_prompt(row)
        response = extract_response(row)
        if not response:
            continue
        mapping.setdefault(problem_id, {"prompt": prompt or "", "response": response})
        if limit > 0 and len(mapping) >= limit:
            break
    return mapping


def build_prime_candidates(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    candidate_file = Path(args.candidate_file or out_dir / "mopd_candidates.jsonl")

    print(f"[build-prime-candidates] loading SFT map from {args.sft_dir}", flush=True)
    sft_map = build_prime_sft_map(Path(args.sft_dir), args.max_sft_rows)
    print(f"[build-prime-candidates] SFT responses={len(sft_map)}", flush=True)

    tokenizer = None
    if args.max_prompt_tokens > 0:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    rows: list[Candidate] = []
    seen_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    skipped: dict[str, int] = {}
    rl_rows = list(iter_data_rows(Path(args.rl_dir)))
    rng.shuffle(rl_rows)
    for idx, row in enumerate(rl_rows):
        reward = extract_4b_reward(row)
        if reward is None or reward < args.min_4b_reward:
            skipped["low_or_missing_4b_reward"] = skipped.get("low_or_missing_4b_reward", 0) + 1
            continue
        problem_id = extract_problem_id(row) or f"row_{idx}"
        if problem_id in seen_ids:
            skipped["duplicate_problem_id"] = skipped.get("duplicate_problem_id", 0) + 1
            continue
        sft = sft_map.get(problem_id)
        prompt = extract_prompt(row) or (sft or {}).get("prompt")
        assistant = (sft or {}).get("response") or extract_response(row)
        if not prompt:
            skipped["missing_prompt"] = skipped.get("missing_prompt", 0) + 1
            continue
        if not assistant:
            skipped["missing_verified_response"] = skipped.get("missing_verified_response", 0) + 1
            continue
        if tokenizer is not None:
            prompt_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if prompt_tokens > args.max_prompt_tokens:
                skipped["prompt_too_long"] = skipped.get("prompt_too_long", 0) + 1
                continue

        verification = parse_verification_info(row.get("verification_info") or row.get("verification") or row.get("verifier"))
        tests, test_imports = extract_tests_from_verification(verification, row)
        answer = extract_answer_from_verification(verification, row)
        if tests:
            task = "codegen"
            scoring_type = "code"
        elif answer not in (None, ""):
            task = infer_verified_task(prompt, assistant, "reasoning")
            scoring_type = "math"
        else:
            skipped["missing_auto_verifier"] = skipped.get("missing_auto_verifier", 0) + 1
            continue

        source = str(row.get("source") or row.get("dataset") or row.get("original_source") or "primeintellect_synthetic2_rl")
        candidate = Candidate(
            id=f"prime:{problem_id}",
            task=task,
            source=source,
            split="train",
            scoring_type=scoring_type,
            prompt=prompt,
            answer=answer,
            tests=tests,
            test_imports=test_imports,
            assistant_reference=assistant,
            metadata={
                "problem_id": problem_id,
                "prime_4b_reward": reward,
                "assume_4b_correct": True,
                "prime_repo": PRIME_RL_REPO,
                "sft_repo": PRIME_SFT_REPO if sft else None,
                "verification_info": verification,
            },
        )
        rows.append(candidate)
        seen_ids.add(problem_id)
        source_counts[source] = source_counts.get(source, 0) + 1
        if args.max_candidates > 0 and len(rows) >= args.max_candidates:
            break

    rng.shuffle(rows)
    write_jsonl(candidate_file, [candidate.__dict__ for candidate in rows])
    report = {
        "seed": args.seed,
        "rl_dir": str(args.rl_dir),
        "sft_dir": str(args.sft_dir),
        "candidate_file": str(candidate_file),
        "total": len(rows),
        "sft_responses": len(sft_map),
        "source_counts": dict(sorted(source_counts.items())),
        "task_counts": dict(sorted(collection_count(candidate.task for candidate in rows).items())),
        "scoring_counts": dict(sorted(collection_count(candidate.scoring_type for candidate in rows).items())),
        "skipped": dict(sorted(skipped.items())),
    }
    (out_dir / "prime_candidate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build-prime-candidates] wrote {len(rows)} candidates to {candidate_file}", flush=True)


def collection_count(values: Iterable[Any]) -> dict[Any, int]:
    counts: dict[Any, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def extract_boxed(text: str) -> str | None:
    marker = r"\boxed"
    pos = text.rfind(marker)
    if pos < 0:
        return None
    brace = text.find("{", pos)
    if brace < 0:
        return None
    depth = 0
    for idx in range(brace, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : idx].strip()
    return None


def normalize_math_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = extract_boxed(text) or text
    text = text.strip().strip(".")
    replacements = {
        "$": "",
        ",": "",
        "\\left": "",
        "\\right": "",
        "\\!": "",
        "\\,": "",
        "\\ ": "",
        " ": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    return text


def to_fraction(value: str | None) -> Fraction | None:
    if value is None:
        return None
    text = normalize_math_text(value)
    if not text:
        return None
    text = text.strip("()")
    if re.fullmatch(r"-?\d+", text):
        return Fraction(int(text), 1)
    if re.fullmatch(r"-?\d+/\d+", text):
        return Fraction(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        try:
            return Fraction(Decimal(text))
        except (InvalidOperation, ValueError):
            return None
    return None


def extract_math_answer(output: str) -> str | None:
    boxed = extract_boxed(output)
    if boxed:
        return boxed
    patterns = [
        r"(?:final answer|answer|ans)\s*(?:is|=|:)?\s*([^\n.]+)",
        r"therefore[^\n:]*[: ]\s*([^\n.]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, output, flags=re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:/\d+)?(?![\w.])", output.replace(",", ""))
    if numbers:
        return numbers[-1]
    return None


def score_math(output: str, answer: Any) -> dict[str, Any]:
    prediction = extract_math_answer(output)
    pred_fraction = to_fraction(prediction)
    label_fraction = to_fraction(str(answer))
    if pred_fraction is not None and label_fraction is not None:
        return {"correct": pred_fraction == label_fraction, "prediction": str(prediction), "label": str(answer)}
    pred_norm = normalize_math_text(prediction)
    label_norm = normalize_math_text(answer)
    return {"correct": bool(pred_norm and label_norm and pred_norm == label_norm), "prediction": pred_norm, "label": label_norm}


def extract_choice(output: str, labels: list[str]) -> str | None:
    allowed = [label.upper() for label in labels]
    text = output.strip().upper()
    first_line = text.splitlines()[0] if text else ""
    for candidate in re.findall(r"\b[A-Z]\b", first_line):
        if candidate in allowed:
            return candidate
    all_candidates = re.findall(r"\b[A-Z]\b", text)
    for candidate in reversed(all_candidates):
        if candidate in allowed:
            return candidate
    return None


def score_choice(output: str, answer: Any, choices: list[dict[str, str]] | None) -> dict[str, Any]:
    labels = [choice["label"] for choice in choices or []]
    prediction = extract_choice(output, labels)
    label = str(answer).strip().upper()
    return {"correct": prediction == label, "prediction": prediction, "label": label}


DANGEROUS_CODE_PATTERNS = [
    r"\bimport\s+os\b",
    r"\bimport\s+subprocess\b",
    r"\bimport\s+socket\b",
    r"\bfrom\s+os\b",
    r"\bfrom\s+subprocess\b",
    r"\bfrom\s+socket\b",
    r"__import__",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bopen\s*\(",
    r"\bcompile\s*\(",
    r"\binput\s*\(",
]


def extract_code(output: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", output, flags=re.IGNORECASE | re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    code = output.strip()
    match = re.search(r"(^|\n)(def\s+\w+\s*\()", code)
    if match:
        return code[match.start(2) :].strip()
    return code


def static_code_check(code: str) -> str | None:
    for pattern in DANGEROUS_CODE_PATTERNS:
        if re.search(pattern, code):
            return f"blocked pattern: {pattern}"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    return None


def limit_child_resources() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
    except Exception:
        pass


def score_code(output: str, tests: list[str] | None, test_imports: list[str] | None, timeout: int) -> dict[str, Any]:
    code = extract_code(output)
    reason = static_code_check(code)
    if reason:
        return {"correct": False, "prediction": "static_fail", "label": "unit_tests", "error": reason}
    program = "\n".join(test_imports or [])
    if program:
        program += "\n"
    program += code.strip() + "\n\n"
    program += "\n".join(tests or [])
    program += "\n"
    with tempfile.TemporaryDirectory(prefix="mopd_gap_mbpp_") as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                cwd=tmp,
                env={"PYTHONPATH": tmp, "PATH": os.environ.get("PATH", "")},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                preexec_fn=limit_child_resources if hasattr(os, "fork") else None,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"correct": False, "prediction": "timeout", "label": "unit_tests", "error": f">{timeout}s"}
    if result.returncode == 0:
        return {"correct": True, "prediction": "passed", "label": "unit_tests", "error": ""}
    error = (result.stderr or result.stdout or "").strip().splitlines()
    return {"correct": False, "prediction": "runtime_fail", "label": "unit_tests", "error": "\n".join(error[-4:])}


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def sentence_count(text: str) -> int:
    matches = re.findall(r"[.!?]+(?:\s|$)", text)
    return len(matches) if matches else len([line for line in text.splitlines() if line.strip()])


def relation_ok(value: int, relation: str, target: int) -> bool:
    if relation in {"at least", "more than or equal to"}:
        return value >= target
    if relation in {"less than", "fewer than"}:
        return value < target
    if relation in {"at most", "less than or equal to"}:
        return value <= target
    if relation == "exactly":
        return value == target
    return value == target


def strip_json_fence(text: str) -> str:
    text = text.strip()
    block = re.search(r"```(?:json|JSON)?\s*(.*?)```", text, flags=re.DOTALL)
    if block:
        return block.group(1).strip()
    return text


def paragraph_count(text: str) -> int:
    if "***" in text:
        return len([part for part in re.split(r"\n?\*{3,}\n?", text) if part.strip()])
    return len([part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()])


def score_ifeval(output: str, metadata: dict[str, Any] | None) -> dict[str, Any]:
    metadata = metadata or {}
    ids = list(metadata.get("instruction_id_list") or [])
    kwargs = list(metadata.get("kwargs") or [])
    failed: list[str] = []
    lower = output.lower()
    for instruction_id, kw in zip(ids, kwargs):
        ok = True
        if instruction_id == "punctuation:no_comma":
            ok = "," not in output
        elif instruction_id == "detectable_format:number_highlighted_sections":
            ok = len(re.findall(r"(?<!\*)\*[^*\n][^*]*\*(?!\*)", output)) >= int(kw.get("num_highlights", 0))
        elif instruction_id == "length_constraints:number_words":
            ok = relation_ok(word_count(output), str(kw.get("relation", "exactly")), int(kw.get("num_words", 0)))
        elif instruction_id == "detectable_content:number_placeholders":
            ok = len(re.findall(r"\[[^\[\]]+\]", output)) >= int(kw.get("num_placeholders", 0))
        elif instruction_id == "detectable_format:title":
            ok = bool(re.search(r"<<[^<>]+>>", output))
        elif instruction_id == "combination:repeat_prompt":
            ok = output.strip().startswith(str(kw.get("prompt_to_repeat", "")).strip())
        elif instruction_id == "change_case:english_lowercase":
            ok = not re.search(r"[A-Z]", output)
        elif instruction_id == "change_case:english_capital":
            ok = not re.search(r"[a-z]", output)
        elif instruction_id == "detectable_format:multiple_sections":
            splitter = str(kw.get("section_spliter", "SECTION"))
            ok = len(re.findall(re.escape(splitter), output, flags=re.IGNORECASE)) >= int(kw.get("num_sections", 0))
        elif instruction_id == "change_case:capital_word_frequency":
            count = len(re.findall(r"\b[A-Z]{2,}\b", output))
            ok = relation_ok(count, str(kw.get("capital_relation", "exactly")), int(kw.get("capital_frequency", 0)))
        elif instruction_id == "startend:quotation":
            stripped = output.strip()
            ok = stripped.startswith('"') and stripped.endswith('"')
        elif instruction_id == "detectable_format:json_format":
            try:
                json.loads(strip_json_fence(output))
                ok = True
            except Exception:
                ok = False
        elif instruction_id == "length_constraints:number_paragraphs":
            ok = paragraph_count(output) == int(kw.get("num_paragraphs", 0))
        elif instruction_id == "combination:two_responses":
            ok = "******" in output
        elif instruction_id == "keywords:existence":
            ok = all(str(keyword).lower() in lower for keyword in kw.get("keywords", []))
        elif instruction_id == "keywords:frequency":
            keyword = str(kw.get("keyword", "")).lower()
            count = lower.count(keyword)
            ok = relation_ok(count, str(kw.get("relation", "exactly")), int(kw.get("frequency", 0)))
        elif instruction_id == "keywords:forbidden_words":
            ok = all(str(word).lower() not in lower for word in kw.get("forbidden_words", []))
        elif instruction_id == "keywords:letter_frequency":
            letter = str(kw.get("letter", ""))
            count = output.lower().count(letter.lower())
            ok = relation_ok(count, str(kw.get("let_relation", "exactly")), int(kw.get("let_frequency", 0)))
        elif instruction_id == "length_constraints:number_sentences":
            ok = relation_ok(sentence_count(output), str(kw.get("relation", "exactly")), int(kw.get("num_sentences", 0)))
        elif instruction_id == "detectable_content:postscript":
            ok = str(kw.get("postscript_marker", "P.S.")).lower() in lower
        elif instruction_id == "detectable_format:number_bullet_lists":
            ok = len(re.findall(r"(?m)^\s*\*\s+", output)) == int(kw.get("num_bullets", 0))
        elif instruction_id == "startend:end_checker":
            ok = output.rstrip().endswith(str(kw.get("end_phrase", "")).strip())
        else:
            ok = False
        if not ok:
            failed.append(instruction_id)
    return {"correct": not failed, "prediction": "passed" if not failed else "failed", "label": "ifeval_constraints", "error": ",".join(failed)}


def score_candidate(candidate: dict[str, Any], output: str, code_timeout: int) -> dict[str, Any]:
    scoring_type = candidate["scoring_type"]
    if scoring_type == "math":
        return score_math(output, candidate.get("answer"))
    if scoring_type == "choice":
        return score_choice(output, candidate.get("answer"), candidate.get("choices"))
    if scoring_type == "code":
        return score_code(output, candidate.get("tests"), candidate.get("test_imports"), code_timeout)
    if scoring_type == "ifeval":
        return score_ifeval(output, candidate.get("metadata"))
    raise ValueError(f"Unknown scoring_type={scoring_type}")


def build_chat_prompt(tokenizer, prompt: str, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    for row in iter_jsonl(path):
        completed.add(str(row["id"]))
    return completed


def judge_shard(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    try:
        from transformers import AutoModelForImageTextToText as AutoModel
    except ImportError:
        from transformers import AutoModelForCausalLM as AutoModel

    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    candidate_file = Path(args.candidate_file)
    candidates = list(iter_jsonl(candidate_file))
    shard = [row for idx, row in enumerate(candidates) if idx % args.num_shards == args.shard_id]
    shard.sort(key=lambda row: (row["task"], row["scoring_type"], len(row["prompt"])))

    out_file = Path(args.output_dir) / "model_judging" / args.model_name / f"shard_{args.shard_id:02d}_of_{args.num_shards:02d}.jsonl"
    completed = load_completed_ids(out_file) if args.resume else set()
    shard = [row for row in shard if row["id"] not in completed]
    print(
        f"[judge-shard] model={args.model_name} shard={args.shard_id}/{args.num_shards} "
        f"todo={len(shard)} completed={len(completed)} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    if not shard:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    ).eval()

    eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        eos_ids.append(im_end_id)
    eos_ids = list(dict.fromkeys(eos_ids))

    done = 0
    started = time.time()
    for batch in batched(shard, args.batch_size):
        prompts = [build_chat_prompt(tokenizer, row["prompt"], args.enable_thinking) for row in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_prompt_tokens,
        ).to(model.device)
        input_width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos_ids or None,
                pad_token_id=tokenizer.pad_token_id,
            )
        result_rows: list[dict[str, Any]] = []
        for candidate, generated_row in zip(batch, generated):
            output = tokenizer.decode(generated_row[input_width:], skip_special_tokens=True).strip()
            score = score_candidate(candidate, output, args.code_timeout)
            result_rows.append(
                {
                    "model": args.model_name,
                    "model_path": str(args.model_path),
                    "id": candidate["id"],
                    "task": candidate["task"],
                    "source": candidate["source"],
                    "split": candidate["split"],
                    "scoring_type": candidate["scoring_type"],
                    "correct": bool(score.get("correct")),
                    "prediction": score.get("prediction"),
                    "label": score.get("label"),
                    "error": score.get("error", ""),
                    "output": output,
                }
            )
        append_jsonl(out_file, result_rows)
        done += len(batch)
        print(
            f"[judge-shard] model={args.model_name} shard={args.shard_id}/{args.num_shards} "
            f"done={done}/{len(shard)} elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def judge_all(args: argparse.Namespace) -> None:
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if len(gpus) < 2:
        raise ValueError("--gpus must contain at least two GPU ids for concurrent 2B/4B judging")
    num_shards = args.num_shards_per_model or max(1, len(gpus) // 2)
    if len(gpus) < 2 * num_shards:
        raise ValueError(f"Need at least {2 * num_shards} GPUs for {num_shards} shards/model, got {len(gpus)}")

    model_specs = [
        ("base_2b", str(args.base_2b), gpus[:num_shards]),
        ("base_4b", str(args.base_4b), gpus[num_shards : 2 * num_shards]),
    ]
    log_dir = Path(args.output_dir) / "model_judging" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    processes: list[tuple[str, subprocess.Popen[Any], Any]] = []
    for model_name, model_path, model_gpus in model_specs:
        for shard_id, gpu in enumerate(model_gpus):
            cmd = [
                sys.executable,
                __file__,
                "judge-shard",
                "--candidate-file",
                str(args.candidate_file),
                "--output-dir",
                str(args.output_dir),
                "--model-name",
                model_name,
                "--model-path",
                model_path,
                "--num-shards",
                str(num_shards),
                "--shard-id",
                str(shard_id),
                "--batch-size",
                str(args.batch_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--max-prompt-tokens",
                str(args.max_prompt_tokens),
                "--code-timeout",
                str(args.code_timeout),
            ]
            if args.enable_thinking:
                cmd.append("--enable-thinking")
            if args.resume:
                cmd.append("--resume")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            log_path = log_dir / f"{model_name}_shard_{shard_id:02d}_gpu_{gpu}.log"
            log_f = log_path.open("a", encoding="utf-8")
            print(f"[judge-all] start model={model_name} shard={shard_id}/{num_shards} gpu={gpu} log={log_path}", flush=True)
            proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
            processes.append((f"{model_name}:shard{shard_id}:gpu{gpu}", proc, log_f))

    last_report = 0.0
    failed: list[tuple[str, int]] = []
    while processes:
        still_running = []
        for name, proc, log_f in processes:
            code = proc.poll()
            if code is None:
                still_running.append((name, proc, log_f))
            else:
                log_f.close()
                if code != 0:
                    failed.append((name, code))
                print(f"[judge-all] finished {name} exit={code}", flush=True)
        processes = still_running
        now = time.time()
        if processes and now - last_report >= args.progress_interval:
            print(f"[judge-all] running={len(processes)} failed={len(failed)}", flush=True)
            last_report = now
        if processes:
            time.sleep(5)

    if failed:
        raise SystemExit(f"judge shards failed: {failed}")
    print("[judge-all] all shards completed", flush=True)


def judge_vllm_shard(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    candidate_file = Path(args.candidate_file)
    candidates = list(iter_jsonl(candidate_file))
    shard = [row for idx, row in enumerate(candidates) if idx % args.num_shards == args.shard_id]
    shard.sort(key=lambda row: (row["task"], row["scoring_type"], len(row["prompt"])))

    out_file = Path(args.output_dir) / "model_judging" / args.model_name / f"vllm_shard_{args.shard_id:02d}_of_{args.num_shards:02d}.jsonl"
    completed = load_completed_ids(out_file) if args.resume else set()
    shard = [row for row in shard if row["id"] not in completed]
    print(
        f"[judge-vllm-shard] model={args.model_name} shard={args.shard_id}/{args.num_shards} "
        f"todo={len(shard)} completed={len(completed)} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )
    if not shard:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=str(args.model_path),
        tokenizer=str(args.model_path),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens)
    done = 0
    started = time.time()
    for batch in batched(shard, args.batch_size):
        prompts = [build_chat_prompt(tokenizer, row["prompt"], args.enable_thinking) for row in batch]
        outputs = llm.generate(prompts, sampling)
        result_rows: list[dict[str, Any]] = []
        for candidate, output in zip(batch, outputs):
            text = output.outputs[0].text.strip() if output.outputs else ""
            score = score_candidate(candidate, text, args.code_timeout)
            result_rows.append(
                {
                    "model": args.model_name,
                    "model_path": str(args.model_path),
                    "id": candidate["id"],
                    "task": candidate["task"],
                    "source": candidate["source"],
                    "split": candidate["split"],
                    "scoring_type": candidate["scoring_type"],
                    "correct": bool(score.get("correct")),
                    "prediction": score.get("prediction"),
                    "label": score.get("label"),
                    "error": score.get("error", ""),
                    "output": text,
                }
            )
        append_jsonl(out_file, result_rows)
        done += len(batch)
        print(
            f"[judge-vllm-shard] model={args.model_name} shard={args.shard_id}/{args.num_shards} "
            f"done={done}/{len(shard)} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    del llm
    del tokenizer
    gc.collect()


def judge_vllm_all(args: argparse.Namespace) -> None:
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    num_shards = args.num_shards or len(gpus)
    if len(gpus) < num_shards:
        raise ValueError(f"Need at least {num_shards} GPUs, got {len(gpus)}")
    log_dir = Path(args.output_dir) / "model_judging" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    processes: list[tuple[str, subprocess.Popen[Any], Any]] = []
    for shard_id, gpu in enumerate(gpus[:num_shards]):
        cmd = [
            sys.executable,
            __file__,
            "judge-vllm-shard",
            "--candidate-file",
            str(args.candidate_file),
            "--output-dir",
            str(args.output_dir),
            "--model-name",
            args.model_name,
            "--model-path",
            str(args.model_path),
            "--num-shards",
            str(num_shards),
            "--shard-id",
            str(shard_id),
            "--batch-size",
            str(args.batch_size),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--max-model-len",
            str(args.max_model_len),
            "--tensor-parallel-size",
            str(args.tensor_parallel_size),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--code-timeout",
            str(args.code_timeout),
        ]
        if args.enable_thinking:
            cmd.append("--enable-thinking")
        if args.resume:
            cmd.append("--resume")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        log_path = log_dir / f"{args.model_name}_vllm_shard_{shard_id:02d}_gpu_{gpu}.log"
        log_f = log_path.open("a", encoding="utf-8")
        print(f"[judge-vllm-all] start model={args.model_name} shard={shard_id}/{num_shards} gpu={gpu} log={log_path}", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        processes.append((f"{args.model_name}:shard{shard_id}:gpu{gpu}", proc, log_f))

    last_report = 0.0
    failed: list[tuple[str, int]] = []
    while processes:
        still_running = []
        for name, proc, log_f in processes:
            code = proc.poll()
            if code is None:
                still_running.append((name, proc, log_f))
            else:
                log_f.close()
                if code != 0:
                    failed.append((name, code))
                print(f"[judge-vllm-all] finished {name} exit={code}", flush=True)
        processes = still_running
        now = time.time()
        if processes and now - last_report >= args.progress_interval:
            print(f"[judge-vllm-all] running={len(processes)} failed={len(failed)}", flush=True)
            last_report = now
        if processes:
            time.sleep(5)
    if failed:
        raise SystemExit(f"vLLM judge shards failed: {failed}")
    print("[judge-vllm-all] all shards completed", flush=True)


def merge_predictions(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    rows: list[dict[str, Any]] = []
    for model_name in ["base_2b", "base_4b"]:
        model_dir = out_dir / "model_judging" / model_name
        for path in sorted(model_dir.glob("*shard_*_of_*.jsonl")):
            rows.extend(iter_jsonl(path))
    merged_file = out_dir / "model_judging" / "predictions_merged.jsonl"
    write_jsonl(merged_file, rows)

    summary: dict[str, Any] = {"merged_file": str(merged_file), "total_rows": len(rows), "models": {}}
    for model_name in ["base_2b", "base_4b"]:
        model_rows = [row for row in rows if row.get("model") == model_name]
        by_task: dict[str, list[int]] = {}
        for row in model_rows:
            key = row.get("task", "unknown")
            by_task.setdefault(key, [0, 0])
            by_task[key][0] += int(bool(row.get("correct")))
            by_task[key][1] += 1
        summary["models"][model_name] = {
            "total": len(model_rows),
            "correct": sum(int(bool(row.get("correct"))) for row in model_rows),
            "by_task": {key: {"correct": val[0], "total": val[1], "accuracy": val[0] / val[1] if val[1] else 0.0} for key, val in sorted(by_task.items())},
        }
    (out_dir / "model_judging" / "judging_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[merge] wrote {len(rows)} rows to {merged_file}", flush=True)


def choose_assistant(candidate: dict[str, Any], preds: dict[str, dict[str, Any]], bucket: str) -> str | None:
    if candidate["task"] == "agent":
        row = preds.get("base_4b")
        if row and row.get("correct"):
            return str(row.get("output", "")).strip()
        return None
    reference = candidate.get("assistant_reference")
    if reference:
        return str(reference).strip()
    return None


def format_message(msg: dict[str, Any]) -> str:
    role = str(msg.get("role") or msg.get("from") or "message")
    content = msg.get("content")
    if content is None:
        content = msg.get("value", "")
    reasoning = msg.get("reasoning")
    pieces: list[str] = []
    if reasoning:
        pieces.append(f"<think>\n{str(reasoning).strip()}\n</think>")
    if content:
        pieces.append(str(content).strip())
    text = "\n".join(piece for piece in pieces if piece).strip()
    if role in {"assistant", "user"}:
        return text
    return f"[{role}]\n{text}".strip()


def simple_messages_from_conversation(messages: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role") or msg.get("from")
        if role == "human":
            role = "user"
        if role == "gpt":
            role = "assistant"
        content = msg.get("content")
        if content is None:
            content = msg.get("value", "")
        normalized.append({**msg, "role": role, "content": content})

    user_idx = next((idx for idx, msg in enumerate(normalized) if msg.get("role") == "user" and msg.get("content")), None)
    if user_idx is None:
        return None, None
    user = str(normalized[user_idx]["content"]).strip()
    after = normalized[user_idx + 1 :]
    assistant_parts = [format_message(msg) for msg in after if format_message(msg)]
    if not user or not assistant_parts:
        return None, None
    return user, "\n\n".join(assistant_parts).strip()


def infer_verified_task(user: str, assistant: str, default: str) -> str:
    text = f"{user}\n{assistant}".lower()
    code_markers = [
        "write a function",
        "write an executable",
        "executable code",
        "python programming",
        "return only python code",
        "complete python function",
        "implement ",
        "unit test",
        "test case",
        "algorithm",
        "time complexity",
        "space complexity",
        "def ",
        "class ",
        "```python",
    ]
    agent_markers = [
        "[tool_call]",
        "[tool_response]",
        '"name":',
        '"arguments":',
        "function calling",
        "available tools",
        "<tool_response>",
    ]
    if any(marker in text for marker in agent_markers):
        return "agent"
    if any(marker in text for marker in code_markers):
        return "codegen"
    return default


def load_verified_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []

    def add(task: str, source: str, source_id: str, user: str | None, assistant: str | None, metadata: dict[str, Any] | None = None) -> None:
        if not user or not assistant:
            return
        user = user.strip()
        assistant = assistant.strip()
        if len(user) < 8 or len(assistant) < 8:
            return
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                "task": task,
                "metadata": {
                    "mix_type": "verified",
                    "source": source,
                    "source_id": source_id,
                    **(metadata or {}),
                },
            }
        )

    # Reasoning verified SFT.
    reasoning_sources = [
        ("dapo_math_sft", DATASET_ROOT / "DAPO-Math-17k" / "dapo-math-sft.jsonl", args.verified_reasoning_per_source),
        ("multi_reason_chatalpaca", DATASET_ROOT / "MultiReason-ChatAlpaca" / "results_converted.jsonl", args.verified_reasoning_per_source),
        ("qwen35_reasoning_700x", DATASET_ROOT / "Qwen3.5-reasoning-700x" / "distilled_stage2_converted.jsonl", args.verified_reasoning_per_source),
        ("qwen36_plus_high_reasoning", DATASET_ROOT / "qwen3.6-plus-high-reasoning-500x" / "Qwen3.6-plus.jsonl", args.verified_reasoning_per_source),
    ]
    for source, path, count in reasoning_sources:
        if not path.exists():
            continue
        source_rows = list(iter_jsonl(path))
        rng.shuffle(source_rows)
        for idx, row in enumerate(source_rows[:count]):
            messages = parse_messages(row.get("messages") or row.get("prompt"))
            user, assistant = simple_messages_from_conversation(messages)
            if source == "dapo_math_sft" and assistant and len(assistant.strip()) < 8:
                assistant = assistant_for_math(assistant)
            if user and assistant:
                task = infer_verified_task(user, assistant, "reasoning")
            else:
                task = "reasoning"
            add(task, source, f"{idx}", user, assistant)

    # Codegen verified references. MBPP is small but clean and unit-test backed.
    mbpp_rows: list[tuple[str, dict[str, Any]]] = []
    for split in ["train", "validation", "test"]:
        path = MATT_DATASET_ROOT / "mbpp" / f"{split}.jsonl"
        if path.exists():
            mbpp_rows.extend((split, row) for row in iter_jsonl(path))
    rng.shuffle(mbpp_rows)
    for idx, (split, row) in enumerate(mbpp_rows[: args.verified_codegen_total]):
        tests = list(row.get("test_list") or [])
        prompt = make_code_prompt(row.get("prompt", ""), tests)
        add("codegen", "mbpp_reference", f"{split}:{row.get('task_id', idx)}", prompt, str(row.get("code", "")).strip())

    # Agent verified trajectories. Collapse tool traces into a two-turn transcript for plain SFT/MOPD loading.
    agent_sources = [
        ("hermes_agent_traces", DATASET_ROOT / "DJLougen" / "hermes-agent-traces-filtered" / "data" / "train.jsonl", args.verified_agent_per_source, "conversations"),
        ("qwen36_tool_calling", DATASET_ROOT / "Qwen3.6-35B-A3B-Tool-Calling" / "train_converted_formatted.jsonl", args.verified_agent_per_source, "messages"),
        ("function_calling_chatml", DATASET_ROOT / "function-calling-chatml" / "data" / "train-00000-of-00001-f0b56c6983b4a78f_converted.jsonl", args.verified_agent_per_source, "messages"),
    ]
    for source, path, count, field in agent_sources:
        if not path.exists():
            continue
        source_rows = list(iter_jsonl(path))
        rng.shuffle(source_rows)
        added = 0
        for idx, row in enumerate(source_rows):
            messages = parse_messages(row.get(field))
            user, assistant = simple_messages_from_conversation(messages)
            if not user or not assistant:
                continue
            add("agent", source, str(row.get("id", idx)), user, assistant, {"category": row.get("category"), "subcategory": row.get("subcategory")})
            added += 1
            if added >= count:
                break

    # PrimeIntellect SYNTHETIC-2-SFT-verified: large verified DeepSeek-R1 traces.
    # These are not all auto-scoreable locally, so they are used as clean SFT
    # fill after the local benchmark candidates mine the 2B/4B gap.
    prime_total = int(getattr(args, "verified_prime_total", 0) or 0)
    if prime_total > 0 and PRIME_SFT_DIR.exists():
        prime_rows = list(iter_data_rows(PRIME_SFT_DIR))
        rng.shuffle(prime_rows)
        added = 0
        for idx, row in enumerate(prime_rows):
            if normalize_reward(row.get("reward")) != 1.0:
                continue
            messages = parse_messages(row.get("messages"))
            user, assistant = simple_messages_from_conversation(messages)
            if not user or not assistant:
                continue
            task_type = str(row.get("task_type") or "")
            default_task = "codegen" if "code" in task_type.lower() else "reasoning"
            task = infer_verified_task(user, assistant, default_task)
            add(
                task,
                "prime_synthetic2_sft_verified",
                str(row.get("problem_id", idx)),
                user,
                assistant,
                {"prime_task_type": task_type, "prime_reward": row.get("reward")},
            )
            added += 1
            if added >= prime_total:
                break

    rng.shuffle(rows)
    return rows


def eligible_gap_rows(
    candidate_file: Path,
    prediction_file: Path,
    seed: int,
    holdout_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidates = {row["id"]: row for row in iter_jsonl(candidate_file)}
    predictions_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in iter_jsonl(prediction_file):
        predictions_by_id.setdefault(row["id"], {})[row["model"]] = row

    eligible: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    raw_bucket_counts: dict[str, int] = {}
    for candidate_id, candidate in candidates.items():
        preds = predictions_by_id.get(candidate_id, {})
        p2 = preds.get("base_2b")
        p4 = preds.get("base_4b")
        assume_4b_correct = bool((candidate.get("metadata") or {}).get("assume_4b_correct"))
        if p2 is None or (p4 is None and not assume_4b_correct):
            skipped["missing_prediction"] = skipped.get("missing_prediction", 0) + 1
            continue
        c2 = bool(p2.get("correct"))
        c4 = True if assume_4b_correct and p4 is None else bool(p4.get("correct"))
        if c2 and c4:
            bucket = "both_pass"
        elif (not c2) and c4:
            bucket = "gap"
        elif (not c2) and (not c4):
            bucket = "both_fail"
        else:
            skipped["two_b_pass_four_b_fail"] = skipped.get("two_b_pass_four_b_fail", 0) + 1
            continue
        assistant = choose_assistant(candidate, preds, bucket)
        if not assistant:
            skipped["no_training_assistant"] = skipped.get("no_training_assistant", 0) + 1
            continue
        raw_bucket_counts[bucket] = raw_bucket_counts.get(bucket, 0) + 1
        eligible.append(
            {
                "messages": [
                    {"role": "user", "content": candidate["prompt"]},
                    {"role": "assistant", "content": assistant},
                ],
                "task": candidate["task"],
                "metadata": {
                    "mix_type": bucket,
                    "bucket": bucket,
                    "candidate_id": candidate_id,
                    "source": candidate["source"],
                    "split": candidate["split"],
                    "scoring_type": candidate["scoring_type"],
                    "base_2b_correct": c2,
                    "base_4b_correct": c4,
                    "base_2b_prediction": p2.get("prediction"),
                    "base_4b_prediction": p4.get("prediction") if p4 else "prime_reward_pass",
                },
            }
        )

    rng = random.Random(seed)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in eligible:
        groups.setdefault(
            (
                str(row["metadata"].get("bucket")),
                str(row["task"]),
                str(row["metadata"].get("source")),
            ),
            [],
        ).append(row)

    train_pool: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for group_rows in groups.values():
        rng.shuffle(group_rows)
        holdout_count = int(round(len(group_rows) * holdout_ratio))
        if len(group_rows) >= 5:
            holdout_count = max(1, holdout_count)
        holdout.extend(group_rows[:holdout_count])
        train_pool.extend(group_rows[holdout_count:])

    report = {
        "eligible_count": len(eligible),
        "raw_bucket_counts": dict(sorted(raw_bucket_counts.items())),
        "skipped": dict(sorted(skipped.items())),
        "gap_holdout_count": len(holdout),
    }
    return train_pool, holdout, report


def build_mixed_dataset(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    prediction_file = Path(args.prediction_file or out_dir / "model_judging" / "predictions_merged.jsonl")
    gap_pool, gap_holdout, gap_report = eligible_gap_rows(Path(args.candidate_file), prediction_file, args.seed, args.holdout_ratio)
    verified_pool = load_verified_rows(args)

    rng = random.Random(args.seed)
    by_mix: dict[str, list[dict[str, Any]]] = {"gap": [], "both_fail": [], "both_pass": [], "verified": []}
    for row in gap_pool:
        bucket = str(row["metadata"].get("bucket"))
        if bucket in by_mix:
            by_mix[bucket].append(row)
    by_mix["verified"] = verified_pool
    for rows in by_mix.values():
        rng.shuffle(rows)

    pct = {
        "gap": args.gap_pct,
        "verified": args.verified_pct,
        "both_fail": args.both_fail_pct,
        "both_pass": args.both_pass_pct,
    }
    target = {key: args.max_train_rows * value // 100 for key, value in pct.items()}
    selected: list[dict[str, Any]] = []
    shortages: dict[str, int] = {}
    for key, count in target.items():
        take = min(count, len(by_mix[key]))
        selected.extend(by_mix[key][:take])
        if take < count:
            shortages[key] = count - take

    if len(selected) < args.max_train_rows:
        selected_ids = {id(row) for row in selected}
        leftovers: list[dict[str, Any]] = []
        for key in ["verified", "gap", "both_fail", "both_pass"]:
            leftovers.extend(row for row in by_mix[key] if id(row) not in selected_ids)
        rng.shuffle(leftovers)
        selected.extend(leftovers[: args.max_train_rows - len(selected)])

    rng.shuffle(selected)
    train_file = out_dir / args.mixed_train_name
    holdout_file = out_dir / args.mixed_holdout_name
    write_jsonl(train_file, selected)
    write_jsonl(holdout_file, gap_holdout)

    mix_counts: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for row in selected:
        mix_type = str(row["metadata"].get("mix_type", "unknown"))
        mix_counts[mix_type] = mix_counts.get(mix_type, 0) + 1
        task_counts[row["task"]] = task_counts.get(row["task"], 0) + 1
        source = str(row["metadata"].get("source", "unknown"))
        source_counts[source] = source_counts.get(source, 0) + 1

    report = {
        "seed": args.seed,
        "candidate_file": str(args.candidate_file),
        "prediction_file": str(prediction_file),
        "train_file": str(train_file),
        "holdout_file": str(holdout_file),
        "max_train_rows": args.max_train_rows,
        "target_pct": pct,
        "target_counts": target,
        "selected_count": len(selected),
        "mix_counts": dict(sorted(mix_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "available_counts": {key: len(value) for key, value in by_mix.items()},
        "shortages": dict(sorted(shortages.items())),
        "gap_report": gap_report,
    }
    (out_dir / "mixed_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build-mixed] train={len(selected)} holdout={len(gap_holdout)} report={out_dir / 'mixed_build_report.json'}", flush=True)


def row_token_len(tokenizer: Any, row: dict[str, Any]) -> int:
    text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def filter_and_mark_length(tokenizer: Any, rows: list[dict[str, Any]], max_token_length: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    skipped = {"over_length": 0, "bad_row": 0}
    for row in rows:
        try:
            length = row_token_len(tokenizer, row)
        except Exception:
            skipped["bad_row"] += 1
            continue
        if length > max_token_length:
            skipped["over_length"] += 1
            continue
        row = dict(row)
        row["metadata"] = dict(row.get("metadata") or {})
        row["metadata"]["token_len"] = length
        kept.append(row)
    return kept, skipped


def build_15k_dataset(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    out_dir = Path(args.output_dir)
    prediction_file = Path(args.prediction_file or out_dir / "model_judging" / "predictions_merged.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    gap_pool, gap_holdout, gap_report = eligible_gap_rows(Path(args.candidate_file), prediction_file, args.seed, args.holdout_ratio)

    verified_args = argparse.Namespace(
        seed=args.seed,
        verified_reasoning_per_source=args.verified_reasoning_per_source,
        verified_codegen_total=args.verified_codegen_total,
        verified_agent_per_source=args.verified_agent_per_source,
        verified_prime_total=args.verified_prime_total,
    )
    verified_pool = load_verified_rows(verified_args)

    gap_pool, gap_len_skips = filter_and_mark_length(tokenizer, gap_pool, args.max_token_length)
    gap_holdout, holdout_len_skips = filter_and_mark_length(tokenizer, gap_holdout, args.max_token_length)
    verified_pool, verified_len_skips = filter_and_mark_length(tokenizer, verified_pool, args.max_token_length)

    rng = random.Random(args.seed)
    by_mix: dict[str, list[dict[str, Any]]] = {"gap": [], "both_fail": [], "both_pass": [], "verified": []}
    for row in gap_pool:
        mix_type = str(row["metadata"].get("mix_type"))
        if mix_type in by_mix:
            by_mix[mix_type].append(row)
    by_mix["verified"] = verified_pool
    for rows in by_mix.values():
        rng.shuffle(rows)

    targets = {
        "gap": args.max_train_rows * args.gap_target_pct // 100,
        "both_fail": args.max_train_rows * args.both_fail_pct // 100,
        "both_pass": args.max_train_rows * args.both_pass_pct // 100,
    }
    selected: list[dict[str, Any]] = []
    shortages: dict[str, int] = {}
    selected_ids: set[int] = set()
    for key in ["gap", "both_fail", "both_pass"]:
        take = min(targets[key], len(by_mix[key]))
        selected.extend(by_mix[key][:take])
        selected_ids.update(id(row) for row in by_mix[key][:take])
        if take < targets[key]:
            shortages[key] = targets[key] - take

    verified_target = args.max_train_rows - len(selected)
    take_verified = min(verified_target, len(by_mix["verified"]))
    selected.extend(by_mix["verified"][:take_verified])
    selected_ids.update(id(row) for row in by_mix["verified"][:take_verified])
    if len(selected) < args.max_train_rows:
        leftovers: list[dict[str, Any]] = []
        for key in ["gap", "both_fail", "both_pass", "verified"]:
            leftovers.extend(row for row in by_mix[key] if id(row) not in selected_ids)
        rng.shuffle(leftovers)
        selected.extend(leftovers[: args.max_train_rows - len(selected)])

    rng.shuffle(selected)
    holdout = gap_holdout[: args.max_holdout_rows] if args.max_holdout_rows > 0 else gap_holdout
    train_file = out_dir / args.train_name
    holdout_file = out_dir / args.holdout_name
    write_jsonl(train_file, selected)
    write_jsonl(holdout_file, holdout)

    mix_counts = collection_count(str(row.get("metadata", {}).get("mix_type", "unknown")) for row in selected)
    task_counts = collection_count(str(row.get("task", "unknown")) for row in selected)
    source_counts = collection_count(str(row.get("metadata", {}).get("source", "unknown")) for row in selected)
    lengths = [int(row["metadata"]["token_len"]) for row in selected]
    length_report = {}
    if lengths:
        import numpy as np

        arr = np.array(lengths)
        length_report = {
            "mean": round(float(arr.mean()), 1),
            "p50": int(np.percentile(arr, 50)),
            "p75": int(np.percentile(arr, 75)),
            "p90": int(np.percentile(arr, 90)),
            "p95": int(np.percentile(arr, 95)),
            "p99": int(np.percentile(arr, 99)),
            "max": int(arr.max()),
        }

    report = {
        "seed": args.seed,
        "candidate_file": str(args.candidate_file),
        "prediction_file": str(prediction_file),
        "train_file": str(train_file),
        "holdout_file": str(holdout_file),
        "selected_count": len(selected),
        "holdout_count": len(holdout),
        "max_token_length": args.max_token_length,
        "target": {
            "max_train_rows": args.max_train_rows,
            "gap_target_pct": args.gap_target_pct,
            "both_fail_pct": args.both_fail_pct,
            "both_pass_pct": args.both_pass_pct,
        },
        "available_after_length_filter": {key: len(value) for key, value in by_mix.items()},
        "shortages": dict(sorted(shortages.items())),
        "mix_counts": dict(sorted(mix_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "length": length_report,
        "length_skips": {
            "gap_pool": gap_len_skips,
            "gap_holdout": holdout_len_skips,
            "verified": verified_len_skips,
        },
        "gap_report": gap_report,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build-15k] train={len(selected)} holdout={len(holdout)} report={out_dir / 'build_report.json'}", flush=True)


def finalize_dataset(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    candidates = {row["id"]: row for row in iter_jsonl(Path(args.candidate_file))}
    prediction_file = Path(args.prediction_file or out_dir / "model_judging" / "predictions_merged.jsonl")
    predictions_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in iter_jsonl(prediction_file):
        predictions_by_id.setdefault(row["id"], {})[row["model"]] = row

    eligible: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    bucket_counts: dict[str, int] = {}
    for candidate_id, candidate in candidates.items():
        preds = predictions_by_id.get(candidate_id, {})
        p2 = preds.get("base_2b")
        p4 = preds.get("base_4b")
        if p2 is None or p4 is None:
            skipped["missing_prediction"] = skipped.get("missing_prediction", 0) + 1
            continue
        c2 = bool(p2.get("correct"))
        c4 = bool(p4.get("correct"))
        if c2 and c4:
            bucket = "both_pass"
        elif (not c2) and c4:
            bucket = "gap"
        elif (not c2) and (not c4):
            bucket = "both_fail"
        else:
            skipped["two_b_pass_four_b_fail"] = skipped.get("two_b_pass_four_b_fail", 0) + 1
            continue
        assistant = choose_assistant(candidate, preds, bucket)
        if not assistant:
            skipped["no_training_assistant"] = skipped.get("no_training_assistant", 0) + 1
            continue
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        eligible.append(
            {
                "id": candidate_id,
                "bucket": bucket,
                "task": candidate["task"],
                "source": candidate["source"],
                "split": candidate["split"],
                "scoring_type": candidate["scoring_type"],
                "messages": [
                    {"role": "user", "content": candidate["prompt"]},
                    {"role": "assistant", "content": assistant},
                ],
                "metadata": {
                    "candidate_id": candidate_id,
                    "bucket": bucket,
                    "source": candidate["source"],
                    "split": candidate["split"],
                    "scoring_type": candidate["scoring_type"],
                    "base_2b_correct": c2,
                    "base_4b_correct": c4,
                    "base_2b_prediction": p2.get("prediction"),
                    "base_4b_prediction": p4.get("prediction"),
                },
            }
        )

    rng = random.Random(args.seed)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in eligible:
        groups.setdefault((row["bucket"], row["task"], row["source"]), []).append(row)

    holdout: list[dict[str, Any]] = []
    train_pool: list[dict[str, Any]] = []
    for group_rows in groups.values():
        rng.shuffle(group_rows)
        holdout_count = int(round(len(group_rows) * args.holdout_ratio))
        if len(group_rows) >= 5:
            holdout_count = max(1, holdout_count)
        holdout.extend(group_rows[:holdout_count])
        train_pool.extend(group_rows[holdout_count:])

    by_bucket: dict[str, list[dict[str, Any]]] = {"both_pass": [], "gap": [], "both_fail": []}
    for row in train_pool:
        by_bucket[row["bucket"]].append(row)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    ratio = {"both_pass": args.both_pass_pct, "gap": args.gap_pct, "both_fail": args.both_fail_pct}
    available = {bucket: len(rows) for bucket, rows in by_bucket.items()}
    max_by_ratio = min(available[bucket] // pct for bucket, pct in ratio.items() if pct > 0)
    if max_by_ratio <= 0:
        selected: list[dict[str, Any]] = []
        selection_note = "strict ratio impossible; no train rows selected"
    else:
        total = min(args.max_train_rows, max_by_ratio * 100)
        total -= total % 100
        if total <= 0:
            total = max_by_ratio * 100
        targets = {bucket: total * pct // 100 for bucket, pct in ratio.items()}
        selected = []
        for bucket, count in targets.items():
            selected.extend(by_bucket[bucket][:count])
        rng.shuffle(selected)
        selection_note = f"strict {ratio} ratio selected"

    def to_swift_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": row["messages"],
            "task": row["task"],
            "metadata": row["metadata"],
        }

    train_file = out_dir / "mopd_gap_train_15_70_15.jsonl"
    holdout_file = out_dir / "mopd_gap_holdout.jsonl"
    write_jsonl(train_file, [to_swift_row(row) for row in selected])
    write_jsonl(holdout_file, [to_swift_row(row) for row in holdout])

    task_counts: dict[str, int] = {}
    selected_bucket_counts: dict[str, int] = {}
    for row in selected:
        task_counts[row["task"]] = task_counts.get(row["task"], 0) + 1
        selected_bucket_counts[row["bucket"]] = selected_bucket_counts.get(row["bucket"], 0) + 1
    report = {
        "seed": args.seed,
        "candidate_file": str(args.candidate_file),
        "prediction_file": str(prediction_file),
        "train_file": str(train_file),
        "holdout_file": str(holdout_file),
        "selection_note": selection_note,
        "candidate_count": len(candidates),
        "eligible_count": len(eligible),
        "holdout_count": len(holdout),
        "train_count": len(selected),
        "raw_bucket_counts": dict(sorted(bucket_counts.items())),
        "available_after_holdout": available,
        "selected_bucket_counts": dict(sorted(selected_bucket_counts.items())),
        "selected_task_counts": dict(sorted(task_counts.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[finalize] train={len(selected)} holdout={len(holdout)} report={out_dir / 'build_report.json'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
        p.add_argument("--seed", type=int, default=20260521)

    p = sub.add_parser("build-candidates")
    common(p)
    p.add_argument("--candidate-file", type=Path, default=None)
    p.add_argument(
        "--candidate-multiplier",
        type=int,
        default=1,
        help="Multiply the default per-source sample counts; sources cap at local availability.",
    )
    p.set_defaults(func=build_candidates)

    p = sub.add_parser("download-primeintellect")
    common(p)
    p.add_argument("--rl-dir", type=Path, default=PRIME_RL_DIR)
    p.add_argument("--sft-dir", type=Path, default=PRIME_SFT_DIR)
    p.set_defaults(func=download_primeintellect)

    p = sub.add_parser("build-prime-candidates")
    common(p)
    p.add_argument("--candidate-file", type=Path, default=None)
    p.add_argument("--rl-dir", type=Path, default=PRIME_RL_DIR)
    p.add_argument("--sft-dir", type=Path, default=PRIME_SFT_DIR)
    p.add_argument("--tokenizer-path", type=Path, default=DEFAULT_2B)
    p.add_argument("--min-4b-reward", type=float, default=1.0)
    p.add_argument("--max-candidates", type=int, default=30000)
    p.add_argument("--max-sft-rows", type=int, default=0)
    p.add_argument("--max-prompt-tokens", type=int, default=7600)
    p.set_defaults(func=build_prime_candidates)

    p = sub.add_parser("judge-shard")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--code-timeout", type=int, default=8)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=judge_shard)

    p = sub.add_parser("judge-all")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--base-2b", type=Path, default=DEFAULT_2B)
    p.add_argument("--base-4b", type=Path, default=DEFAULT_4B)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--num-shards-per-model", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--code-timeout", type=int, default=8)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--progress-interval", type=int, default=30)
    p.set_defaults(func=judge_all)

    p = sub.add_parser("judge-vllm-shard")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--code-timeout", type=int, default=8)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=judge_vllm_shard)

    p = sub.add_parser("judge-vllm-all")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--model-name", default="base_2b")
    p.add_argument("--model-path", type=Path, default=DEFAULT_2B)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--num-shards", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--code-timeout", type=int, default=8)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--progress-interval", type=int, default=30)
    p.set_defaults(func=judge_vllm_all)

    p = sub.add_parser("merge")
    common(p)
    p.set_defaults(func=merge_predictions)

    p = sub.add_parser("finalize")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--prediction-file", type=Path, default=None)
    p.add_argument("--holdout-ratio", type=float, default=0.2)
    p.add_argument("--both-pass-pct", type=int, default=15)
    p.add_argument("--gap-pct", type=int, default=70)
    p.add_argument("--both-fail-pct", type=int, default=15)
    p.add_argument("--max-train-rows", type=int, default=1000)
    p.set_defaults(func=finalize_dataset)

    p = sub.add_parser("build-mixed")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--prediction-file", type=Path, default=None)
    p.add_argument("--holdout-ratio", type=float, default=0.2)
    p.add_argument("--max-train-rows", type=int, default=5000)
    p.add_argument("--gap-pct", type=int, default=55)
    p.add_argument("--verified-pct", type=int, default=35)
    p.add_argument("--both-fail-pct", type=int, default=5)
    p.add_argument("--both-pass-pct", type=int, default=5)
    p.add_argument("--verified-reasoning-per-source", type=int, default=900)
    p.add_argument("--verified-codegen-total", type=int, default=420)
    p.add_argument("--verified-agent-per-source", type=int, default=700)
    p.add_argument("--mixed-train-name", default="mopd_gap_mixed_train.jsonl")
    p.add_argument("--mixed-holdout-name", default="mopd_gap_mixed_holdout.jsonl")
    p.set_defaults(func=build_mixed_dataset)

    p = sub.add_parser("build-15k")
    common(p)
    p.add_argument("--candidate-file", type=Path, required=True)
    p.add_argument("--prediction-file", type=Path, default=None)
    p.add_argument("--tokenizer-path", type=Path, default=DEFAULT_2B)
    p.add_argument("--max-train-rows", type=int, default=15000)
    p.add_argument("--max-holdout-rows", type=int, default=1000)
    p.add_argument("--max-token-length", type=int, default=8000)
    p.add_argument("--holdout-ratio", type=float, default=0.05)
    p.add_argument("--gap-target-pct", type=int, default=30)
    p.add_argument("--both-fail-pct", type=int, default=5)
    p.add_argument("--both-pass-pct", type=int, default=5)
    p.add_argument("--verified-reasoning-per-source", type=int, default=5000)
    p.add_argument("--verified-codegen-total", type=int, default=2000)
    p.add_argument("--verified-agent-per-source", type=int, default=5000)
    p.add_argument("--verified-prime-total", type=int, default=12000)
    p.add_argument("--train-name", default="mopd_gap_mixed_15k_len8k.jsonl")
    p.add_argument("--holdout-name", default="mopd_gap_mixed_15k_len8k_holdout.jsonl")
    p.set_defaults(func=build_15k_dataset)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(args, "candidate_file") and args.candidate_file is None:
        args.candidate_file = args.output_dir / "mopd_gap_candidates.jsonl"
    args.func(args)


if __name__ == "__main__":
    main()
