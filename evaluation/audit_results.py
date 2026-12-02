#!/usr/bin/env python3
"""Audit full Diamond coverage, official option parsing and raw response limits."""

import argparse
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from run_gpqa import EXPECTED_ROWS, sha256, verify_inputs


def official_function(path, name):
    # Execute only this pinned function definition, not package import-time
    # initialization. Both functions are unmodified AISBench postprocessors.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    function.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {
        "re": re,
        "logger": SimpleNamespace(debug=lambda *args, **kwargs: None),
    }
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - checksum-verified upstream function only
    return namespace[name]


def answers(csv_path):
    result = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if row[7] == "Question":
                continue
            index = len(result) + 1
            original = row[8:12]
            order = ("ABCD", "BCDA", "CDAB", "DABC")[index % 4]
            options = [original[ord(letter) - ord("A")] for letter in order]
            result.append("ABCD"[options.index(original[0])])
    return result


def audit(run_dir):
    source, csv_path, _, _ = verify_inputs()
    strip_reasoning = official_function(
        source / "ais_bench/benchmark/utils/postprocess/model_postprocessors.py",
        "extract_non_reasoning_content",
    )
    parse_option = official_function(
        source / "ais_bench/benchmark/utils/postprocess/text_postprocessors.py",
        "first_option_postprocess",
    )
    references = answers(csv_path)
    records = {}
    unknown = []
    for path in sorted((run_dir / "raw_responses").glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        try:
            index = int(entry["data_id"])
        except (TypeError, ValueError):
            unknown.append(path.name)
            continue
        if index not in range(EXPECTED_ROWS):
            unknown.append(path.name)
            continue
        records.setdefault(index, []).append((path, entry))
    issues, rows, finish = [], [], Counter()
    failures = [
        str(path.resolve())
        for path in sorted((run_dir / "raw_failures").glob("*.json"))
    ]
    if failures:
        issues.append(
            f"{len(failures)} failed HTTP/transport/parse attempts were retained for review"
        )
    if unknown:
        issues.append(
            f"{len(unknown)} raw responses have unknown/out-of-range data IDs"
        )
    missing = sorted(set(range(EXPECTED_ROWS)) - records.keys())
    duplicate_ids = sorted(
        index for index, entries in records.items() if len(entries) != 1
    )
    if missing:
        issues.append(f"Missing raw responses for {len(missing)}/198 questions")
    if duplicate_ids:
        issues.append(
            "Duplicate response attempts require alignment to AISBench's retained prediction; no automatic selection"
        )
    for index, entries in sorted(records.items()):
        if len(entries) != 1:
            continue
        path, entry = entries[0]
        response = entry["response"]
        choices = response.get("choices", [])
        if len(choices) != 1:
            issues.append(
                f"Question {index}: expected one completion, observed {len(choices)}"
            )
            continue
        choice = choices[0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        prediction = parse_option(strip_reasoning(content), options="ABCD")
        reason = choice.get("finish_reason")
        finish[str(reason)] += 1
        usage = response.get("usage") or {}
        rows.append(
            {
                "id": index,
                "answer": references[index],
                "prediction": prediction,
                "correct": prediction == references[index],
                "finish_reason": reason,
                "empty_final_content": not content.strip(),
                "reasoning_characters": len(reasoning),
                "final_content_characters": len(content),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "raw_path": str(path.resolve()),
                "raw_sha256": sha256(path),
            }
        )
    complete = not issues and len(rows) == EXPECTED_ROWS
    correct = sum(row["correct"] for row in rows)
    accuracy = 100 * correct / EXPECTED_ROWS if complete else None
    reported = []
    for path in (run_dir / "aisbench").rglob("*GPQA_diamond*.json"):
        if "results" not in path.parts:
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if "accuracy" in result:
            reported.append(
                {
                    "path": str(path.resolve()),
                    "accuracy": result["accuracy"],
                    "sha256": sha256(path),
                }
            )
    if len(reported) != 1:
        issues.append(
            f"Expected one official AISBench GPQA accuracy file; observed {len(reported)}"
        )
    elif accuracy is not None and abs(reported[0]["accuracy"] - accuracy) > 1e-7:
        issues.append(
            "Official AISBench accuracy differs from the raw final-content audit"
        )
    return {
        "schema": 1,
        "status": "complete"
        if complete and not issues
        else "incomplete_or_requires_review",
        "expected_questions": EXPECTED_ROWS,
        "audited_questions": len(rows),
        "correct": correct,
        "accuracy_percent": accuracy,
        "acceptance": {
            "reference_accuracy_percent": 93.43,
            "max_degradation_percentage_points": 1.0,
            "minimum_correct_answers_for_198": 184,
            "higher_accuracy_also_passes": True,
            "difference_from_reference_percentage_points": accuracy - 93.43
            if accuracy is not None
            else None,
            "within_target": correct >= 184
            if accuracy is not None and not issues
            else None,
            "note": "User comparison target; hardware/weight/sampling differences remain, and this does not isolate INT8 quality",
        },
        "official_results": reported,
        "missing_ids": missing,
        "duplicate_ids": duplicate_ids,
        "unknown_records": unknown,
        "failure_records": failures,
        "finish_reason_counts": dict(finish),
        "length_truncations": finish.get("length", 0),
        "empty_final_content": sum(row["empty_final_content"] for row in rows),
        "generated_tokens": sum(row["completion_tokens"] or 0 for row in rows),
        "issues": issues,
        "rows": rows,
        "note": "Finite output budget and length truncations are reported; no missing-answer resampling or score filtering",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; audit reports are not overwritten")
    result = audit(args.run_dir.resolve())
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "audited_questions",
                    "accuracy_percent",
                    "length_truncations",
                    "empty_final_content",
                    "issues",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
