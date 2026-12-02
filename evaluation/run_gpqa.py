#!/usr/bin/env python3
"""Prepare a pinned full GPQA Diamond run; --execute explicitly starts AISBench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "4aa5cc85db09c3b1d8dbf9177af33d0f42032fa4"
EXPECTED_ROWS = 198
MIN_OUTPUT_TOKENS = 32768


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_inputs():
    manifest = json.loads((HERE / "aisbench-manifest.json").read_text())
    if manifest["commit"] != COMMIT:
        raise ValueError("AISBench revision does not match the frozen plan")
    source = HERE / manifest["source_directory"]
    for name, expected in manifest["critical_files"].items():
        if sha256(source / name) != expected:
            raise ValueError(f"AISBench source hash changed: {name}")
    data_manifest = json.loads((HERE / "dataset-manifest.json").read_text())
    record = next(
        item
        for item in data_manifest["files"]
        if item["path"].endswith("gpqa_diamond.csv")
    )
    csv_path = HERE / record["path"]
    if sha256(csv_path) != record["sha256"]:
        raise ValueError("GPQA Diamond checksum changed")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = sum(1 for _ in csv.DictReader(handle))
    if rows != EXPECTED_ROWS:
        raise ValueError(f"Expected all 198 Diamond questions, observed {rows}")
    return source, csv_path, manifest, record


def make_config(args, csv_path, raw_dir):
    # Import the fixed official dataset configuration, including its prompt,
    # cyclic option permutation, zero-shot retriever and GPQA parser.
    return f"""from mmengine.config import read_base
with read_base():
    from ais_bench.benchmark.configs.datasets.gpqa.gpqa_gen_0_shot_str import gpqa_datasets
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content
from step5_audited_api import Step5AuditedAPIChat

datasets = gpqa_datasets
datasets[0]["path"] = {str(csv_path.parent)!r}
models = [dict(
    attr="service", type=Step5AuditedAPIChat,
    abbr="step5-a3-bf16-int8-indexer-gpqa-diamond",
    path={str(args.model_path)!r}, model={args.model!r},
    host_ip={args.host_ip!r}, host_port={args.host_port},
    stream=False, request_rate=0, use_timestamp=False,
    retry={args.retry}, api_key="", trust_remote_code=False,
    max_out_len={args.max_out_len}, batch_size={args.batch_size},
    generation_kwargs=dict(temperature=1.0, top_p=0.95, top_k=0,
        seed={args.seed}, repetition_penalty=1.0, ignore_eos=False, n=1, reasoning_effort="high"),
    pred_postprocessor=dict(type=extract_non_reasoning_content),
    raw_response_dir={str(raw_dir)!r},
    request_timeout_seconds={args.request_timeout},
)]
"""


def tokenizer_preflight(args, source, csv_path):
    # CPU-only and offline: never use AutoTokenizer for the Step5 assets.
    sys.path.insert(0, str(source))
    from ais_bench.benchmark.configs.datasets.gpqa.gpqa_gen_0_shot_str import (
        gpqa_infer_cfg,
    )
    from ais_bench.benchmark.datasets.gpqa import GPQADataset
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        str(args.model_path), trust_remote_code=False, local_files_only=True
    )
    tokenizer_file = args.model_path / "tokenizer.json"
    raw = Tokenizer.from_file(str(tokenizer_file))
    original = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    loaded = json.loads(tokenizer.backend_tokenizer.to_str())
    components = ("model", "pre_tokenizer", "normalizer", "decoder")
    for component in components:
        if original.get(component) != loaded.get(component):
            raise ValueError(f"Direct fast tokenizer changed {component}")
    probe = "周末，老师带学生观察水鸟。"
    probe_ids = tokenizer.encode(probe, add_special_tokens=False)
    if not probe_ids or probe_ids != raw.encode(probe, add_special_tokens=False).ids:
        raise ValueError("Step5 Chinese tokenizer probe differs from tokenizer.json")
    data = GPQADataset.load(str(csv_path.parent), csv_path.name)
    if len(data) != EXPECTED_ROWS:
        raise ValueError("Pinned AISBench loader did not return 198 rows")
    prompt_template = gpqa_infer_cfg["prompt_template"]["template"]
    lengths = []
    prompt_hashes = []
    token_hashes = []
    for entry in data:
        prompt = prompt_template.format(**entry)
        messages = [{"role": "user", "content": prompt}]
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False, reasoning_effort="high"
        )
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort="high"
        )
        if tokens != raw.encode(rendered, add_special_tokens=False).ids:
            raise ValueError(
                f"Prompt {len(lengths)} differs from raw tokenizer.json IDs"
            )
        lengths.append(len(tokens))
        prompt_hashes.append(hashlib.sha256(prompt.encode()).hexdigest())
        token_hashes.append(hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
    required = max(lengths) + args.max_out_len
    if required > args.model_context:
        raise ValueError(
            f"Need context >= {required} ({max(lengths)} prompt + {args.max_out_len} output); "
            f"configured {args.model_context}. No automatic truncation is allowed."
        )
    return {
        "question_count": len(data),
        "reasoning_effort": "high",
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_max": max(lengths),
        "prompt_tokens_sum": sum(lengths),
        "required_context": required,
        "prompt_sha256": prompt_hashes,
        "prompt_token_ids_sha256": token_hashes,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_json_sha256": sha256(tokenizer_file),
        "raw_tokenizer_components_equal": list(components),
        "all_198_rendered_prompt_ids_match_raw_tokenizer": True,
        "chinese_probe_ids": probe_ids,
        "tokenizer_chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode()
        ).hexdigest(),
    }


def preflight(args, source, csv_path):
    result = tokenizer_preflight(args, source, csv_path)
    url = f"http://{args.host_ip}:{args.host_port}/v1/models"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=30) as response:
        server = json.load(response)
    matching = [item for item in server.get("data", []) if item.get("id") == args.model]
    if len(matching) != 1:
        raise ValueError(f"Expected exactly one served model named {args.model!r}")
    actual_limit = matching[0].get("max_model_len")
    if actual_limit is not None and actual_limit != args.model_context:
        raise ValueError(
            f"Server max_model_len={actual_limit} differs from --model-context={args.model_context}"
        )
    result["server_models"] = server
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-ip", required=True)
    parser.add_argument("--host-port", type=int, default=8000)
    parser.add_argument("--model", default="step5-a3-int8")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Client-visible original tokenizer/checkpoint",
    )
    parser.add_argument(
        "--model-context", type=int, required=True, help="Actual served max_model_len"
    )
    parser.add_argument("--max-out-len", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=431)
    parser.add_argument(
        "--retry",
        type=int,
        default=1,
        help="AISBench total attempt count; 1 means no retry",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=3600,
        help="Bounded seconds per attempt, including prefill and generation",
    )
    parser.add_argument(
        "--offline-preflight",
        action="store_true",
        help="Validate all 198 prompts on CPU; never contact the API",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New run directory, never overwritten",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.max_out_len < MIN_OUTPUT_TOKENS or args.model_context <= args.max_out_len:
        parser.error(
            "Use >=32768 output tokens and a larger model context; no silent answer shortening"
        )
    if (
        args.batch_size < 1
        or args.retry < 1
        or not 0 < args.host_port < 65536
        or not 0 < args.request_timeout < float("inf")
    ):
        parser.error("Invalid concurrency, attempts, finite timeout or port")
    if args.execute and args.offline_preflight:
        parser.error("--execute and --offline-preflight are mutually exclusive")
    if args.output.exists():
        parser.error("Output exists; use a fresh run directory")
    args.model_path = args.model_path.resolve()
    args.output = args.output.resolve()
    source, csv_path, manifest, data_record = verify_inputs()
    args.output.mkdir(parents=True, exist_ok=False)
    config = args.output / "gpqa_config.py"
    config.write_text(
        make_config(args, csv_path, args.output / "raw_responses"), encoding="utf-8"
    )
    command = [
        sys.executable,
        "-m",
        "ais_bench.benchmark.cli.main",
        str(config),
        "--mode",
        "all",
        "--dump-eval-details",
        "--merge-ds",
        "--num-warmups",
        "0",
        "--work-dir",
        str(args.output / "aisbench"),
    ]
    plan = {
        "schema": 1,
        "status": "prepared",
        "aisbench_commit": COMMIT,
        "dataset": "GPQA Diamond",
        "question_count": EXPECTED_ROWS,
        "samples_per_question": 1,
        "acceptance": {
            "reference_accuracy_percent": 93.43,
            "max_degradation_percentage_points": 1.0,
            "minimum_correct_answers_for_198": 184,
            "higher_accuracy_also_passes": True,
            "policy": "one frozen full run; no answer-selective resampling or completed-answer retries",
        },
        "data": data_record,
        "source": manifest,
        "command": command,
        "max_output_tokens": args.max_out_len,
        "max_total_generated_tokens": EXPECTED_ROWS * args.max_out_len,
        "model_context": args.model_context,
        "batch_size": args.batch_size,
        "request_attempts": args.retry,
        "request_timeout_seconds": args.request_timeout,
        "sampling": {
            "reasoning_effort": "high",
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 0,
            "seed": args.seed,
            "repetition_penalty": 1.0,
            "ignore_eos": False,
            "n": 1,
        },
        "hardware": "A3 migrated deployment; topology recorded in results/server-*/deploy.conf",
        "checkpoint": "full BF16",
        "indexer": "dynamic INT8 + decomposed NPU region selection",
        "official_score_comparable": False,
        "official_difference": "Published 93.43 uses 950DT + W8A8-MXFP8; exact sampling was not disclosed",
        "evaluation_policy": "official GPQA first_option_postprocess on final API content only",
        "files": {
            name: sha256(HERE / name)
            for name in ("run_gpqa.py", "step5_audited_api.py", "audit_results.py")
        },
        "config_sha256": sha256(config),
    }
    plan_path = args.output / "run.json"

    def save():
        plan_path.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    save()
    if args.offline_preflight:
        plan["preflight"] = tokenizer_preflight(args, source, csv_path)
        plan["status"] = "offline_cpu_preflight_passed_no_api_requests"
        save()
        print(
            json.dumps(
                {
                    "status": plan["status"],
                    "run": str(plan_path),
                    "prompt_tokens_max": plan["preflight"]["prompt_tokens_max"],
                }
            )
        )
        return 0
    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "prepared_not_executed",
                    "run": str(plan_path),
                    "command": command,
                },
                ensure_ascii=False,
            )
        )
        return 0
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(HERE), str(source), environment.get("PYTHONPATH", ""))
    )
    try:
        plan["preflight"] = preflight(args, source, csv_path)
        plan["status"] = "running"
        plan["start_unix_seconds"] = time.time()
        save()
        with (args.output / "aisbench.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=source,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        plan["returncode"] = code
        from audit_results import audit

        result = audit(args.output)
        (args.output / "audit.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        plan["status"] = (
            "complete"
            if code == 0 and result["status"] == "complete"
            else "failed_or_incomplete"
        )
        plan["audit_status"] = result["status"]
        plan["end_unix_seconds"] = time.time()
        save()
        return code or (0 if result["status"] == "complete" else 2)
    except Exception as error:
        plan["status"] = "failed"
        plan["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
