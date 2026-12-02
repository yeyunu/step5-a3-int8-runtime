"""A short text smoke and a >4096-token history smoke; never GPQA samples."""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from transformers import PreTrainedTokenizerFast

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
parser.add_argument("--timeout", type=int, default=1800)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(args.base_url + "/v1/models", timeout=30) as response:
    models = json.load(response)
(args.output / "models.json").write_text(json.dumps(models, indent=2))
tokenizer = PreTrainedTokenizerFast.from_pretrained("/model", local_files_only=True)


def send(name, text, max_tokens):
    messages = [{"role": "user", "content": text}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    payload = {
        "model": "step5-a3-int8", "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "seed": 431, "stream": False,
    }
    record = {"name": name, "request": payload, "prompt_tokens_cpu": len(ids)}
    (args.output / f"{name}-request.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    request = urllib.request.Request(
        args.base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    start = time.monotonic()
    try:
        with opener.open(request, timeout=args.timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        raw = error.read()
        (args.output / f"{name}-http-error.txt").write_bytes(raw)
        raise
    elapsed = time.monotonic() - start
    (args.output / f"{name}-response.json").write_bytes(raw)
    data = json.loads(raw)
    choice = data["choices"][0]
    content = choice["message"].get("content")
    record = {
        "name": name, "status": status, "elapsed_seconds": elapsed,
        "usage": data.get("usage"), "finish_reason": choice.get("finish_reason"),
        "content": content,
        "reasoning_characters": len(choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or ""),
    }
    (args.output / f"{name}-summary.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(json.dumps(record, ensure_ascii=False), flush=True)
    assert status == 200 and isinstance(content, str) and content.strip(), record
    assert choice.get("finish_reason") != "length", "Smoke ended before a complete answer"
    expected = '15' if name == 'short' else '48217'
    assert re.search(r'(?<![0-9])' + expected + r'(?![0-9])', content), record
    return record


short = send("short", "请只回答：7 加 8 等于多少？", 1024)
padding = "This is a neutral padding sentence used only for an inference smoke test. "
long_text = (
    "Remember this verification code: 48217.\n" + padding * 430
    + "\nReturn only the verification code provided at the beginning."
)
long_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": long_text}], tokenize=True,
    add_generation_prompt=True, return_dict=False,
)
assert len(long_ids) > 4105, len(long_ids)
long = send("long-history", long_text, 1024)
result = {"short": short, "long_history": long, "long_prompt_tokens": len(long_ids)}
(args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
