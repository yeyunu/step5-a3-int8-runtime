"""Dependency-isolated tests; these never call a model API or an NPU."""

import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_results import answers, audit
from run_gpqa import verify_inputs

ROOT = Path(__file__).resolve().parent


class DummyBase:
    def __init__(self, **kwargs):
        self.url, self.headers = "http://unused.invalid", {}

    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        return {"messages": input_data, "max_tokens": max_out_len}

    async def parse_text_response(self, data, output):
        message = data["choices"][0]["message"]
        output.content = message.get("content") or ""
        output.reasoning_content = message.get("reasoning_content") or ""

    def _record_response_anomaly_payload(self, data, output):
        pass


class DummyOutput:
    uuid, data_id, content, reasoning_content = "test", 0, "", ""

    async def record_time_point(self):
        pass


class DummyResponse:
    def __init__(self, body, status=200):
        self.body, self.status, self.reason = body, status, "test reason"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return self.body


class DummySession:
    def __init__(self, response):
        self.response = response

    def post(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def adapter_class():
    packages = {}
    for name in (
        "ais_bench",
        "ais_bench.benchmark",
        "ais_bench.benchmark.models",
        "ais_bench.benchmark.registry",
        "aiohttp",
    ):
        packages[name] = types.ModuleType(name)
    packages["ais_bench.benchmark.models"].VLLMCustomAPIChat = DummyBase
    packages["ais_bench.benchmark.registry"].MODELS = types.SimpleNamespace(
        register_module=lambda: lambda cls: cls
    )
    packages["aiohttp"].ClientTimeout = lambda **kwargs: kwargs
    spec = importlib.util.spec_from_file_location(
        "test_adapter", ROOT / "step5_audited_api.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, packages):
        spec.loader.exec_module(module)
    return module.Step5AuditedAPIChat


class TestAudit(unittest.TestCase):
    def test_transport_and_final_only(self):
        cls = adapter_class()
        for kind in ("normal", "empty", "http", "timeout", "invalid_json"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory(dir=ROOT) as folder,
            ):
                model = cls(
                    str(Path(folder) / "raw_responses"), request_timeout_seconds=123
                )
                output = DummyOutput()
                data = {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "B",
                                "content": "A" if kind == "normal" else "",
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
                response = DummyResponse(json.dumps(data))
                if kind == "http":
                    response = DummyResponse("complete server error body", 500)
                elif kind == "timeout":
                    response = TimeoutError("bounded timeout")
                elif kind == "invalid_json":
                    response = DummyResponse("not JSON")
                model.session = DummySession(response)

                async def run(model=model, output=output):
                    body = await model.get_request_body([], 32768, output)
                    await model.text_infer(body, output)

                if kind in ("timeout", "invalid_json"):
                    with self.assertRaises((TimeoutError, json.JSONDecodeError)):
                        asyncio.run(run())
                else:
                    asyncio.run(run())
                self.assertEqual(
                    model.session.kwargs["timeout"], {"total": 123, "connect": 30}
                )
                if kind in ("normal", "empty"):
                    self.assertTrue(output.success)
                    self.assertEqual(output.reasoning_content, "")
                    raw = json.loads(
                        next(
                            (Path(folder) / "raw_responses").glob("*.json")
                        ).read_text()
                    )
                    self.assertEqual(raw["response"], data)
                    self.assertEqual(output.content, "A" if kind == "normal" else "")
                else:
                    failures = list((Path(folder) / "raw_failures").glob("*.json"))
                    self.assertEqual(len(failures), 1)
                    if kind == "http":
                        self.assertFalse(output.success)
                        self.assertEqual(
                            json.loads(failures[0].read_text())["body"],
                            "complete server error body",
                        )

    def test_full_coverage_and_empty_reasoning(self):
        _, csv_path, _, _ = verify_inputs()
        references = answers(csv_path)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            folder = Path(folder)
            raw_dir = folder / "raw_responses"
            raw_dir.mkdir()
            for i, answer in enumerate(references):
                data = {
                    "data_id": i,
                    "response": {
                        "choices": [
                            {
                                "message": {
                                    "content": f"The correct answer is ({answer})"
                                    if i
                                    else "",
                                    "reasoning_content": f"I think {answer}",
                                },
                                "finish_reason": "stop" if i else "length",
                            }
                        ],
                        "usage": {"completion_tokens": 10},
                    },
                }
                (raw_dir / f"{i}.json").write_text(json.dumps(data))
            official = folder / "aisbench/results/run"
            official.mkdir(parents=True)
            (official / "GPQA_diamond.json").write_text(
                json.dumps({"accuracy": 197 / 198 * 100})
            )
            result = audit(folder)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["correct"], 197)
            self.assertEqual(result["empty_final_content"], 1)
            self.assertEqual(result["length_truncations"], 1)
            (raw_dir / "1.json").unlink()
            result = audit(folder)
            self.assertEqual(result["status"], "incomplete_or_requires_review")
            self.assertIsNone(result["accuracy_percent"])


if __name__ == "__main__":
    unittest.main()
