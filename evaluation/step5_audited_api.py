"""AISBench adapter: preserve complete responses and grade only final content.

This is evaluation instrumentation, not a model, prompt, or answer-parser
change. Raw responses retain reasoning_content, content, finish_reason and
usage exactly as returned. AISBench's official GPQA parser receives only
message.content; absent final content stays empty rather than being guessed
from an unfinished reasoning trace.
"""

import json
import os
import time
import uuid
from pathlib import Path

import aiohttp
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.registry import MODELS


@MODELS.register_module()
class Step5AuditedAPIChat(VLLMCustomAPIChat):
    def __init__(
        self, raw_response_dir: str, request_timeout_seconds: float = 3600, **kwargs
    ):
        if kwargs.get("stream", False):
            raise ValueError(
                "This frozen audit adapter requires non-streaming responses"
            )
        super().__init__(**kwargs)
        self.raw_response_dir = Path(raw_response_dir)
        self.raw_response_dir.mkdir(parents=True, exist_ok=True)
        self.failure_dir = self.raw_response_dir.parent / "raw_failures"
        self.failure_dir.mkdir(parents=True, exist_ok=True)
        if not 0 < request_timeout_seconds < float("inf"):
            raise ValueError("Request timeout must be finite and positive")
        self.request_timeout = aiohttp.ClientTimeout(
            total=request_timeout_seconds, connect=30
        )
        self._requests = {}

    def _save_failure(self, output, **details):
        record = dict(
            schema=1,
            received_unix_seconds=time.time(),
            pid=os.getpid(),
            request_uuid=output.uuid,
            data_id=getattr(output, "data_id", None),
            request=self._requests.get(output.uuid),
            **details,
        )
        path = self.failure_dir / f"{output.uuid}-{uuid.uuid4().hex}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")

    async def text_infer(self, request_body, output):
        # Preserve upstream non-streaming semantics, with bounded time and full
        # HTTP failure evidence instead of discarding the server's error body.
        await output.record_time_point()
        try:
            async with self.session.post(
                url=self.url,
                json=request_body,
                headers=self.headers,
                timeout=self.request_timeout,
            ) as response:
                raw_data = await response.text()
                await output.record_time_point()
                if response.status != 200:
                    self._save_failure(
                        output,
                        kind="http",
                        status=response.status,
                        reason=response.reason,
                        body=raw_data,
                    )
                    output.success = False
                    output.error_info = (
                        f"HTTP {response.status} {response.reason}: {raw_data[:2000]}"
                    )
                    return
                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    self._save_failure(
                        output, kind="invalid_json", status=200, body=raw_data
                    )
                    output.success = False
                    output.error_info = "HTTP 200 contained invalid JSON; full body retained in raw_failures"
                    raise
                await self.parse_text_response(data, output)
                self._record_response_anomaly_payload(data, output)
                output.success = True
        except json.JSONDecodeError:
            raise
        except Exception as error:
            self._save_failure(
                output,
                kind="transport_or_parse",
                error_type=type(error).__name__,
                error=str(error),
            )
            raise

    async def get_request_body(self, input_data, max_out_len, output, **args):
        body = await super().get_request_body(input_data, max_out_len, output, **args)
        self._requests[output.uuid] = body
        return body

    async def parse_text_response(self, json_content, output):
        await super().parse_text_response(json_content, output)
        record = {
            "schema": 1,
            "received_unix_seconds": time.time(),
            "pid": os.getpid(),
            "request_uuid": output.uuid,
            "data_id": getattr(output, "data_id", None),
            "request": self._requests.pop(output.uuid, None),
            "response": json_content,
            "evaluation_content": output.content or "",
            "evaluation_policy": "API final content only; official AISBench GPQA postprocessors",
        }
        path = self.raw_response_dir / f"{output.uuid}-{uuid.uuid4().hex}.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")
        # Output.get_prediction otherwise returns naked reasoning when final
        # content is empty. Raw reasoning is retained in the record above.
        output.reasoning_content = ""
