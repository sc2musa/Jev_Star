"""OpenAI-compatible Chat Completions strategic planner, independent of the SC2 callback loop."""

import asyncio
import copy
import json
import logging
import math
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .astra_planner import (
    ADVISORY_PLANNER_INSTRUCTIONS,
    PLANNER_INSTRUCTIONS,
    PLAN_SCHEMA,
    PlannerError,
    validate_plan,
)


logger = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_RESPONSE_FORMAT = "json_object"
VALID_RESPONSE_FORMATS = ("json_object", "none")
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB upper bound on decompressed HTTP response body

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off", ""}


def _reject_non_finite(token: str):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {token}")
    return value


def _parse_positive_int(raw, name: str, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise ValueError(f"{name} must be a boolean (0/1/true/false)")


def _validate_api_key(key: str) -> None:
    if any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in key):
        raise ValueError("JEV_PLANNER_API_KEY must contain only printable ASCII characters")


def _validate_utf8(value) -> None:
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, list):
        for item in value:
            _validate_utf8(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            _validate_utf8(k)
            _validate_utf8(v)


def _redact_text(text: str, secret: str | None) -> str:
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    return _BEARER_RE.sub("Bearer [REDACTED]", cleaned)


def resolve_endpoint_url(base_url: str | None) -> tuple[str, bool]:
    """Validate an OpenAI-compatible base URL and return (completions_url, is_local)."""
    raw = (base_url if base_url is not None else os.environ.get("JEV_PLANNER_BASE_URL", "")).strip()
    parsed = urlparse(raw)
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment or parsed.params:
        raise ValueError(
            "Planner base URL must not contain credentials (userinfo), query parameters, or fragments"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Planner base URL contains an invalid port") from exc
    hostname = (parsed.hostname or "").lower()
    is_local = parsed.scheme == "http" and hostname in _LOCAL_HOSTS
    if not hostname or (parsed.scheme != "https" and not is_local):
        raise ValueError(
            "Configure --planner-base-url or JEV_PLANNER_BASE_URL with an https:// URL "
            "(or http://localhost / 127.0.0.1 / ::1 for a local server)"
        )
    host_display = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_display}:{port}" if port is not None else host_display
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return f"{parsed.scheme}://{netloc}{path}", is_local


def resolve_api_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_output_tokens: int | None = None,
    response_format: str | None = None,
    reasoning_effort: str | None = None,
    thinking: bool | None = None,
) -> dict:
    """Resolve and validate API planner settings before launching SC2."""
    url, is_local = resolve_endpoint_url(base_url)
    resolved_key = (api_key if api_key is not None else os.environ.get("JEV_PLANNER_API_KEY", "")).strip()
    if not resolved_key and not is_local:
        raise ValueError("Configure JEV_PLANNER_API_KEY for remote --planner api endpoints")
    if resolved_key:
        _validate_api_key(resolved_key)
    resolved_model = (model if model is not None else os.environ.get("JEV_PLANNER_MODEL", "")).strip()
    if not resolved_model:
        raise ValueError("Configure --planner-model or JEV_PLANNER_MODEL when using --planner api")
    resolved_max_tokens = _parse_positive_int(
        max_output_tokens if max_output_tokens is not None else os.environ.get("JEV_PLANNER_MAX_OUTPUT"),
        "planner max_output_tokens",
        DEFAULT_MAX_OUTPUT_TOKENS,
    )
    resolved_format = (
        response_format
        if response_format is not None
        else os.environ.get("JEV_PLANNER_RESPONSE_FORMAT", DEFAULT_RESPONSE_FORMAT)
    ).strip().lower()
    if resolved_format not in VALID_RESPONSE_FORMATS:
        raise ValueError(f"response_format must be one of {VALID_RESPONSE_FORMATS}")
    resolved_effort = (
        reasoning_effort
        if reasoning_effort is not None
        else os.environ.get("JEV_PLANNER_REASONING_EFFORT", "")
    ).strip() or None
    resolved_thinking = (
        bool(thinking)
        if thinking is not None
        else _parse_bool_env("JEV_PLANNER_THINKING", default=False)
    )
    return {
        "url": url,
        "api_key": resolved_key or None,
        "model": resolved_model,
        "max_output_tokens": resolved_max_tokens,
        "response_format": resolved_format,
        "reasoning_effort": resolved_effort,
        "thinking": resolved_thinking,
    }


def _extract_message_text(message) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _strip_code_fence(text: str) -> str:
    """Strip a single outer ``` or ```json fence in strictly O(n) time."""
    stripped = text.strip()
    if not (stripped.startswith("```") and stripped.endswith("```")):
        return stripped
    first_nl = stripped.find("\n")
    if first_nl == -1:
        return stripped
    header = stripped[3:first_nl].strip().lower()
    if header not in ("", "json"):
        return stripped
    last_nl = stripped.rfind("\n")
    if last_nl <= first_nl or stripped[last_nl + 1:].strip() != "```":
        return stripped
    return stripped[first_nl + 1:last_nl].strip()


def parse_json_content(text: str):
    """Parse strict finite JSON from a raw reply or a fenced ```json ... ``` code block."""
    stripped = _strip_code_fence(text)
    parsed = json.loads(stripped, parse_constant=_reject_non_finite, parse_float=_parse_finite_float)
    _validate_utf8(parsed)
    return parsed


def _extract_usage(reply: dict) -> dict:
    raw = reply.get("usage")
    if not isinstance(raw, dict):
        return {}
    usage = {}
    prompt_tokens = raw.get("prompt_tokens")
    completion_tokens = raw.get("completion_tokens")
    if type(prompt_tokens) is int and prompt_tokens >= 0:
        usage["input_tokens"] = prompt_tokens
    if type(completion_tokens) is int and completion_tokens >= 0:
        usage["output_tokens"] = completion_tokens
    return usage


def _http_status_error_category(status_code: int) -> str:
    if status_code in (401, 403):
        return "api_auth_error"
    if status_code == 429:
        return "api_rate_limit"
    return f"api_http_{status_code}"


class ApiPlannerClient:
    """Async strategic planner backed by any OpenAI-compatible /chat/completions endpoint."""

    backend = "api"

    def __init__(
        self,
        output_dir=None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        plan_mode: str = "constrained",
        max_output_tokens: int | None = None,
        response_format: str | None = None,
        reasoning_effort: str | None = None,
        thinking: bool | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ):
        if plan_mode not in ("constrained", "advisory"):
            raise ValueError(f"Unsupported plan_mode: {plan_mode}")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if type(max_response_bytes) is not int or max_response_bytes < 1:
            raise ValueError("max_response_bytes must be a positive integer")
        config = resolve_api_config(
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_output_tokens=max_output_tokens,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            thinking=thinking,
        )
        self.url = config["url"]
        self.model = config["model"]
        self.timeout = float(timeout)
        self.plan_mode = plan_mode
        self.max_output_tokens = config["max_output_tokens"]
        self.response_format = config["response_format"]
        self.effort = config["reasoning_effort"]
        self.thinking = config["thinking"]
        self.max_response_bytes = max_response_bytes
        self.instructions = ADVISORY_PLANNER_INSTRUCTIONS if plan_mode == "advisory" else PLANNER_INSTRUCTIONS
        self.directory = Path(output_dir) / "planner" if output_dir is not None else None
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._api_key = config["api_key"]
        self._request_headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=self.timeout)
        self._closed = False

    def _build_body(self, payload: dict) -> dict:
        user_payload = {"schema": PLAN_SCHEMA, "observation": payload}
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
            ],
            "max_tokens": self.max_output_tokens,
        }
        if self.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self.thinking:
            body["thinking"] = {"type": "enabled"}
        if self.effort:
            body["reasoning_effort"] = self.effort
        return body

    def _write_artifact(self, filename: str, text: str) -> None:
        if self.directory is None:
            return
        safe = _redact_text(text, self._api_key).encode("utf-8", errors="replace").decode("utf-8")
        try:
            (self.directory / filename).write_text(safe, encoding="utf-8")
        except OSError:
            logger.debug("Failed to write planner artifact %s", filename, exc_info=True)

    async def _post_bounded(self, body: dict) -> bytes:
        async with self._http.stream(
            "POST",
            self.url,
            json=body,
            headers=self._request_headers,
            timeout=self.timeout,
        ) as response:
            if response.status_code >= 400:
                raise PlannerError(_http_status_error_category(response.status_code))
            chunks = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self.max_response_bytes:
                    raise PlannerError("api_response_too_large")
                chunks.append(chunk)
            return b"".join(chunks)

    async def plan(self, request_id: int, payload: dict) -> dict:
        if self._closed:
            raise PlannerError("planner_closed")
        body = self._build_body(copy.deepcopy(payload))
        self._write_artifact(f"request-{request_id:04d}.json", json.dumps(body, ensure_ascii=False))
        try:
            raw_bytes = await asyncio.wait_for(self._post_bounded(body), timeout=self.timeout)
        except PlannerError:
            raise
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise PlannerError("api_timeout") from None
        except httpx.HTTPError:
            raise PlannerError("api_network_error") from None

        try:
            reply = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_non_finite,
                parse_float=_parse_finite_float,
            )
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise PlannerError("api_invalid_response_json") from None
        if not isinstance(reply, dict):
            raise PlannerError("api_invalid_response_json")

        usage = _extract_usage(reply)
        choices = reply.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            if usage:
                return {"plan": {}, "usage": usage, "model": self.model, "validation_error": "api_empty_choices"}
            raise PlannerError("api_empty_choices")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            if usage:
                return {"plan": {}, "usage": usage, "model": self.model, "validation_error": "api_output_limit"}
            raise PlannerError("api_output_limit")
        if finish_reason not in ("stop", None):
            if usage:
                return {"plan": {}, "usage": usage, "model": self.model, "validation_error": "api_incomplete_response"}
            raise PlannerError("api_incomplete_response")

        text = _extract_message_text(choice.get("message"))
        self._write_artifact(f"plan-{request_id:04d}.txt", text)
        if not text.strip():
            return {"plan": {}, "usage": usage, "model": self.model, "validation_error": "invalid_plan_json"}

        try:
            raw_plan = parse_json_content(text)
        except (ValueError, UnicodeEncodeError, RecursionError):
            return {"plan": {}, "usage": usage, "model": self.model, "validation_error": "invalid_plan_json"}

        try:
            targets = payload.get("state", {}).get("navigation", {}).get("targets")
            plan = validate_plan(
                raw_plan,
                payload.get("action_catalog"),
                {t["id"] for t in targets} if targets is not None else None,
            )
        except PlannerError as exc:
            return {"plan": {}, "usage": usage, "model": self.model, "validation_error": str(exc)}
        return {"plan": plan, "usage": usage, "model": self.model}

    async def close(self):
        if self._closed:
            return
        self._closed = True
        if self._owns_http:
            await self._http.aclose()
