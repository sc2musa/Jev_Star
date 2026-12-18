"""Offline unit tests for the OpenAI-compatible strategic API planner."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sc2_rl_agent.starcraftenv_test.agent import api_planner
from sc2_rl_agent.starcraftenv_test.agent.astra_planner import (
    ADVISORY_PLANNER_INSTRUCTIONS,
    PLANNER_INSTRUCTIONS,
    PlannerError,
    StrategicPlanner,
)
from sc2_rl_agent.starcraftenv_test.utils import run_logging


def _valid_plan():
    return {
        "objective": "Expand to natural and stabilize economy",
        "goals": [
            {"action_id": 0, "target": 24},
            {"action_id": 21, "target": 2},
            {"action_id": 22, "target": 3},
        ],
        "worker_target": 28,
        "base_target": 2,
        "allowed_spending_actions": [0, 1, 2, 21, 22, 24],
        "reserve_for_action": 21,
        "reserve_after_workers": 18,
        "army_posture": "defend",
        "attack_min_army": 30,
        "retreat_below_army": 12,
        "min_posture_seconds": 15,
        "guidance": "Hold the natural ramp and keep Probe production steady.",
        "priority_action": 0,
        "production_priority": [21, 0, 22],
        "army_target_id": "home",
    }


def _sample_payload():
    return {
        "state": {"navigation": {"targets": [{"id": "home"}, {"id": "enemy_natural"}]}},
        "action_catalog": {"0": {"exists_in_game_version": True}, "21": {"exists_in_game_version": True}},
        "request_context": {"game_seconds": 60.0},
    }


def _mock_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class ConfigResolutionTests(unittest.TestCase):
    def test_remote_https_requires_api_key_and_rejects_remote_http(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "https://"):
                api_planner.resolve_api_config(base_url="http://example.com/v1", api_key="k", model="m")
            with self.assertRaisesRegex(ValueError, "JEV_PLANNER_API_KEY"):
                api_planner.resolve_api_config(base_url="https://api.example.com/v1", model="m")
            with self.assertRaisesRegex(ValueError, "JEV_PLANNER_MODEL"):
                api_planner.resolve_api_config(base_url="https://api.example.com/v1", api_key="k")

    def test_rejects_url_credentials_query_fragment_invalid_port_and_bad_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            for bad_url in (
                "https://bob:pw@example.org/v1",
                "https://example.org/v1?token=abcdef",
                "https://example.org/v1#frag",
                "https://example.org:99999/v1",
            ):
                with self.subTest(bad_url=bad_url):
                    with self.assertRaises(ValueError):
                        api_planner.resolve_api_config(base_url=bad_url, api_key="sk-ok", model="m")
            for bad_key in ("sk-bad\r\nX-Inject: 1", "sk-unicode-\u00e9"):
                with self.subTest(bad_key=bad_key):
                    with self.assertRaises(ValueError) as ctx:
                        api_planner.resolve_api_config(base_url="https://example.org/v1", api_key=bad_key, model="m")
                    self.assertNotIn(bad_key, str(ctx.exception))

    def test_local_http_allows_omitted_key_and_avoids_duplicate_suffix(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = api_planner.resolve_api_config(base_url="http://127.0.0.1:8000/v1", model="local-qwen")
            self.assertEqual(cfg["url"], "http://127.0.0.1:8000/v1/chat/completions")
            self.assertIsNone(cfg["api_key"])
            self.assertEqual(cfg["max_output_tokens"], 4096)
            self.assertEqual(cfg["response_format"], "json_object")
            self.assertFalse(cfg["thinking"])
            self.assertIsNone(cfg["reasoning_effort"])

            cfg2 = api_planner.resolve_api_config(
                base_url="http://localhost:11434/v1/chat/completions",
                model="llama3",
            )
            self.assertEqual(cfg2["url"], "http://localhost:11434/v1/chat/completions")

    def test_env_overrides_and_validation(self):
        env = {
            "JEV_PLANNER_BASE_URL": "https://api.example.com/v1/",
            "JEV_PLANNER_API_KEY": "sk-test",
            "JEV_PLANNER_MODEL": "my-model",
            "JEV_PLANNER_MAX_OUTPUT": "8192",
            "JEV_PLANNER_RESPONSE_FORMAT": "none",
            "JEV_PLANNER_REASONING_EFFORT": "low",
            "JEV_PLANNER_THINKING": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = api_planner.resolve_api_config()
            self.assertEqual(cfg["url"], "https://api.example.com/v1/chat/completions")
            self.assertEqual(cfg["model"], "my-model")
            self.assertEqual(cfg["max_output_tokens"], 8192)
            self.assertEqual(cfg["response_format"], "none")
            self.assertEqual(cfg["reasoning_effort"], "low")
            self.assertTrue(cfg["thinking"])

        with patch.dict(os.environ, {**env, "JEV_PLANNER_MAX_OUTPUT": "0"}, clear=True):
            with self.assertRaises(ValueError):
                api_planner.resolve_api_config()
        with patch.dict(os.environ, {**env, "JEV_PLANNER_RESPONSE_FORMAT": "xml"}, clear=True):
            with self.assertRaises(ValueError):
                api_planner.resolve_api_config()
        with patch.dict(os.environ, {**env, "JEV_PLANNER_THINKING": "maybe"}, clear=True):
            with self.assertRaises(ValueError):
                api_planner.resolve_api_config()


class ApiPlannerClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_plan_with_fenced_json_and_artifact_logging(self):
        seen = {}

        def handler(request: httpx.Request):
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content.decode("utf-8"))
            fenced = "```json\n" + json.dumps(_valid_plan()) + "\n```"
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": fenced}}],
                    "usage": {"prompt_tokens": 320, "completion_tokens": 110},
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            http = _mock_client(handler)
            client = api_planner.ApiPlannerClient(
                tmp,
                base_url="https://api.example.com/v1",
                api_key="sk-secret",
                model="test-model",
                plan_mode="advisory",
                response_format="none",
                reasoning_effort="low",
                thinking=True,
                http_client=http,
            )
            try:
                result = await client.plan(1, _sample_payload())
            finally:
                await client.close()
                await http.aclose()

            self.assertEqual(seen["url"], "https://api.example.com/v1/chat/completions")
            self.assertEqual(seen["auth"], "Bearer sk-secret")
            self.assertEqual(seen["body"]["messages"][0]["content"], ADVISORY_PLANNER_INSTRUCTIONS)
            self.assertNotIn("response_format", seen["body"])
            self.assertEqual(seen["body"]["thinking"], {"type": "enabled"})
            self.assertEqual(seen["body"]["reasoning_effort"], "low")
            self.assertEqual(result["model"], "test-model")
            self.assertEqual(result["usage"], {"input_tokens": 320, "output_tokens": 110})
            self.assertEqual(result["plan"]["objective"], _valid_plan()["objective"])
            self.assertTrue((Path(tmp) / "planner" / "request-0001.json").is_file())
            self.assertTrue((Path(tmp) / "planner" / "plan-0001.txt").is_file())

    async def test_multipart_content_and_default_constrained_options(self):
        seen = {}

        def handler(request: httpx.Request):
            seen["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": [{"type": "text", "text": json.dumps(_valid_plan())}]},
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 25},
                },
            )

        http = _mock_client(handler)
        client = api_planner.ApiPlannerClient(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            http_client=http,
        )
        try:
            result = await client.plan(1, _sample_payload())
        finally:
            await client.close()
            await http.aclose()

        self.assertEqual(seen["body"]["messages"][0]["content"], PLANNER_INSTRUCTIONS)
        self.assertEqual(seen["body"]["response_format"], {"type": "json_object"})
        self.assertNotIn("thinking", seen["body"])
        self.assertNotIn("reasoning_effort", seen["body"])
        self.assertEqual(result["usage"], {"input_tokens": 50, "output_tokens": 25})

    async def test_validation_and_json_errors_preserve_usage_for_scheduler(self):
        bad_plan = {**_valid_plan(), "retreat_below_army": 40, "attack_min_army": 30}
        replies = [
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "not json"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(bad_plan)}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 35},
                },
            ),
        ]

        http = _mock_client(lambda _req: replies.pop(0))
        client = api_planner.ApiPlannerClient(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            http_client=http,
        )
        try:
            r1 = await client.plan(1, _sample_payload())
            r2 = await client.plan(2, _sample_payload())
        finally:
            await client.close()
            await http.aclose()

        self.assertEqual(r1["validation_error"], "invalid_plan_json")
        self.assertEqual(r1["usage"], {"input_tokens": 100, "output_tokens": 20})
        self.assertEqual(r2["validation_error"], "retreat_threshold_must_be_below_attack_threshold")
        self.assertEqual(r2["usage"], {"input_tokens": 120, "output_tokens": 35})

    async def test_http_and_protocol_errors_map_to_bounded_planner_errors(self):
        cases = [
            ("timeout", lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=req)), "api_timeout"),
            ("network", lambda req: (_ for _ in ()).throw(httpx.ConnectError("down", request=req)), "api_network_error"),
            ("auth_401", lambda _req: httpx.Response(401, text="bad key sk-secret"), "api_auth_error"),
            ("rate_429", lambda _req: httpx.Response(429, text="rate limit"), "api_rate_limit"),
            ("server_503", lambda _req: httpx.Response(503, text="unavailable"), "api_http_503"),
            ("non_json", lambda _req: httpx.Response(200, text="<html>oops</html>"), "api_invalid_response_json"),
            ("empty_choices", lambda _req: httpx.Response(200, json={"choices": []}), "api_empty_choices"),
            (
                "truncated",
                lambda _req: httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}),
                "api_output_limit",
            ),
            (
                "filtered",
                lambda _req: httpx.Response(200, json={"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}),
                "api_incomplete_response",
            ),
        ]
        for label, handler, expected in cases:
            with self.subTest(label=label):
                http = _mock_client(handler)
                client = api_planner.ApiPlannerClient(
                    base_url="http://127.0.0.1:8000/v1",
                    model="local-model",
                    http_client=http,
                )
                try:
                    with self.assertRaisesRegex(PlannerError, f"^{expected}$"):
                        await client.plan(1, _sample_payload())
                finally:
                    await client.close()
                    await http.aclose()

    async def test_closed_client_refuses_new_requests(self):
        http = _mock_client(lambda _req: httpx.Response(200, json={"choices": []}))
        client = api_planner.ApiPlannerClient(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            http_client=http,
        )
        await client.close()
        await http.aclose()
        with self.assertRaisesRegex(PlannerError, "^planner_closed$"):
            await client.plan(1, _sample_payload())

    async def test_integrates_with_strategic_planner_scheduler(self):
        http = _mock_client(
            lambda _req: httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(_valid_plan())}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 80},
                },
            )
        )
        client = api_planner.ApiPlannerClient(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            http_client=http,
        )
        events = []
        planner = StrategicPlanner(client, lambda kind, **kw: events.append((kind, kw)))
        try:
            planner.tick(0, _sample_payload()["state"], _sample_payload()["action_catalog"])
            self.assertIsNotNone(planner.task)
            await planner.task
            planner.poll(22)
            self.assertIsNotNone(planner.active)
            self.assertEqual(planner.active["objective"], _valid_plan()["objective"])
            self.assertEqual(planner.stats["input_tokens"], 200)
            self.assertEqual(planner.stats["output_tokens"], 80)
            self.assertTrue(any(kind == "plan_accepted" for kind, _ in events))
        finally:
            await planner.close()
            await http.aclose()

    async def test_oversized_response_is_rejected_while_streaming(self):
        big = b'{"choices":[{"finish_reason":"stop","message":{"content":"' + (b"a" * 512) + b'"}}]}'
        http = _mock_client(lambda _req: httpx.Response(200, content=big))
        client = api_planner.ApiPlannerClient(
            base_url="http://127.0.0.1:8000/v1",
            model="local-model",
            max_response_bytes=128,
            http_client=http,
        )
        try:
            with self.assertRaisesRegex(PlannerError, "^api_response_too_large$"):
                await client.plan(1, _sample_payload())
        finally:
            await client.close()
            await http.aclose()

    async def test_malformed_numbers_surrogates_recursion_and_artifact_redaction(self):
        surrogate_plan = json.dumps(_valid_plan()).replace("Expand", "Expand\\ud800")
        deep_json = "[" * 1500 + "]" * 1500
        replies = [
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"x": 1e999, "echo": "sk-secret"}'}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": surrogate_plan}}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 9},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": deep_json}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 10},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "length", "message": {"content": "{"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            http = _mock_client(lambda _req: replies.pop(0))
            client = api_planner.ApiPlannerClient(
                tmp,
                base_url="https://api.example.com/v1",
                api_key="sk-secret",
                model="test-model",
                http_client=http,
            )
            try:
                r_inf = await client.plan(1, _sample_payload())
                r_surr = await client.plan(2, _sample_payload())
                r_deep = await client.plan(3, _sample_payload())
                r_trunc = await client.plan(4, _sample_payload())
            finally:
                await client.close()
                await http.aclose()

            self.assertEqual(r_inf["validation_error"], "invalid_plan_json")
            self.assertEqual(r_inf["plan"], {})
            self.assertEqual(r_inf["usage"], {"input_tokens": 11, "output_tokens": 7})
            saved = (Path(tmp) / "planner" / "plan-0001.txt").read_text(encoding="utf-8")
            self.assertNotIn("sk-secret", saved)
            self.assertIn("[REDACTED]", saved)

            self.assertEqual(r_surr["validation_error"], "invalid_plan_json")
            self.assertEqual(r_deep["validation_error"], "invalid_plan_json")
            self.assertEqual(r_trunc["validation_error"], "api_output_limit")
            self.assertEqual(r_trunc["usage"], {"input_tokens": 12, "output_tokens": 8})

    def test_run_log_reports_api_planner_billing(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = run_logging.RunLog(Path(tmp), {"run_id": "test"})
            try:
                log("planner_start", backend="api", model="my-model")
                log("planner_request", request_id=1, model="my-model", payload={})
                log("planner_response", request_id=1, model="my-model",
                    usage={"input_tokens": 10, "output_tokens": 5}, latency_ms=20.0)
                snap = log.metrics.snapshot()
            finally:
                log.close()
            self.assertEqual(snap["models"]["astra"]["billing"], "api_not_priced")
            self.assertIn("planner API cost are unknown", snap["cost_note"])

    def test_unclosed_code_fence_with_many_newlines_is_linear_time(self):
        import time
        malicious = "```json" + ("\n" * 20000) + "{}"
        started = time.perf_counter()
        with self.assertRaises(ValueError):
            api_planner.parse_json_content(malicious)
        self.assertLess(time.perf_counter() - started, 0.2)


if __name__ == "__main__":
    unittest.main()
