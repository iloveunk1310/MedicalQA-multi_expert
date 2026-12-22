"""Unit tests for model_wrappers dtype, mas_web.yaml config, AsyncLLMClient, Quyet ComplexityRouter, and ZeroShotAgent."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from app.agents.zeroshot import ZeroShotAgent
from app.core.async_llm import (
    AsyncLLMClient,
    RetrievalProfileConfig,
    RoleLLMConfig,
    extract_json_object,
    load_mas_config,
)
from app.core.router import (
    ComplexityRouter,
    build_quyet_messages,
    calibrated_choice_probs,
    parse_direct_letter,
)
from app.schemas import AskRequest
from model_wrappers import _resolve_compute_dtype


class _FakeAsyncOpenAI:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.handler(kwargs)

    async def close(self):
        return None


def _make_completion(text: str, pt: int = 20, ct: int = 1, top_lps=None):
    lp_obj = None
    if top_lps is not None:
        lp_items = [SimpleNamespace(token=t, logprob=v) for t, v in top_lps]
        lp_obj = SimpleNamespace(
            content=[
                SimpleNamespace(
                    token=top_lps[0][0],
                    logprob=top_lps[0][1],
                    top_logprobs=lp_items,
                )
            ]
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), logprobs=lp_obj)],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


class TestComputeDtypeAndConfig(unittest.TestCase):
    def test_resolve_compute_dtype_turing_fallback(self) -> None:
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "is_bf16_supported", return_value=False
        ):
            self.assertEqual(_resolve_compute_dtype(), torch.float16)

        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "is_bf16_supported", return_value=True
        ):
            self.assertEqual(_resolve_compute_dtype(), torch.bfloat16)

    def test_load_mas_web_profiles(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAS_PROFILE", None)
            os.environ.pop("MAS_ROUTER_MODE", None)
            local_cfg = load_mas_config("configs/mas_web.yaml", profile="local_4gb", load_env=False)
            self.assertEqual(local_cfg.retrieval.encoder_device, "cpu")
            self.assertEqual(local_cfg.retrieval.rerank_device, "cuda")
            self.assertEqual(local_cfg.retrieval.rerank_pool, 10)
            self.assertEqual(local_cfg.router.default_mode, "local")
            self.assertIn("Quyet-1.0-Medium.Q4_K_M.gguf", str(local_cfg.router.local.model_path))
            self.assertAlmostEqual(local_cfg.router.choice_temperature, 1.3313)
            self.assertEqual(local_cfg.judge.llm.max_tokens, 4096)
            self.assertEqual(local_cfg.experts["cot"].max_tokens, 2048)
            self.assertEqual(local_cfg.experts["rag"].max_tokens, 2048)

            colab_cfg = load_mas_config("configs/mas_web.yaml", profile="colab_t4", load_env=False)
            self.assertEqual(colab_cfg.retrieval.encoder_device, "cuda")
            self.assertEqual(colab_cfg.retrieval.rerank_pool, 20)
            self.assertEqual(colab_cfg.judge.llm.max_tokens, 4096)

    def test_env_override_router_mode(self) -> None:
        with patch.dict(os.environ, {"MAS_ROUTER_MODE": "api"}, clear=False):
            cfg = load_mas_config("configs/mas_web.yaml", profile="local_4gb", load_env=False)
            self.assertEqual(cfg.router.default_mode, "api")

    def test_default_rerank_threshold_and_early_stop_config(self) -> None:
        self.assertEqual(RetrievalProfileConfig().score_threshold, 0.5)
        for profile in ("local_4gb", "colab_t4"):
            cfg = load_mas_config("configs/mas_web.yaml", profile=profile, load_env=False)
            self.assertEqual(cfg.retrieval.score_threshold, 0.5)
            self.assertGreaterEqual(cfg.retrieval.score_threshold, 0.5)
            self.assertEqual(cfg.judge.early_stop_threshold, 8.5)


class TestSchemasAndJsonExtractor(unittest.TestCase):
    def test_ask_request_dynamic_mcq_options(self) -> None:
        req_free = AskRequest(question="Huyết áp bình thường?")
        self.assertFalse(req_free.is_mcq)
        self.assertIsNone(req_free.options)

        req_5 = AskRequest(
            question="Chọn đáp án đúng?",
            options=["Đáp án 1", "Đáp án 2", "Đáp án 3", "Đáp án 4", "Đáp án 5"],
            router_mode="local",
        )
        self.assertTrue(req_5.is_mcq)
        self.assertEqual(list(req_5.options.keys()), ["A", "B", "C", "D", "E"])

        with self.assertRaises(Exception):
            AskRequest(question="Ít lựa chọn", options=["Chỉ 1"])
        with self.assertRaises(Exception):
            AskRequest(question="Quá nhiều", options=[f"O{i}" for i in range(9)])

    def test_extract_json_object(self) -> None:
        self.assertEqual(extract_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(
            extract_json_object('Đây là kết quả:\n```json\n{"ok": true, "score": 8}\n```'),
            {"ok": True, "score": 8},
        )
        self.assertEqual(extract_json_object('Prefix {"nested": {"x": 2}} suffix'), {"nested": {"x": 2}})
        self.assertIsNone(extract_json_object("Không có JSON nào ở đây"))

    def test_chat_json_bumps_max_tokens_on_length_truncation(self) -> None:
        responses = [
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="length")],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=0),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"correctness": 9, "final_answer": "OK"}'),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
            ),
        ]
        fake = _FakeAsyncOpenAI(lambda kw: responses.pop(0))
        client = AsyncLLMClient(
            RoleLLMConfig(model_id="think-model", api_key="sk-test", max_tokens=1024),
            client=fake,
        )

        async def _run():
            parsed, meta = await client.chat_json([{"role": "user", "content": "Test"}])
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["correctness"], 9)
            self.assertEqual(fake.calls[0]["max_tokens"], 1024)
            self.assertGreaterEqual(fake.calls[1]["max_tokens"], 4096)
            self.assertEqual(meta["finish_reason"], "stop")
            # Original message list preserved (no empty assistant turn appended)
            self.assertEqual(len(fake.calls[1]["messages"]), 1)

        asyncio.run(_run())

    def test_chat_retries_on_429_and_503(self) -> None:
        class _HTTPErr(Exception):
            def __init__(self, code: int):
                super().__init__(f"Error code: {code}")
                self.status_code = code

        seq = [_HTTPErr(503), _HTTPErr(429), _make_completion("Thành công sau retry")]

        def _handler(_kw):
            item = seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        fake = _FakeAsyncOpenAI(_handler)
        client = AsyncLLMClient(
            RoleLLMConfig(model_id="gemini-test", api_key="sk-test", max_tokens=512),
            client=fake,
        )

        async def _fast_sleep(_delay: float) -> None:
            return None

        async def _run():
            with patch("asyncio.sleep", side_effect=_fast_sleep):
                res = await client.chat([{"role": "user", "content": "Hello"}])
            self.assertEqual(res["text"], "Thành công sau retry")
            self.assertEqual(len(fake.calls), 3)

        asyncio.run(_run())


class TestQuyetRouterAndZeroShot(unittest.TestCase):
    def test_calibrated_choice_probs_and_prompt(self) -> None:
        sys_p, msgs = build_quyet_messages("Định nghĩa sốt?")
        self.assertIn("decision model", sys_p)
        self.assertIn("A. LOW", msgs[0]["content"])
        self.assertIn("Answer with one letter.", msgs[0]["content"])

        label, conf, probs = calibrated_choice_probs(
            {"A": -0.1, "B": -2.5, "C": -4.0},
            temperature=1.3313,
        )
        self.assertEqual(label, "LOW")
        self.assertGreater(conf, 0.7)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=3)

        self.assertEqual(parse_direct_letter("C"), "HIGH")
        self.assertEqual(parse_direct_letter("b"), "MEDIUM")
        self.assertIsNone(parse_direct_letter("XYZ"))

    def test_router_local_api_switch_and_fallback(self) -> None:
        local_fake = _FakeAsyncOpenAI(
            lambda kw: _make_completion(
                "C",
                top_lps=[("C", -0.2), ("B", -1.8), ("A", -3.5)],
            )
        )
        api_fake = _FakeAsyncOpenAI(lambda kw: _make_completion("A"))

        local_client = AsyncLLMClient(
            RoleLLMConfig(model_id="Quyet-local", base_url="http://127.0.0.1:8081/v1"),
            client=local_fake,
        )
        api_client = AsyncLLMClient(
            RoleLLMConfig(model_id="gpt-4o-mini", api_key="sk-test"),
            client=api_fake,
        )
        router = ComplexityRouter(
            local_client=local_client,
            api_client=api_client,
            default_mode="local",
        )

        async def _run():
            d_local = await router.classify("Bệnh nhân suy thận dùng NSAID có an toàn?")
            self.assertEqual(d_local.router_mode, "local")
            self.assertEqual(d_local.label, "HIGH")
            self.assertIsNotNone(d_local.confidence)
            self.assertFalse(d_local.fallback_used)

            d_api = await router.classify("Huyết áp bình thường là gì?", mode_override="api")
            self.assertEqual(d_api.router_mode, "api")
            self.assertEqual(d_api.label, "LOW")
            self.assertIsNone(d_api.confidence)
            self.assertFalse(d_api.fallback_used)

            # Error fallback -> MEDIUM
            err_fake = _FakeAsyncOpenAI(lambda kw: (_ for _ in ()).throw(ConnectionError("down")))
            err_router = ComplexityRouter(
                local_client=AsyncLLMClient(
                    RoleLLMConfig(model_id="Quyet-local", base_url="http://127.0.0.1:8081/v1"),
                    client=err_fake,
                ),
                default_mode="local",
            )
            d_err = await err_router.classify("Câu hỏi test lỗi")
            self.assertEqual(d_err.label, "MEDIUM")
            self.assertTrue(d_err.fallback_used)

            # Garbage output fallback -> MEDIUM
            bad_fake = _FakeAsyncOpenAI(lambda kw: _make_completion("???"))
            bad_router = ComplexityRouter(
                api_client=AsyncLLMClient(
                    RoleLLMConfig(model_id="api", api_key="sk-test"),
                    client=bad_fake,
                ),
                default_mode="api",
            )
            d_bad = await bad_router.classify("Câu hỏi output rác")
            self.assertEqual(d_bad.label, "MEDIUM")
            self.assertTrue(d_bad.fallback_used)

            # ZeroShotAgent MCQ
            zs_fake = _FakeAsyncOpenAI(lambda kw: _make_completion("Đáp án: D", pt=30, ct=3))
            zs = ZeroShotAgent(AsyncLLMClient(RoleLLMConfig(model_id="zs", api_key="sk-test"), client=zs_fake))
            rep = await zs.answer("Câu hỏi?", {"A": "1", "B": "2", "C": "3", "D": "4"})
            self.assertEqual(rep.pred_answer, "D")
            self.assertEqual(rep.usage.total_tokens, 33)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
