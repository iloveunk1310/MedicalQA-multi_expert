"""Config loader for configs/mas_web.yaml and unified AsyncLLMClient."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
import yaml


def _is_retryable_llm_error(exc: BaseException) -> bool:
    """Return True for transient network, 429 rate-limit, and 5xx server overload errors."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    cls_name = type(exc).__name__
    if cls_name in ("RateLimitError", "InternalServerError", "APIConnectionError", "APITimeoutError"):
        return True
    return False


def _is_local_url(url: Optional[str]) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _clean_env(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    val = os.environ.get(name)
    if val is None:
        return None
    val = val.strip()
    return val if val else None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Robustly parse a JSON object from raw text, fenced markdown, or balanced braces."""
    if not text or not isinstance(text, str):
        return None
    raw = text.strip()

    # 1. Direct JSON parse
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # 2. Fenced code block ```json ... ```
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.IGNORECASE | re.DOTALL)
    for block in fenced:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    # 3. Balanced brace scan
    start = raw.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(raw)):
            ch = raw[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = raw[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        break
        start = raw.find("{", start + 1)

    return None


@dataclass
class RoleLLMConfig:
    backend: str = "openai_compatible"
    model_id: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model_path: Optional[str] = None
    max_tokens: int = 1024
    temperature: float = 0.0
    timeout_sec: float = 60.0
    enable_thinking: Optional[bool] = None
    device: str = "auto"
    quantization: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        if self.backend == "local_hf":
            return True
        if _is_local_url(self.base_url):
            return True
        return bool(self.api_key) and not str(self.api_key).startswith("sk-REPLACE_ME")


@dataclass
class RetrievalProfileConfig:
    kb_dir: str = "data/kb"
    index_dir: str = "data/kb/index"
    bm25_dir: str = "data/kb/index/bm25"
    retrieval_mode: str = "hybrid"
    encoder_model: str = "demdecuong/vihealthbert-base-word"
    encoder_device: str = "cpu"
    pooling: str = "mean"
    max_length: int = 256
    search_k: int = 50
    top_k: int = 3
    context_unit: str = "parent"
    rrf_k: int = 60
    w_dense: float = 1.0
    w_bm25: float = 1.0
    rerank: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_device: str = "cuda"
    rerank_pool: int = 10
    rerank_max_length: int = 512
    score_threshold: Optional[float] = 0.5


@dataclass
class RouterProfileConfig:
    default_mode: str = "local"
    choice_temperature: float = 1.3313
    timeout_sec: float = 15.0
    local: RoleLLMConfig = field(default_factory=RoleLLMConfig)
    api: RoleLLMConfig = field(default_factory=RoleLLMConfig)


@dataclass
class JudgeProfileConfig:
    llm: RoleLLMConfig = field(default_factory=RoleLLMConfig)
    pass_threshold: float = 7.5
    early_stop_threshold: float = 8.5
    default_max_rounds: int = 1
    max_allowed_rounds: int = 2


@dataclass
class StorageProfileConfig:
    sqlite_path: str = "results/web_traces/traces.db"
    jsonl_path: str = "results/web_traces/traces.jsonl"


@dataclass
class SamplesProfileConfig:
    vm14k_path: str = "test/data-processed-shuffled0.jsonl"
    max_vm14k_samples: int = 40


@dataclass
class MASProfileConfig:
    profile_name: str
    max_concurrency: int
    retrieval: RetrievalProfileConfig
    router: RouterProfileConfig
    experts: dict[str, RoleLLMConfig]
    judge: JudgeProfileConfig
    storage: StorageProfileConfig
    samples: SamplesProfileConfig


def _build_role_llm_config(
    raw: dict[str, Any],
    *,
    is_router_local: bool = False,
    default_timeout: float = 60.0,
) -> RoleLLMConfig:
    backend = str(raw.get("backend", "openai_compatible"))

    base_url = raw.get("base_url")
    base_url_env = _clean_env(raw.get("base_url_env"))
    fb_base_url_env = _clean_env(raw.get("fallback_base_url_env"))
    if is_router_local:
        env_url = _clean_env("QUYET_SERVER_URL")
        if env_url:
            base_url = env_url
    else:
        if base_url_env:
            base_url = base_url_env
        elif fb_base_url_env:
            base_url = fb_base_url_env

    api_key = _clean_env(raw.get("api_key_env"))
    if not api_key and raw.get("fallback_api_key_env"):
        api_key = _clean_env(raw.get("fallback_api_key_env"))

    model_id = str(raw.get("model_id", "gpt-4o-mini"))
    model_env_val = _clean_env(raw.get("model_env"))
    if model_env_val:
        model_id = model_env_val

    model_path = raw.get("model_path")
    if is_router_local:
        env_mp = _clean_env("QUYET_MODEL_PATH")
        if env_mp:
            model_path = env_mp

    if _is_local_url(base_url) and not api_key:
        api_key = "local-no-key"

    return RoleLLMConfig(
        backend=backend,
        model_id=model_id,
        base_url=base_url,
        api_key=api_key,
        model_path=model_path,
        max_tokens=int(raw.get("max_tokens", 1024)),
        temperature=float(raw.get("temperature", 0.0)),
        timeout_sec=float(raw.get("timeout_sec", default_timeout)),
        enable_thinking=raw.get("enable_thinking"),
        device=str(raw.get("device", "auto")),
        quantization=raw.get("quantization"),
    )


def load_mas_config(
    yaml_path: str | Path = "configs/mas_web.yaml",
    profile: Optional[str] = None,
    *,
    load_env: bool = True,
) -> MASProfileConfig:
    """Load hardware profile configuration from configs/mas_web.yaml with .env overrides."""
    if load_env:
        load_dotenv(override=False)

    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình MAS: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    profiles = data.get("profiles", {})
    chosen_profile = profile or _clean_env("MAS_PROFILE") or data.get("default_profile", "local_4gb")
    if chosen_profile not in profiles:
        raise ValueError(
            f"Không tìm thấy profile {chosen_profile!r} trong {path}. Các profile hợp lệ: {list(profiles.keys())}."
        )
    p = profiles[chosen_profile]

    ret_raw = p.get("retrieval", {})
    retrieval = RetrievalProfileConfig(**ret_raw)

    rtr_raw = p.get("router", {})
    env_router_mode = (_clean_env("MAS_ROUTER_MODE") or "").lower()
    default_mode = env_router_mode if env_router_mode in ("local", "api") else str(rtr_raw.get("default_mode", "local"))
    if default_mode not in ("local", "api"):
        raise ValueError(f"router.default_mode không hợp lệ: {default_mode!r}")

    router_timeout = float(rtr_raw.get("timeout_sec", 15.0))
    router = RouterProfileConfig(
        default_mode=default_mode,
        choice_temperature=float(rtr_raw.get("choice_temperature", 1.3313)),
        timeout_sec=router_timeout,
        local=_build_role_llm_config(
            rtr_raw.get("local", {}),
            is_router_local=True,
            default_timeout=router_timeout,
        ),
        api=_build_role_llm_config(
            rtr_raw.get("api", {}),
            is_router_local=False,
            default_timeout=router_timeout,
        ),
    )

    exp_raw = p.get("experts", {})
    experts = {
        name: _build_role_llm_config(cfg_dict, default_timeout=60.0)
        for name, cfg_dict in exp_raw.items()
    }

    jdg_raw = p.get("judge", {})
    judge = JudgeProfileConfig(
        llm=_build_role_llm_config(jdg_raw, default_timeout=60.0),
        pass_threshold=float(jdg_raw.get("pass_threshold", 7.5)),
        early_stop_threshold=float(jdg_raw.get("early_stop_threshold", 8.5)),
        default_max_rounds=int(jdg_raw.get("default_max_rounds", 1)),
        max_allowed_rounds=int(jdg_raw.get("max_allowed_rounds", 2)),
    )

    storage = StorageProfileConfig(**p.get("storage", {}))
    samples = SamplesProfileConfig(**p.get("samples", {}))

    return MASProfileConfig(
        profile_name=chosen_profile,
        max_concurrency=max(1, int(p.get("max_concurrency", 1))),
        retrieval=retrieval,
        router=router,
        experts=experts,
        judge=judge,
        storage=storage,
        samples=samples,
    )


def _extract_top_logprobs(resp: Any) -> Optional[dict[str, float]]:
    """Extract first-token logprobs map from an OpenAI-compatible ChatCompletion response."""
    try:
        choice0 = resp.choices[0]
        lp = getattr(choice0, "logprobs", None)
        if lp is None:
            return None
        content = getattr(lp, "content", None)
        if not content:
            return None
        first_tok = content[0]
        out: dict[str, float] = {}
        top_list = getattr(first_tok, "top_logprobs", None) or []
        for item in top_list:
            tok_str = getattr(item, "token", None)
            tok_lp = getattr(item, "logprob", None)
            if tok_str is not None and tok_lp is not None:
                key = str(tok_str).strip()
                if key and (key not in out or float(tok_lp) > out[key]):
                    out[key] = float(tok_lp)
        # Ensure chosen token itself is present
        chosen_tok = getattr(first_tok, "token", None)
        chosen_lp = getattr(first_tok, "logprob", None)
        if chosen_tok is not None and chosen_lp is not None:
            key = str(chosen_tok).strip()
            if key and (key not in out or float(chosen_lp) > out[key]):
                out[key] = float(chosen_lp)
        return out or None
    except Exception:
        return None


class AsyncLLMClient:
    """Unified async LLM client supporting OpenAI-compatible APIs (Cloud / llama-server) and local_hf."""

    def __init__(self, cfg: RoleLLMConfig, client: Any = None) -> None:
        self.cfg = cfg
        self._client = client
        self._local_client: Any = None

    def _ensure_openai_client(self) -> Any:
        if self._client is not None:
            return self._client
        from openai import AsyncOpenAI

        api_key = self.cfg.api_key or ("local-no-key" if _is_local_url(self.cfg.base_url) else "")
        if not api_key:
            raise ValueError(
                f"Thiếu API key cho model '{self.cfg.model_id}' (endpoint: {self.cfg.base_url}). "
                "Vui lòng thiết lập biến môi trường trong tệp .env."
            )
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.cfg.timeout_sec,
        }
        if self.cfg.base_url:
            kwargs["base_url"] = self.cfg.base_url
        self._client = AsyncOpenAI(**kwargs)
        return self._client

    def _ensure_local_hf_client(self) -> Any:
        if self._local_client is not None:
            return self._local_client
        from model_wrappers import LLMClient, ModelConfig

        mc = ModelConfig(
            name=self.cfg.model_id,
            backend="local_hf",
            model_id=self.cfg.model_id,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            device=self.cfg.device,
            quantization=self.cfg.quantization,
            enable_thinking=self.cfg.enable_thinking,
        )
        self._local_client = LLMClient(mc)
        return self._local_client

    async def _call_openai_once(
        self,
        full_messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        logprobs: bool,
        top_logprobs: Optional[int],
        extra_body: Optional[dict[str, Any]],
        timeout: Optional[float],
    ) -> dict[str, Any]:
        client = self._ensure_openai_client()
        kwargs: dict[str, Any] = {
            "model": self.cfg.model_id,
            "messages": full_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if logprobs:
            kwargs["logprobs"] = True
            if top_logprobs is not None:
                kwargs["top_logprobs"] = top_logprobs
        merged_extra = dict(extra_body or {})
        if self.cfg.enable_thinking is not None:
            merged_extra.setdefault("chat_template_kwargs", {})
            if isinstance(merged_extra["chat_template_kwargs"], dict):
                merged_extra["chat_template_kwargs"].setdefault(
                    "enable_thinking", self.cfg.enable_thinking
                )
        if merged_extra:
            kwargs["extra_body"] = merged_extra

        t0 = time.perf_counter()
        try:
            resp = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            retry_kwargs = dict(kwargs)
            dropped = False
            for opt_key in ("extra_body", "response_format", "logprobs", "top_logprobs"):
                if opt_key in retry_kwargs and (
                    opt_key.replace("_", " ") in msg
                    or opt_key in msg
                    or "unknown" in msg
                    or "unrecognized" in msg
                    or "unsupported" in msg
                    or "extra" in msg
                ):
                    retry_kwargs.pop(opt_key, None)
                    if opt_key == "logprobs":
                        retry_kwargs.pop("top_logprobs", None)
                    dropped = True
            if not dropped:
                raise
            resp = await client.chat.completions.create(**retry_kwargs)

        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        text = getattr(choice.message, "content", "") or ""
        usage = getattr(resp, "usage", None)
        return {
            "text": text,
            "latency_sec": float(latency),
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            "top_logprobs": _extract_top_logprobs(resp) if logprobs else None,
            "finish_reason": getattr(choice, "finish_reason", None),
        }

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
        logprobs: bool = False,
        top_logprobs: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
        retry_attempts: int = 4,
    ) -> dict[str, Any]:
        full_messages: list[dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend({"role": m["role"], "content": m["content"]} for m in messages)

        eff_max_tokens = self.cfg.max_tokens if max_tokens is None else int(max_tokens)
        eff_temp = self.cfg.temperature if temperature is None else float(temperature)
        eff_timeout = self.cfg.timeout_sec if timeout is None else float(timeout)

        if self.cfg.backend == "local_hf":
            local_client = self._ensure_local_hf_client()
            joined = "\n\n".join(m["content"] for m in full_messages if m["role"] != "system")
            if system_prompt:
                joined = f"{system_prompt}\n\n{joined}"
            res = await asyncio.to_thread(local_client.generate, joined)
            return {
                "text": res.get("text", ""),
                "latency_sec": float(res.get("latency_sec", 0.0)),
                "prompt_tokens": int(res.get("prompt_tokens") or 0),
                "completion_tokens": int(res.get("completion_tokens") or 0),
                "top_logprobs": None,
                "finish_reason": "stop",
            }

        @retry(
            stop=stop_after_attempt(max(1, retry_attempts)),
            wait=wait_exponential(multiplier=1.5, min=1.5, max=16),
            retry=retry_if_exception(_is_retryable_llm_error),
            reraise=True,
        )
        async def _run() -> dict[str, Any]:
            return await self._call_openai_once(
                full_messages,
                max_tokens=eff_max_tokens,
                temperature=eff_temp,
                json_mode=json_mode,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                extra_body=extra_body,
                timeout=eff_timeout,
            )

        return await _run()

    async def chat_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """Call LLM expecting a JSON object; retries once with bumped max_tokens if truncated."""
        first = await self.chat(
            messages,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=True,
            timeout=timeout,
        )
        parsed = extract_json_object(first["text"])
        if parsed is not None:
            return parsed, first

        first_text = (first.get("text") or "").strip()
        truncated = first.get("finish_reason") == "length" or not first_text
        if truncated:
            base_mt = self.cfg.max_tokens if max_tokens is None else int(max_tokens)
            retry_max_tokens = max(base_mt * 2, 4096)
            retry_msgs = list(messages)
        else:
            retry_max_tokens = max_tokens
            retry_msgs = list(messages) + [
                {"role": "assistant", "content": first["text"]},
                {
                    "role": "user",
                    "content": "Đầu ra trước đó chưa phải JSON hợp lệ. Chỉ trả về DUY NHẤT một đối tượng JSON đúng schema, không thêm văn bản ngoài JSON.",
                },
            ]
        second = await self.chat(
            retry_msgs,
            system_prompt=system_prompt,
            max_tokens=retry_max_tokens,
            temperature=0.0,
            json_mode=True,
            timeout=timeout,
        )
        parsed2 = extract_json_object(second["text"])
        combined = {
            "text": second["text"],
            "latency_sec": first["latency_sec"] + second["latency_sec"],
            "prompt_tokens": first["prompt_tokens"] + second["prompt_tokens"],
            "completion_tokens": first["completion_tokens"] + second["completion_tokens"],
            "top_logprobs": None,
            "finish_reason": second.get("finish_reason"),
        }
        return parsed2, combined

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            res = self._client.close()
            if asyncio.iscoroutine(res):
                await res
            self._client = None
        if self._local_client is not None and hasattr(self._local_client, "unload"):
            self._local_client.unload()
            self._local_client = None
