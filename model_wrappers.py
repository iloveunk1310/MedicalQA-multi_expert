"""
Interface thống nhất để gọi bất kỳ model nào khai báo trong configs/models.yaml.
Hỗ trợ 2 backend:
  - "openai_compatible": dùng chung cho OpenAI / OpenRouter / Together / Groq /
    vLLM-serve / Ollama (chỉ cần base_url tuân chuẩn /v1/chat/completions)
  - "local_hf": chạy model local qua transformers — PHÙ HỢP khi chạy trên
    Colab/Kaggle GPU. Hỗ trợ quantization 4-bit/8-bit (bitsandbytes) để vừa
    bộ nhớ GPU của Colab (T4 16GB / L4 24GB / A100 40GB tùy gói) và batch
    inference để tận dụng GPU thay vì gọi tuần tự từng câu.

Mỗi lần gọi trả về dict: {text, latency_sec, prompt_tokens, completion_tokens}
để evaluate.py tổng hợp chi phí/latency.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import gc
import time
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential


def _resolve_compute_dtype():
    """Chọn bfloat16 nếu GPU hỗ trợ phần cứng, ngược lại fallback float16 (an toàn cho Turing T1000/T4)."""
    import torch

    if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return torch.float16


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class ModelConfig:
    name: str
    backend: str
    model_id: str
    max_tokens: int = 1024
    temperature: float = 0.0
    base_url: str | None = None
    api_key_env: str | None = None
    device: str = "auto"          # "auto" để transformers tự chọn GPU/offload phù hợp
    quantization: str | None = None   # None | "4bit" | "8bit" — quan trọng trên Colab/Kaggle
    hf_token_env: str | None = "HF_TOKEN"   # cho model gated (vd: Vistral cần accept license)
    batch_size: int = 1            # >1 để chạy batch trên GPU, tăng tốc đáng kể trên Colab
    enable_thinking: bool | None = None   # None = mặc định template; False = tắt thinking (vd: Qwen3.5)
    gpu_memory_utilization: float = 0.90
    max_model_len: int | None = 4096
    vllm_dtype: str = "bfloat16"


class LLMClient:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        if cfg.backend == "openai_compatible":
            from openai import OpenAI
            api_key = os.environ.get(cfg.api_key_env, "")
            if not api_key:
                raise ValueError(
                    f"Thiếu biến môi trường {cfg.api_key_env} cho model {cfg.name}"
                )
            self.client = OpenAI(api_key=api_key, base_url=cfg.base_url)
        elif cfg.backend == "local_hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            hf_token = os.environ.get(cfg.hf_token_env, None) if cfg.hf_token_env else None

            compute_dtype = _resolve_compute_dtype()
            quant_kwargs = {}
            if cfg.quantization in ("4bit", "8bit"):
                # Bắt buộc trên Colab free/T4 16GB cho model 7B; khuyến nghị dùng
                # ngay cả trên Colab Pro để dành VRAM cho batch_size > 1.
                from transformers import BitsAndBytesConfig
                if cfg.quantization == "4bit":
                    quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=compute_dtype,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                    )
                else:
                    quant_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=hf_token)
            if self.tokenizer.pad_token is None:
                # Nhiều checkpoint tiếng Việt/Qwen không có pad_token riêng —
                # cần set để batch inference (padding) không lỗi.
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"  # bắt buộc cho batch generate với causal LM

            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_id,
                torch_dtype=compute_dtype,
                device_map=cfg.device,
                token=hf_token,
                **quant_kwargs,
            )
            self.model.eval()
        elif cfg.backend == "vllm":
            from transformers import AutoTokenizer
            from vllm import LLM

            hf_token = os.environ.get(cfg.hf_token_env, None) if cfg.hf_token_env else None
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=hf_token)
            vllm_kwargs = {
                "model": cfg.model_id,
                "dtype": cfg.vllm_dtype,
                "gpu_memory_utilization": cfg.gpu_memory_utilization,
            }
            if cfg.max_model_len is not None:
                vllm_kwargs["max_model_len"] = cfg.max_model_len
            self.llm = LLM(**vllm_kwargs)
        else:
            raise ValueError(f"Backend không hỗ trợ: {cfg.backend}")

    def unload(self):
        """Giải phóng VRAM — gọi giữa các model khi chạy nhiều model local
        tuần tự trong CÙNG một phiên Colab/Kaggle, tránh OOM ở model sau."""
        if self.cfg.backend == "local_hf":
            if hasattr(self, "model"):
                del self.model
            _clear_cuda_cache()
        elif self.cfg.backend == "vllm":
            try:
                from vllm.distributed.parallel_state import destroy_model_parallel
                destroy_model_parallel()
            except Exception:
                pass
            if hasattr(self, "llm"):
                del self.llm
            _clear_cuda_cache()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=30))
    def _call_openai_compatible(self, prompt: str) -> dict:
        t0 = time.time()
        create_kwargs = dict(
            model=self.cfg.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
        )
        if self.cfg.enable_thinking is not None:
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.cfg.enable_thinking}
            }
        resp = self.client.chat.completions.create(**create_kwargs)
        latency = time.time() - t0
        usage = resp.usage
        return {
            "text": resp.choices[0].message.content,
            "latency_sec": latency,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        }

    def _call_local_hf(self, prompt: str) -> dict:
        return self._call_local_hf_batch([prompt])[0]

    def _call_local_hf_batch(self, prompts: list[str]) -> list[dict]:
        """Batch generate — dùng chat template đúng chuẩn của từng model
        (Qwen/Vistral đều hỗ trợ apply_chat_template) thay vì nhét prompt thô,
        vì model instruct được train với format chat, nhét thẳng text dễ ra
        kết quả kém hơn nhiều so với lúc gọi qua API (API tự lo phần này)."""
        import torch
        t0 = time.time()
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self.cfg.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.cfg.enable_thinking
        chat_prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                **template_kwargs,
            )
            for p in prompts
        ]
        inputs = None
        out = None
        oom_or_err = False
        try:
            inputs = self.tokenizer(
                chat_prompts, return_tensors="pt", padding=True, truncation=True,
            ).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.cfg.max_tokens,
                    do_sample=self.cfg.temperature > 0,
                    temperature=max(self.cfg.temperature, 1e-5),
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            latency = time.time() - t0
            input_len = inputs["input_ids"].shape[1]
            results = []
            for i in range(len(prompts)):
                text = self.tokenizer.decode(out[i][input_len:], skip_special_tokens=True)
                n_prompt_tok = int(inputs["attention_mask"][i].sum())
                n_completion_tok = out.shape[1] - input_len
                results.append({
                    "text": text,
                    "latency_sec": latency / len(prompts),  # chia đều cho batch để so sánh công bằng
                    "prompt_tokens": n_prompt_tok,
                    "completion_tokens": n_completion_tok,
                })
            return results
        except Exception:
            oom_or_err = True
            raise
        finally:
            del inputs, out
            if oom_or_err:
                _clear_cuda_cache()

    def _call_vllm(self, prompt: str) -> dict:
        return self._call_vllm_batch([prompt])[0]

    def _call_vllm_batch(self, prompts: list[str]) -> list[dict]:
        """Batch generate bằng vLLM offline continuous batching."""
        from vllm import SamplingParams

        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self.cfg.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.cfg.enable_thinking
        chat_prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                **template_kwargs,
            )
            for p in prompts
        ]
        sampling_params = SamplingParams(
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        t0 = time.time()
        outputs = self.llm.generate(chat_prompts, sampling_params)
        latency = time.time() - t0
        per_item_latency = latency / max(1, len(prompts))
        results = []
        for out in outputs:
            first = out.outputs[0] if getattr(out, "outputs", None) else None
            text = first.text if first is not None else ""
            prompt_token_ids = getattr(out, "prompt_token_ids", None)
            completion_token_ids = getattr(first, "token_ids", None) if first is not None else None
            results.append({
                "text": text,
                "latency_sec": per_item_latency,
                "prompt_tokens": len(prompt_token_ids) if prompt_token_ids is not None else None,
                "completion_tokens": len(completion_token_ids) if completion_token_ids is not None else None,
            })
        return results

    def generate(self, prompt: str) -> dict:
        if self.cfg.backend == "openai_compatible":
            return self._call_openai_compatible(prompt)
        if self.cfg.backend == "vllm":
            return self._call_vllm(prompt)
        return self._call_local_hf(prompt)

    def generate_batch(self, prompts: list[str]) -> list[dict]:
        """Dùng batch inference cho vllm/local_hf và ThreadPoolExecutor cho openai_compatible khi batch_size > 1."""
        if not prompts:
            return []
        if self.cfg.backend == "vllm":
            return self._call_vllm_batch(prompts)
        if self.cfg.backend == "local_hf" and self.cfg.batch_size > 1:
            return self._call_local_hf_batch(prompts)
        if self.cfg.backend == "openai_compatible" and self.cfg.batch_size > 1 and len(prompts) > 1:
            with ThreadPoolExecutor(max_workers=min(self.cfg.batch_size, len(prompts))) as ex:
                return list(ex.map(self._call_openai_compatible, prompts))
        return [self.generate(p) for p in prompts]


def load_model_configs(yaml_path: str) -> list[ModelConfig]:
    import yaml
    with open(yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [ModelConfig(**{k: v for k, v in m.items() if k != "note"})
            for m in raw["models"]]
