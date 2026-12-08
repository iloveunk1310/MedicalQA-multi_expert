"""Cross-Encoder reranker using HuggingFace AutoModelForSequenceClassification."""

from dataclasses import replace
import gc
from typing import Any, Sequence

import torch

from .config import RetrievedChunk


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class CrossEncoderReranker:
    """Pairwise Cross-Encoder reranker returning calibrated sigmoid scores in [0, 1]."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 16,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if model is not None:
            self.model = model
        else:
            from transformers import AutoModelForSequenceClassification

            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        if hasattr(self.model, "to"):
            self.model.to(self.device)
        if model is None and self.device.startswith("cuda") and hasattr(self.model, "half"):
            self.model.half()
        if hasattr(self.model, "eval"):
            self.model.eval()

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Compute sigmoid relevance scores in [0, 1] for (query, passage) pairs."""
        if not passages:
            return []
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("CrossEncoderReranker has been unloaded.")

        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(passages), self.batch_size):
                batch_passages = list(passages[i : i + self.batch_size])
                batch_queries = [query] * len(batch_passages)
                try:
                    encoded = self.tokenizer(
                        batch_queries,
                        batch_passages,
                        padding=True,
                        truncation="only_second",
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                except ValueError:
                    encoded = self.tokenizer(
                        batch_queries,
                        batch_passages,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )

                model_inputs = {
                    k: v.to(self.device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }
                out = self.model(**model_inputs)
                logits = out.logits if hasattr(out, "logits") else out[0]
                if logits.ndim == 2 and logits.shape[1] >= 2:
                    raw = logits[:, -1]
                else:
                    raw = logits.reshape(-1)
                probs = torch.sigmoid(raw.float())
                scores.extend(float(x) for x in probs.detach().cpu().tolist())
        return scores

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """Score candidate chunks, attach rerank_score, sort descending, and return top_k."""
        if not chunks or top_k <= 0:
            return []

        passages = [c.text for c in chunks]
        scores = self.score_pairs(query, passages)
        scored_chunks = [
            replace(c, rerank_score=float(sc)) for c, sc in zip(chunks, scores)
        ]
        scored_chunks.sort(key=lambda c: float(c.rerank_score), reverse=True)
        return scored_chunks[:top_k]

    def unload(self) -> None:
        """Release model weights and clear CUDA cache if available."""
        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        if getattr(self, "tokenizer", None) is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
