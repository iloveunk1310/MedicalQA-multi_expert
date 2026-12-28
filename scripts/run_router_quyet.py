"""Batch complexity & knowledge-sufficiency router CLI wrapping Quyet models.

Usage:
    # Default: chinhnc/Quyet-1.2-Small (prompt độ phức tạp)
    python scripts/run_router_quyet.py \
        --vm14k_path test/splits/shuffled0/test.jsonl \
        --sample_per_level 0 \
        --results_dir results \
        --model_id chinhnc/Quyet-1.2-Small \
        --batch_size 16

    # Preset Quyet-1.0-Medium (prompt kết hợp độ phức tạp + đủ kiến thức)
    python scripts/run_router_quyet.py \
        --preset quyet-1.0-med \
        --vm14k_path test/splits/shuffled0/val.jsonl \
        --sample_per_level 0 \
        --results_dir results \
        --batch_size 16
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunking.normalize import normalize_unicode
from data_loaders import load_vm14k, stratified_sample_by_difficulty
from prompts import extract_option_pairs

DEFAULT_MODEL_ID = "chinhnc/Quyet-1.2-Small"
QUYET_1_0_MED_MODEL_ID = "chinhnc/Quyet-1.0-Medium"
ROUTE_LABELS: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH")

QUYET_QUESTIONS: dict[str, dict[str, Any]] = {
    "complexity": {
        "type": "choice",
        "instructions": (
            "Phân loại độ phức tạp lâm sàng của câu hỏi trắc nghiệm y khoa trên "
            "để chọn chiến lược xử lý phù hợp."
        ),
        "criteria": {
            "LOW": (
                "Câu hỏi định nghĩa, thuật ngữ, kiến thức cơ bản hoặc tra cứu sự kiện "
                "đơn lẻ trực diện; không yêu cầu chẩn đoán phân biệt hay kiểm tra "
                "liều/chống chỉ định."
            ),
            "MEDIUM": (
                "Câu hỏi lâm sàng mức trung bình có bối cảnh triệu chứng, lựa chọn điều "
                "trị thông thường, so sánh phác đồ hoặc cần đối chiếu bằng chứng từ tài liệu."
            ),
            "HIGH": (
                "Câu hỏi phức tạp cần suy luận đa bước, chẩn đoán phân biệt nhiều bệnh lý, "
                "liên quan liều lượng thuốc, tương tác thuốc, chống chỉ định hoặc rủi ro an toàn cao."
            ),
        },
    }
}

QUYET_1_0_MED_QUESTIONS: dict[str, dict[str, Any]] = {
    "complexity": {
        "type": "choice",
        "instructions": (
            "Đánh giá đồng thời độ phức tạp lâm sàng và mức độ đầy đủ kiến thức y khoa "
            "nội tại để trả lời chính xác câu hỏi trắc nghiệm trên ngay lập tức (0-shot), "
            "hay cần suy luận từng bước (CoT) hoặc tra cứu tài liệu phác đồ (RAG)."
        ),
        "criteria": {
            "LOW": (
                "Độ phức tạp thấp VÀ đủ kiến thức nội tại chắc chắn để trả lời trực tiếp: "
                "câu hỏi định nghĩa, thuật ngữ, kiến thức y khoa nền tảng phổ biến, dữ kiện "
                "đơn lẻ rõ ràng, không có bẫy phủ định/ngoại trừ phức tạp và không đòi hỏi "
                "nhớ chi tiết chuyên sâu (liều dùng, ngưỡng số cụ thể, phác đồ chuyên khoa) "
                "nên có thể chọn đáp án chính xác ngay mà không cần suy luận dài hay tra cứu."
            ),
            "MEDIUM": (
                "Độ phức tạp trung bình HOẶC kiến thức nội tại chưa thật sự chắc chắn: "
                "câu hỏi có bối cảnh triệu chứng lâm sàng, câu hỏi dạng ngoại trừ/phủ định "
                "dễ nhầm lẫn, so sánh hướng điều trị/chẩn đoán, hoặc hỏi chi tiết chuyên khoa "
                "mà trả lời vội dễ sai nên cần suy luận từng bước hoặc đối chiếu tài liệu."
            ),
            "HIGH": (
                "Độ phức tạp cao HOẶC thiếu kiến thức đặc thù có rủi ro sai sót lớn: "
                "ca lâm sàng nhiều dữ kiện cần suy luận đa bước, chẩn đoán phân biệt nhiều "
                "bệnh lý, hoặc hỏi chính xác liều lượng thuốc, tương tác thuốc, chống chỉ định, "
                "tiêu chuẩn phân độ/phác đồ Bộ Y tế cụ thể mà không thể dựa chắc vào trí nhớ "
                "nội tại đơn thuần."
            ),
        },
    }
}

PROMPT_REGISTRY: dict[str, dict[str, dict[str, Any]]] = {
    "complexity": QUYET_QUESTIONS,
    "quyet1_0_med_knowledge": QUYET_1_0_MED_QUESTIONS,
}

ROUTER_PRESETS: dict[str, dict[str, str]] = {
    "quyet-1.2-small": {
        "model_id": DEFAULT_MODEL_ID,
        "prompt_mode": "complexity",
    },
    "quyet-1.0-med": {
        "model_id": QUYET_1_0_MED_MODEL_ID,
        "prompt_mode": "quyet1_0_med_knowledge",
    },
}


def resolve_router_settings(
    *,
    model_id: Optional[str] = None,
    preset: Optional[str] = None,
    prompt_mode: str = "auto",
) -> tuple[str, str, dict[str, dict[str, Any]]]:
    """Resolve (model_id, prompt_mode, questions_dict) from CLI flags/presets."""
    preset_cfg = ROUTER_PRESETS.get(preset) if preset else None
    if preset and preset_cfg is None:
        raise ValueError(f"Preset không hợp lệ: {preset!r}. Hợp lệ: {sorted(ROUTER_PRESETS)}")

    resolved_model_id = (
        model_id.strip()
        if isinstance(model_id, str) and model_id.strip()
        else (preset_cfg["model_id"] if preset_cfg else DEFAULT_MODEL_ID)
    )

    if prompt_mode == "auto":
        if preset_cfg is not None and not (isinstance(model_id, str) and model_id.strip()):
            resolved_prompt_mode = preset_cfg["prompt_mode"]
        else:
            mid_low = resolved_model_id.lower()
            if "quyet-1.0" in mid_low or "quyet1.0" in mid_low:
                resolved_prompt_mode = "quyet1_0_med_knowledge"
            else:
                resolved_prompt_mode = "complexity"
    else:
        resolved_prompt_mode = prompt_mode

    if resolved_prompt_mode not in PROMPT_REGISTRY:
        raise ValueError(
            f"prompt_mode không hợp lệ: {resolved_prompt_mode!r}. Hợp lệ: {sorted(PROMPT_REGISTRY)}"
        )

    return resolved_model_id, resolved_prompt_mode, PROMPT_REGISTRY[resolved_prompt_mode]


def _resolve_specialty(item: dict[str, Any]) -> Any:
    spec = item.get("specialty")
    if spec is not None and spec != "" and spec != []:
        return spec
    return item.get("medical_topic")


def _batched(seq: list[dict[str, Any]], batch_size: int):
    step = max(1, int(batch_size))
    for i in range(0, len(seq), step):
        yield seq[i : i + step]


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def build_router_output_path(
    results_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    run_tag: Optional[str] = None,
) -> Path:
    if run_tag and run_tag.strip():
        return Path(results_dir) / f"vm14k_router_{run_tag.strip()}.jsonl"
    raw_name = model_id.rstrip("/").split("/")[-1].lower()
    slug = raw_name.replace("quyet-", "quyet")
    return Path(results_dir) / f"vm14k_router_{slug}.jsonl"


def build_quyet_state(item: dict[str, Any]) -> dict[str, Any]:
    norm_q = normalize_unicode(str(item.get("question") or "")).strip()
    pairs = extract_option_pairs(item.get("options") or [])
    norm_opts = {k: normalize_unicode(v).strip() for k, v in pairs}
    return {"question": norm_q, "options": norm_opts}


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_usage(response: Any) -> tuple[Optional[int], Optional[int], Optional[int]]:
    usage = _get_field(response, "usage")
    if usage is None:
        return None, None, None

    prompt_raw = _get_field(usage, "prompt_tokens")
    if prompt_raw is None:
        prompt_raw = _get_field(usage, "input_tokens")

    completion_raw = _get_field(usage, "completion_tokens")
    if completion_raw is None:
        completion_raw = _get_field(usage, "output_tokens")

    total_raw = _get_field(usage, "total_tokens")

    prompt_tok = int(prompt_raw) if prompt_raw is not None else None
    completion_tok = int(completion_raw) if completion_raw is not None else (
        0 if prompt_tok is not None else None
    )
    if total_raw is not None:
        total_tok = int(total_raw)
    elif prompt_tok is not None and completion_tok is not None:
        total_tok = prompt_tok + completion_tok
    else:
        total_tok = None
    return prompt_tok, completion_tok, total_tok


def _normalize_probabilities(
    raw_probs: Any,
    hinted_label: Optional[str] = None,
) -> dict[str, float]:
    values: dict[str, float] = {lbl: 0.0 for lbl in ROUTE_LABELS}
    has_any = False

    if isinstance(raw_probs, dict):
        for k, v in raw_probs.items():
            key = str(k).strip().upper()
            if key in values and v is not None:
                val = max(0.0, float(v))
                values[key] = val
                has_any = True

    if not has_any:
        return {}

    total = sum(values.values())
    if total <= 0.0:
        if hinted_label in values:
            return {lbl: (1.0 if lbl == hinted_label else 0.0) for lbl in ROUTE_LABELS}
        return {}

    normalized = {lbl: round(values[lbl] / total, 6) for lbl in ROUTE_LABELS}
    return normalized


def _extract_quyet_choice(response: Any) -> dict[str, Any]:
    """Defensively parse dict or attribute-based quyet SDK response objects."""
    answers = _get_field(response, "answers")
    entry = _get_field(answers, "complexity") if answers is not None else None
    if entry is None:
        entry = response

    raw_label: Any = None
    for key in ("choice", "label", "value", "answer"):
        cand = _get_field(entry, key)
        if cand is not None:
            raw_label = cand
            break
    hinted_label: Optional[str] = None
    if raw_label is not None:
        cleaned = str(raw_label).strip().upper()
        if cleaned in ROUTE_LABELS:
            hinted_label = cleaned

    raw_probs: Any = None
    for key in ("probabilities", "probs", "scores", "distribution"):
        cand = _get_field(entry, key)
        if isinstance(cand, dict) and cand:
            raw_probs = cand
            break

    probs = _normalize_probabilities(raw_probs, hinted_label=hinted_label)

    if hinted_label is not None:
        route_label = hinted_label
    elif probs:
        route_label = max(ROUTE_LABELS, key=lambda lbl: probs[lbl])
    else:
        raise ValueError(f"Không trích xuất được nhãn định tuyến hợp lệ từ phản hồi Quyet: {response!r}")

    if probs:
        confidence: Optional[float] = round(float(probs[route_label]), 6)
    else:
        raw_conf = _get_field(entry, "confidence")
        confidence = round(float(raw_conf), 6) if raw_conf is not None else None

    prompt_tok, completion_tok, total_tok = _extract_usage(response)
    return {
        "route_label": route_label,
        "confidence": confidence,
        "probabilities": probs,
        "prompt_tokens": prompt_tok,
        "completion_tokens": completion_tok,
        "total_tokens": total_tok,
    }


def _is_error_record(rec: dict[str, Any]) -> bool:
    if rec.get("error"):
        return True
    raw = rec.get("raw_output")
    if isinstance(raw, str) and raw.startswith("[ERROR]"):
        return True
    label = rec.get("route_label")
    if not isinstance(label, str):
        return True
    up = label.strip().upper()
    return up.startswith("[ERROR]") or up not in ROUTE_LABELS


def _load_done_ids(out_path: Path) -> set[Any]:
    if not out_path.exists():
        return set()
    done: set[Any] = set()
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if _is_error_record(rec):
                continue
            if rec.get("id") is not None:
                done.add(rec["id"])
    return done


def _log_error_record(error_path: Path, item_id: Any, model_id: str, error: Any) -> None:
    error_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "id": item_id,
        "model": model_id,
        "error": str(error),
    }
    with error_path.open("a", encoding="utf-8") as ef:
        ef.write(json.dumps(entry, ensure_ascii=False) + "\n")
        ef.flush()


def load_quyet_model(model_id: str = DEFAULT_MODEL_ID, device: str = "auto") -> Any:
    import quyet

    if device == "auto":
        return quyet.load(model_id)
    return quyet.load(model_id, device=device)


def unload_quyet_model(model: Any) -> None:
    try:
        if model is not None:
            for attr in ("model", "backbone", "encoder", "decoder"):
                if hasattr(model, attr):
                    try:
                        delattr(model, attr)
                    except Exception:
                        pass
            del model
    finally:
        _clear_cuda_cache()


def run_router_batch(
    items: list[dict[str, Any]],
    model: Any,
    out_path: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    batch_size: int = 16,
    prompt_mode: str = "auto",
    questions: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, int]:
    """Run Quyet routing classification over items with resume and error isolation."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = out_path.with_suffix(".errors.jsonl")

    resolved_model_id, resolved_prompt_mode, default_questions = resolve_router_settings(
        model_id=model_id,
        prompt_mode=prompt_mode,
    )
    active_questions = questions if questions is not None else default_questions

    done_ids = _load_done_ids(out_path)
    remaining = [it for it in items if it.get("id") not in done_ids]
    if done_ids:
        print(f"[RESUME] Bỏ qua {len(done_ids)} câu router đã chạy, còn lại {len(remaining)} câu")

    has_predict_many = callable(getattr(model, "predict_many", None))
    warned_many_fallback = False
    n_ok = 0
    n_err = 0

    with out_path.open("a", encoding="utf-8") as f:
        for batch in _batched(remaining, batch_size):
            states = [build_quyet_state(it) for it in batch]
            batch_pairs: list[tuple[dict[str, Any], Any, float]] = []
            used_many = False

            if has_predict_many:
                try:
                    t0 = time.perf_counter()
                    payload = [{"state": st, "questions": active_questions} for st in states]
                    responses = list(model.predict_many(payload))
                    per_lat = (time.perf_counter() - t0) / max(1, len(batch))
                    if len(responses) != len(batch):
                        raise ValueError(
                            f"predict_many trả về {len(responses)} kết quả cho lô {len(batch)} câu."
                        )
                    batch_pairs = [(it, resp, per_lat) for it, resp in zip(batch, responses)]
                    used_many = True
                except Exception as exc:
                    if not warned_many_fallback:
                        print(f"[WARN] predict_many fallback sang predict từng câu: {exc}")
                        warned_many_fallback = True
                    _clear_cuda_cache()

            if not used_many:
                for it, st in zip(batch, states):
                    t0 = time.perf_counter()
                    try:
                        resp = model.predict(st, active_questions)
                        lat = time.perf_counter() - t0
                        batch_pairs.append((it, resp, lat))
                    except Exception as exc:
                        _clear_cuda_cache()
                        _log_error_record(error_path, it.get("id"), resolved_model_id, exc)
                        n_err += 1

            for it, resp, lat in batch_pairs:
                try:
                    parsed = _extract_quyet_choice(resp)
                    record = {
                        "id": it.get("id"),
                        "difficulty": it.get("difficulty_level", it.get("difficulty", "UNKNOWN")),
                        "specialty": _resolve_specialty(it),
                        "route_label": parsed["route_label"],
                        "confidence": parsed["confidence"],
                        "probabilities": parsed["probabilities"],
                        "latency_sec": round(float(lat), 6),
                        "prompt_tokens": parsed["prompt_tokens"],
                        "completion_tokens": parsed["completion_tokens"],
                        "total_tokens": parsed["total_tokens"],
                        "model": resolved_model_id,
                        "prompt_mode": resolved_prompt_mode,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    n_ok += 1
                except Exception as exc:
                    _log_error_record(error_path, it.get("id"), resolved_model_id, exc)
                    n_err += 1

    return {"skipped": len(done_ids), "succeeded": n_ok, "failed": n_err, "total": len(items)}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Chạy định tuyến độ phức tạp & mức độ đủ kiến thức theo lô bằng mô hình Quyet."
    )
    ap.add_argument("--vm14k_path", default="test/splits/shuffled0/test.jsonl")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--output_path", default=None)
    ap.add_argument(
        "--preset",
        choices=sorted(ROUTER_PRESETS.keys()),
        default=None,
        help="Chọn nhanh cấu hình model + prompt (quyet-1.2-small | quyet-1.0-med).",
    )
    ap.add_argument(
        "--model_id",
        default=None,
        help=f"HF model ID (mặc định theo --preset, hoặc {DEFAULT_MODEL_ID}).",
    )
    ap.add_argument(
        "--prompt_mode",
        choices=["auto", *sorted(PROMPT_REGISTRY.keys())],
        default="auto",
        help=(
            "Bộ prompt câu hỏi cho Quyet: 'auto' tự dùng 'quyet1_0_med_knowledge' cho Quyet-1.0 "
            "(kết hợp độ phức tạp + đủ kiến thức) và 'complexity' cho các model còn lại."
        ),
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument(
        "--sample_per_level",
        type=int,
        default=0,
        help="Số câu lấy mỗi mức độ khó (<= 0 để giữ nguyên 100%% tập dữ liệu theo thứ tự gốc).",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    model_id, prompt_mode, questions = resolve_router_settings(
        model_id=args.model_id,
        preset=args.preset,
        prompt_mode=args.prompt_mode,
    )
    items = load_vm14k(args.vm14k_path)
    if args.sample_per_level > 0:
        items = stratified_sample_by_difficulty(
            items,
            n_per_level=args.sample_per_level,
            seed=args.seed,
            difficulty_field="difficulty_level",
        )
    if args.limit is not None and args.limit > 0:
        items = items[: args.limit]

    out_path = (
        Path(args.output_path)
        if args.output_path
        else build_router_output_path(Path(args.results_dir), model_id, args.run_tag)
    )
    print(
        f"[ROUTER QUYET] model={model_id} prompt_mode={prompt_mode} "
        f"items={len(items)} batch_size={args.batch_size} out={out_path}"
    )

    model = load_quyet_model(model_id, device=args.device)
    try:
        stats = run_router_batch(
            items,
            model,
            out_path,
            model_id=model_id,
            batch_size=args.batch_size,
            prompt_mode=prompt_mode,
            questions=questions,
        )
        print(f"[DONE] {stats}")
        return 0 if stats["failed"] == 0 else 1
    finally:
        unload_quyet_model(model)


if __name__ == "__main__":
    raise SystemExit(main())
