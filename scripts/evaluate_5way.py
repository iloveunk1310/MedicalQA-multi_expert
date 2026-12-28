"""Deterministic 2-pipeline composition and 5-way comparative evaluation CLI.

Composes:
  - S1: zeroshot
  - S2: cot
  - S3: rag (uncut hybrid_rag with top_rerank_score)
  - S4 (P1): router_cot  (LOW -> 0shot; MEDIUM/HIGH -> CoT, parse_fail -> 0shot)
  - S5 (P2): router_rag  (LOW -> 0shot; MEDIUM/HIGH -> RAG if top_rerank_score >= T else 0shot, parse_fail -> 0shot)

Outputs CSV reports, composed JSONLs, and report_5way.md into --output_dir.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

SYSTEMS: tuple[str, ...] = ("zeroshot", "cot", "rag", "router_cot", "router_rag")
SYSTEM_LABELS: dict[str, str] = {
    "zeroshot": "0-shot",
    "cot": "CoT",
    "rag": "RAG",
    "router_cot": "P1: Router->0shot/CoT",
    "router_rag": "P2: Router->0shot/RAG",
}
DIFFICULTY_TIERS: tuple[str, ...] = ("Easy", "Medium", "Challenging_Hard")
ROUTE_LABELS: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def _is_error_record(rec: dict[str, Any], is_router: bool = False) -> bool:
    if rec.get("error"):
        return True
    raw = rec.get("raw_output")
    pred = rec.get("pred_answer")
    if isinstance(raw, str) and raw.startswith("[ERROR]"):
        return True
    if isinstance(pred, str) and pred.startswith("[ERROR]"):
        return True
    if is_router:
        label = rec.get("route_label")
        if not isinstance(label, str):
            return True
        up = label.strip().upper()
        if up.startswith("[ERROR]") or up not in ROUTE_LABELS:
            return True
    return False


def load_clean_map(path: Path, is_router: bool = False) -> tuple[dict[Any, dict[str, Any]], int]:
    """Load JSONL, drop [ERROR] records, deduplicate by id keeping the latest valid record."""
    rec_map: dict[Any, dict[str, Any]] = {}
    n_errors = 0
    for rec in _load_jsonl(Path(path)):
        if _is_error_record(rec, is_router=is_router):
            n_errors += 1
            continue
        qid = rec.get("id")
        if qid is not None:
            rec_map[qid] = rec
    return rec_map, n_errors


def _count_unresolved_sidecar_errors(path: Path, valid_ids: set[Any]) -> int:
    """Count unresolved errors in sidecar .errors.jsonl (ids not recovered in valid_ids, or id is None)."""
    err_path = Path(path).with_suffix(".errors.jsonl")
    if not err_path.exists():
        return 0
    unresolved_ids: set[Any] = set()
    n_null_id = 0
    with err_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            qid = rec.get("id")
            if qid is None:
                n_null_id += 1
            elif qid not in valid_ids:
                unresolved_ids.add(qid)
    return len(unresolved_ids) + n_null_id


def compute_input_audit(
    file_entries: Sequence[tuple[str, Path, dict[Any, dict[str, Any]], int]],
) -> tuple[pd.DataFrame, int, int]:
    """Compute per-file valid, error, and missing-id counts across input JSONLs."""
    if not file_entries:
        return pd.DataFrame(columns=["role", "file", "n_valid", "n_errors", "n_missing_ids"]), 0, 0
    id_sets = [set(rec_map) for _, _, rec_map, _ in file_entries]
    union_ids = set().union(*id_sets)
    common_ids = set.intersection(*id_sets) if id_sets else set()

    rows: list[dict[str, Any]] = []
    for role, path, rec_map, n_inline_errors in file_entries:
        valid_ids = set(rec_map)
        n_sidecar_errors = _count_unresolved_sidecar_errors(path, valid_ids)
        rows.append(
            {
                "role": role,
                "file": Path(path).name,
                "n_valid": len(valid_ids),
                "n_errors": int(n_inline_errors) + int(n_sidecar_errors),
                "n_missing_ids": len(union_ids - valid_ids),
            }
        )
    return pd.DataFrame(rows), len(union_ids), len(common_ids)


def print_input_audit(audit_df: pd.DataFrame, n_common: int, n_union: int) -> None:
    """Print concise per-file valid/error/missing-id summary to stdout."""
    dropped = n_union - n_common
    print(f"[INPUT AUDIT] Giao nhau N={n_common} | Hợp (Union)={n_union} | Giảm={dropped}")
    for _, row in audit_df.iterrows():
        print(
            f"  - {row['role']} ({row['file']}): "
            f"hợp lệ={row['n_valid']}, lỗi={row['n_errors']}, thiếu id={row['n_missing_ids']}"
        )


def load_retrieval_latency_map(cache_path: Optional[Path]) -> dict[Any, dict[str, Any]]:
    """Load per-question retrieval cache entries (skipping _meta header)."""
    if cache_path is None:
        return {}
    p = Path(cache_path)
    if not p.exists():
        return {}
    out: dict[Any, dict[str, Any]] = {}
    for rec in _load_jsonl(p):
        if isinstance(rec, dict) and rec.get("_meta") is True:
            continue
        qid = rec.get("id")
        if qid is not None:
            out[qid] = rec
    return out


def load_manifest_map(manifest_path: Optional[Path]) -> dict[Any, dict[str, Any]]:
    """Load split_manifest.json mapping question id -> metadata (including is_kb_covered)."""
    if manifest_path is None:
        return {}
    p = Path(manifest_path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("items"), dict):
        return data["items"]
    return data if isinstance(data, dict) else {}


def map_difficulty_tier(raw: Any) -> str:
    if raw is None:
        return "Other"
    s = str(raw).strip()
    if s == "Easy":
        return "Easy"
    if s in ("Medium", "Moderate"):
        return "Medium"
    if s in ("Challenging", "Hard"):
        return "Challenging_Hard"
    return "Other"


def _is_valid_pred(pred: Any) -> bool:
    return pred is not None and str(pred).strip() != ""


def _is_correct(pred: Any, gold: Any) -> bool:
    return _is_valid_pred(pred) and gold is not None and str(pred).strip() == str(gold).strip()


def _num_or_zero(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        f = float(val)
        return f if math.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _token_parts(rec: dict[str, Any]) -> tuple[int, int, int]:
    pt_raw = rec.get("prompt_tokens")
    ct_raw = rec.get("completion_tokens")
    tot_raw = rec.get("total_tokens")
    if pt_raw is None and ct_raw is None and tot_raw is not None:
        tot = int(round(_num_or_zero(tot_raw)))
        return tot, 0, tot
    pt = int(round(_num_or_zero(pt_raw)))
    ct = int(round(_num_or_zero(ct_raw)))
    tot = int(round(_num_or_zero(tot_raw))) if tot_raw is not None else (pt + ct)
    return pt, ct, tot


def _round_or_none(val: Optional[float], ndigits: int = 4) -> Optional[float]:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), ndigits)


def _safe_div(num: float, den: float, ndigits: int = 4) -> Optional[float]:
    if den == 0:
        return None
    return round(float(num) / float(den), ndigits)


def _kb_group_label(val: Any) -> str:
    if val is True:
        return "kb_covered"
    if val is False:
        return "non_kb_covered"
    return "unknown_kb"


def _compute_router_escalate_prob(r_rec: dict[str, Any]) -> Optional[float]:
    """Compute escalation probability 1 - P(LOW) (fallback: P(MEDIUM) + P(HIGH))."""
    probs = r_rec.get("probabilities")
    if not isinstance(probs, dict):
        return None
    norm: dict[str, Any] = {str(k).strip().upper(): v for k, v in probs.items()}

    low_raw = norm.get("LOW")
    if low_raw is not None:
        try:
            low_f = float(low_raw)
            if math.isfinite(low_f):
                return max(0.0, min(1.0, 1.0 - low_f))
        except (TypeError, ValueError):
            pass

    esc_vals: list[float] = []
    for key in ("MEDIUM", "HIGH"):
        raw_v = norm.get(key)
        if raw_v is None:
            continue
        try:
            f_v = float(raw_v)
            if math.isfinite(f_v):
                esc_vals.append(f_v)
        except (TypeError, ValueError):
            continue
    if esc_vals:
        return max(0.0, min(1.0, sum(esc_vals)))
    return None


def _resolve_effective_route(
    raw_route: str,
    r_rec: dict[str, Any],
    router_escalate_threshold: Optional[float],
    qid: Any,
) -> tuple[str, bool, Optional[float]]:
    """Resolve (effective_route, should_escalate, escalate_prob) using argmax or 1-P(LOW) >= T."""
    esc_prob = _compute_router_escalate_prob(r_rec)
    if router_escalate_threshold is None:
        return raw_route, raw_route != "LOW", esc_prob

    if esc_prob is None:
        raise ValueError(
            f"Thiếu probabilities['LOW'] cho id={qid!r} khi sử dụng --router_escalate_threshold."
        )

    should_escalate = esc_prob >= float(router_escalate_threshold)
    if not should_escalate:
        return "LOW", False, esc_prob

    if raw_route in ("MEDIUM", "HIGH"):
        return raw_route, True, esc_prob

    probs = r_rec.get("probabilities")
    norm = {str(k).strip().upper(): v for k, v in probs.items()} if isinstance(probs, dict) else {}
    p_med = _num_or_zero(norm.get("MEDIUM"))
    p_high = _num_or_zero(norm.get("HIGH"))
    effective_route = "HIGH" if p_high > p_med else "MEDIUM"
    return effective_route, True, esc_prob


def compose_5way(
    router_map: dict[Any, dict[str, Any]],
    zs_map: dict[Any, dict[str, Any]],
    cot_map: dict[Any, dict[str, Any]],
    rag_map: dict[Any, dict[str, Any]],
    *,
    rag_score_threshold: float,
    router_escalate_threshold: Optional[float] = None,
    retrieval_map: Optional[dict[Any, dict[str, Any]]] = None,
    manifest_map: Optional[dict[Any, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Deterministically compose P1 (router_cot) and P2 (router_rag) on common IDs."""
    common_ids = sorted(
        set(router_map) & set(zs_map) & set(cot_map) & set(rag_map),
        key=str,
    )
    if not common_ids:
        raise ValueError("Không có id giao nhau giữa 4 tệp đầu vào (router, zeroshot, cot, rag).")

    r_thr: Optional[float] = None
    if router_escalate_threshold is not None:
        r_thr = float(router_escalate_threshold)
        if not math.isfinite(r_thr) or r_thr < 0.0 or r_thr > 1.0:
            raise ValueError(
                f"--router_escalate_threshold phải nằm trong [0.0, 1.0]; nhận được {router_escalate_threshold!r}."
            )

    ret_lookup = retrieval_map or {}
    man_lookup = manifest_map or {}
    thr = float(rag_score_threshold)

    rows: list[dict[str, Any]] = []
    router_cot_records: list[dict[str, Any]] = []
    router_rag_records: list[dict[str, Any]] = []

    for qid in common_ids:
        r_rec = router_map[qid]
        zs_rec = zs_map[qid]
        cot_rec = cot_map[qid]
        rag_rec = rag_map[qid]
        ret_rec = ret_lookup.get(qid, {})
        man_rec = man_lookup.get(qid, {})

        raw_route = str(r_rec.get("route_label") or "").strip().upper()
        if raw_route not in ROUTE_LABELS:
            raise ValueError(f"route_label không hợp lệ cho id={qid!r}: {raw_route!r}")

        effective_route, should_escalate, esc_prob = _resolve_effective_route(
            raw_route, r_rec, r_thr, qid
        )
        esc_prob_rounded = round(esc_prob, 6) if esc_prob is not None else None

        gold = zs_rec.get("gold_answer")
        if gold is None:
            gold = cot_rec.get("gold_answer", rag_rec.get("gold_answer"))

        raw_diff = zs_rec.get("difficulty") or cot_rec.get("difficulty") or rag_rec.get("difficulty") or r_rec.get("difficulty")
        diff_tier = map_difficulty_tier(raw_diff)
        specialty = zs_rec.get("specialty") or r_rec.get("specialty")
        is_kb_covered = man_rec.get("is_kb_covered") if isinstance(man_rec, dict) else None

        r_pt, r_ct, r_tot = _token_parts(r_rec)
        zs_pt, zs_ct, zs_tot = _token_parts(zs_rec)
        cot_pt, cot_ct, cot_tot = _token_parts(cot_rec)
        rag_pt, rag_ct, rag_tot = _token_parts(rag_rec)

        r_lat = _num_or_zero(r_rec.get("latency_sec"))
        zs_lat = _num_or_zero(zs_rec.get("latency_sec"))
        cot_lat = _num_or_zero(cot_rec.get("latency_sec"))
        rag_gen_lat = _num_or_zero(rag_rec.get("latency_sec"))
        ret_lat = _num_or_zero(ret_rec.get("retrieval_latency_sec"))
        rag_total_lat = ret_lat + rag_gen_lat

        zs_pred = zs_rec.get("pred_answer")
        cot_pred = cot_rec.get("pred_answer")
        rag_pred = rag_rec.get("pred_answer")

        top_rerank = rag_rec.get("top_rerank_score")
        if top_rerank is None and ret_rec:
            top_rerank = ret_rec.get("top_rerank_score")
        top_rerank_f = float(top_rerank) if top_rerank is not None else None

        # P1: router_cot
        if not should_escalate:
            p1_pred = zs_pred
            p1_source = "zeroshot"
            p1_fallback = False
            p1_reason = None
            p1_pt, p1_ct, p1_tot = r_pt + zs_pt, r_ct + zs_ct, r_tot + zs_tot
            p1_lat = r_lat + zs_lat
        elif _is_valid_pred(cot_pred):
            p1_pred = cot_pred
            p1_source = "cot"
            p1_fallback = False
            p1_reason = None
            p1_pt, p1_ct, p1_tot = r_pt + cot_pt, r_ct + cot_ct, r_tot + cot_tot
            p1_lat = r_lat + cot_lat
        else:
            p1_pred = zs_pred
            p1_source = "zeroshot_fallback"
            p1_fallback = True
            p1_reason = "cot_parse_fail"
            p1_pt, p1_ct, p1_tot = r_pt + cot_pt + zs_pt, r_ct + cot_ct + zs_ct, r_tot + cot_tot + zs_tot
            p1_lat = r_lat + cot_lat + zs_lat

        # P2: router_rag
        if not should_escalate:
            p2_pred = zs_pred
            p2_source = "zeroshot"
            p2_retrieval_called = False
            p2_fallback = False
            p2_reason = None
            p2_pt, p2_ct, p2_tot = r_pt + zs_pt, r_ct + zs_ct, r_tot + zs_tot
            p2_lat = r_lat + zs_lat
        elif top_rerank_f is not None and top_rerank_f >= thr:
            if _is_valid_pred(rag_pred):
                p2_pred = rag_pred
                p2_source = "rag"
                p2_retrieval_called = True
                p2_fallback = False
                p2_reason = None
                p2_pt, p2_ct, p2_tot = r_pt + rag_pt, r_ct + rag_ct, r_tot + rag_tot
                p2_lat = r_lat + ret_lat + rag_gen_lat
            else:
                p2_pred = zs_pred
                p2_source = "zeroshot_fallback"
                p2_retrieval_called = True
                p2_fallback = True
                p2_reason = "rag_parse_fail"
                p2_pt, p2_ct, p2_tot = r_pt + rag_pt + zs_pt, r_ct + rag_ct + zs_ct, r_tot + rag_tot + zs_tot
                p2_lat = r_lat + ret_lat + rag_gen_lat + zs_lat
        else:
            p2_pred = zs_pred
            p2_source = "zeroshot_fallback"
            p2_retrieval_called = True
            p2_fallback = True
            p2_reason = "below_rag_threshold"
            p2_pt, p2_ct, p2_tot = r_pt + zs_pt, r_ct + zs_ct, r_tot + zs_tot
            p2_lat = r_lat + ret_lat + zs_lat

        p1_correct = _is_correct(p1_pred, gold)
        p2_correct = _is_correct(p2_pred, gold)
        zs_correct = _is_correct(zs_pred, gold)
        cot_correct = _is_correct(cot_pred, gold)
        rag_correct = _is_correct(rag_pred, gold)

        row = {
            "id": qid,
            "difficulty": raw_diff,
            "difficulty_tier": diff_tier,
            "specialty": specialty,
            "is_kb_covered": is_kb_covered,
            "kb_group": _kb_group_label(is_kb_covered),
            "raw_route_label": raw_route,
            "route_label": effective_route,
            "route_escalate_prob": esc_prob_rounded,
            "router_escalate_threshold": r_thr,
            "route_confidence": r_rec.get("confidence"),
            "gold_answer": gold,
            "top_rerank_score": top_rerank_f,
            "rag_score_threshold": thr,
            # predictions
            "pred_zeroshot": zs_pred,
            "pred_cot": cot_pred,
            "pred_rag": rag_pred,
            "pred_router_cot": p1_pred,
            "pred_router_rag": p2_pred,
            # correctness
            "correct_zeroshot": zs_correct,
            "correct_cot": cot_correct,
            "correct_rag": rag_correct,
            "correct_router_cot": p1_correct,
            "correct_router_rag": p2_correct,
            # parse fail flags
            "parse_fail_zeroshot": not _is_valid_pred(zs_pred),
            "parse_fail_cot": not _is_valid_pred(cot_pred),
            "parse_fail_rag": not _is_valid_pred(rag_pred),
            "parse_fail_router_cot": not _is_valid_pred(p1_pred),
            "parse_fail_router_rag": not _is_valid_pred(p2_pred),
            # routing metadata
            "p1_source": p1_source,
            "p1_fallback": p1_fallback,
            "p1_fallback_reason": p1_reason,
            "p2_source": p2_source,
            "p2_retrieval_called": p2_retrieval_called,
            "p2_fallback": p2_fallback,
            "p2_fallback_reason": p2_reason,
            # tokens
            "prompt_tokens_zeroshot": zs_pt,
            "completion_tokens_zeroshot": zs_ct,
            "total_tokens_zeroshot": zs_tot,
            "prompt_tokens_cot": cot_pt,
            "completion_tokens_cot": cot_ct,
            "total_tokens_cot": cot_tot,
            "prompt_tokens_rag": rag_pt,
            "completion_tokens_rag": rag_ct,
            "total_tokens_rag": rag_tot,
            "prompt_tokens_router_cot": p1_pt,
            "completion_tokens_router_cot": p1_ct,
            "total_tokens_router_cot": p1_tot,
            "prompt_tokens_router_rag": p2_pt,
            "completion_tokens_router_rag": p2_ct,
            "total_tokens_router_rag": p2_tot,
            # latency
            "latency_zeroshot": zs_lat,
            "latency_cot": cot_lat,
            "latency_rag": rag_total_lat,
            "latency_retrieval": ret_lat,
            "latency_router": r_lat,
            "latency_router_cot": p1_lat,
            "latency_router_rag": p2_lat,
        }
        rows.append(row)

        router_cot_records.append(
            {
                "id": qid,
                "difficulty": raw_diff,
                "difficulty_tier": diff_tier,
                "specialty": specialty,
                "gold_answer": gold,
                "pred_answer": p1_pred,
                "correct": p1_correct,
                "strategy": "router_cot",
                "raw_route_label": raw_route,
                "route_label": effective_route,
                "route_escalate_prob": esc_prob_rounded,
                "router_escalate_threshold": r_thr,
                "route_confidence": r_rec.get("confidence"),
                "selected_source": p1_source,
                "fallback_triggered": p1_fallback,
                "fallback_reason": p1_reason,
                "prompt_tokens": p1_pt,
                "completion_tokens": p1_ct,
                "total_tokens": p1_tot,
                "latency_sec": round(p1_lat, 6),
                "is_kb_covered": is_kb_covered,
            }
        )
        router_rag_records.append(
            {
                "id": qid,
                "difficulty": raw_diff,
                "difficulty_tier": diff_tier,
                "specialty": specialty,
                "gold_answer": gold,
                "pred_answer": p2_pred,
                "correct": p2_correct,
                "strategy": "router_rag",
                "raw_route_label": raw_route,
                "route_label": effective_route,
                "route_escalate_prob": esc_prob_rounded,
                "router_escalate_threshold": r_thr,
                "route_confidence": r_rec.get("confidence"),
                "selected_source": p2_source,
                "retrieval_called": p2_retrieval_called,
                "fallback_triggered": p2_fallback,
                "fallback_reason": p2_reason,
                "top_rerank_score": top_rerank_f,
                "rag_score_threshold": thr,
                "prompt_tokens": p2_pt,
                "completion_tokens": p2_ct,
                "total_tokens": p2_tot,
                "latency_sec": round(p2_lat, 6),
                "is_kb_covered": is_kb_covered,
            }
        )

    return {
        "common_ids": common_ids,
        "rag_score_threshold": thr,
        "router_escalate_threshold": r_thr,
        "rows": rows,
        "router_cot_records": router_cot_records,
        "router_rag_records": router_rag_records,
    }


def write_composed_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compute_accuracy_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    out_rows: list[dict[str, Any]] = []
    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        ("Overall", rows),
        *[(t, [r for r in rows if r["difficulty_tier"] == t]) for t in DIFFICULTY_TIERS],
    ]
    for sys_name in SYSTEMS:
        entry: dict[str, Any] = {
            "system": sys_name,
            "label": SYSTEM_LABELS[sys_name],
        }
        for tier_name, sub in buckets:
            n = len(sub)
            n_ok = sum(1 for r in sub if r[f"correct_{sys_name}"])
            n_pf = sum(1 for r in sub if r[f"parse_fail_{sys_name}"])
            prefix = "overall" if tier_name == "Overall" else tier_name.lower()
            entry[f"{prefix}_n"] = n
            entry[f"{prefix}_correct"] = n_ok
            entry[f"{prefix}_acc"] = _safe_div(n_ok, n)
            if tier_name == "Overall":
                entry["n_parse_fail"] = n_pf
                entry["parse_fail_rate"] = _safe_div(n_pf, n)
        out_rows.append(entry)
    return pd.DataFrame(out_rows)


def compute_m2_matrix(rows: list[dict[str, Any]]) -> pd.DataFrame:
    mat = pd.DataFrame(0, index=list(SYSTEMS), columns=list(SYSTEMS), dtype=int)
    for r in rows:
        for i, si in enumerate(SYSTEMS):
            if not r[f"correct_{si}"]:
                continue
            for j, sj in enumerate(SYSTEMS):
                if i == j:
                    continue
                if not r[f"correct_{sj}"]:
                    mat.iat[i, j] += 1
    return mat


def verify_m2_invariants(
    matrix: pd.DataFrame,
    correct_counts: dict[str, int],
    label: str = "",
) -> None:
    prefix = f"[{label}] " if label else ""
    for s in SYSTEMS:
        diag = int(matrix.loc[s, s])
        if diag != 0:
            raise AssertionError(f"{prefix}Diagonal M[{s},{s}]={diag} != 0")
    for si in SYSTEMS:
        for sj in SYSTEMS:
            lhs = int(matrix.loc[si, sj]) - int(matrix.loc[sj, si])
            rhs = int(correct_counts[si]) - int(correct_counts[sj])
            if lhs != rhs:
                raise AssertionError(
                    f"{prefix}Invariant failed for ({si}, {sj}): M[i,j]-M[j,i]={lhs} != C[i]-C[j]={rhs}"
                )


def compute_all_m2_matrices(rows: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    matrices: dict[str, pd.DataFrame] = {}
    for tier in DIFFICULTY_TIERS:
        sub = [r for r in rows if r["difficulty_tier"] == tier]
        mat = compute_m2_matrix(sub)
        counts = {s: sum(1 for r in sub if r[f"correct_{s}"]) for s in SYSTEMS}
        verify_m2_invariants(mat, counts, label=tier)
        matrices[tier] = mat

    overall = compute_m2_matrix(rows)
    overall_counts = {s: sum(1 for r in rows if r[f"correct_{s}"]) for s in SYSTEMS}
    verify_m2_invariants(overall, overall_counts, label="Overall")
    matrices["Overall"] = overall

    has_other = any(r["difficulty_tier"] == "Other" for r in rows)
    if not has_other:
        tier_sum = matrices["Easy"] + matrices["Medium"] + matrices["Challenging_Hard"]
        if not tier_sum.equals(overall):
            raise AssertionError("Sum of 3 difficulty M2 matrices does not equal Overall M2 matrix.")
    return matrices


def _log_binom_pmf_half(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value computed in log-space (no SciPy required)."""
    b_i = int(b)
    c_i = int(c)
    if b_i < 0 or c_i < 0:
        raise ValueError(f"Discordant counts must be >= 0; got b={b_i}, c={c_i}")
    n = b_i + c_i
    if n == 0:
        return 1.0
    k = min(b_i, c_i)
    log_terms = [_log_binom_pmf_half(i, n) for i in range(k + 1)]
    max_log = max(log_terms)
    tail_prob = math.exp(max_log) * sum(math.exp(lt - max_log) for lt in log_terms)
    return min(1.0, 2.0 * tail_prob)


def paired_bootstrap_ci(
    corr_a: Sequence[bool],
    corr_b: Sequence[bool],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for accuracy difference (acc_a - acc_b)."""
    a = np.asarray(corr_a, dtype=np.float64)
    b = np.asarray(corr_b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    diff = a - b
    obs_delta = float(diff.mean())
    if n == 1 or n_resamples <= 0:
        return round(obs_delta, 4), round(obs_delta, 4), round(obs_delta, 4)

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(int(n_resamples), int(2_000_000 // max(1, n))))
    means: list[np.ndarray] = []
    remaining = int(n_resamples)
    while remaining > 0:
        cur = min(chunk_size, remaining)
        idx = rng.integers(0, n, size=(cur, n))
        means.append(diff[idx].mean(axis=1))
        remaining -= cur
    boot = np.concatenate(means)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(obs_delta, 4), round(float(lo), 4), round(float(hi), 4)


def compute_statistical_tests(
    rows: list[dict[str, Any]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pval_mat = pd.DataFrame(1.0, index=list(SYSTEMS), columns=list(SYSTEMS), dtype=float)
    pair_rows: list[dict[str, Any]] = []
    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        ("Overall", rows),
        *[(t, [r for r in rows if r["difficulty_tier"] == t]) for t in DIFFICULTY_TIERS],
    ]

    for tier_name, sub in buckets:
        n = len(sub)
        if n == 0:
            continue
        for idx_pair, (sa, sb) in enumerate(itertools.combinations(SYSTEMS, 2)):
            ca = [bool(r[f"correct_{sa}"]) for r in sub]
            cb = [bool(r[f"correct_{sb}"]) for r in sub]
            a_only = sum(1 for x, y in zip(ca, cb) if x and not y)
            b_only = sum(1 for x, y in zip(ca, cb) if not x and y)
            pval = exact_mcnemar_pvalue(a_only, b_only)
            delta, ci_lo, ci_hi = paired_bootstrap_ci(
                ca, cb, n_resamples=n_resamples, seed=seed + idx_pair
            )
            acc_a = sum(ca) / n
            acc_b = sum(cb) / n
            if tier_name == "Overall":
                pval_mat.loc[sa, sb] = pval
                pval_mat.loc[sb, sa] = pval
            pair_rows.append(
                {
                    "tier": tier_name,
                    "system_a": sa,
                    "system_b": sb,
                    "n": n,
                    "acc_a": round(acc_a, 4),
                    "acc_b": round(acc_b, 4),
                    "delta_acc": delta,
                    "ci_95_low": ci_lo,
                    "ci_95_high": ci_hi,
                    "a_only_correct": a_only,
                    "b_only_correct": b_only,
                    "mcnemar_p_value": round(pval, 8),
                    "significant_05": bool(pval < 0.05),
                }
            )
    return pval_mat, pd.DataFrame(pair_rows)


def compute_kb_coverage_reports(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_order = ["all", "kb_covered", "non_kb_covered"]
    if any(r["kb_group"] == "unknown_kb" for r in rows):
        group_order.append("unknown_kb")

    cov_rows: list[dict[str, Any]] = []
    cutoff_rows: list[dict[str, Any]] = []

    for grp in group_order:
        sub = rows if grp == "all" else [r for r in rows if r["kb_group"] == grp]
        n = len(sub)
        if n == 0:
            continue
        zs_acc = sum(1 for r in sub if r["correct_zeroshot"]) / n
        for sys_name in SYSTEMS:
            n_ok = sum(1 for r in sub if r[f"correct_{sys_name}"])
            acc = n_ok / n
            cov_rows.append(
                {
                    "kb_group": grp,
                    "system": sys_name,
                    "n_questions": n,
                    "n_correct": n_ok,
                    "accuracy": round(acc, 4),
                    "delta_vs_zeroshot": round(acc - zs_acc, 4),
                }
            )

        med_high = [r for r in sub if r["p2_retrieval_called"]]
        blocked = [r for r in med_high if r["p2_fallback_reason"] == "below_rag_threshold"]
        passed = [r for r in med_high if r["p2_fallback_reason"] != "below_rag_threshold"]

        n_mh = len(med_high)
        n_blk = len(blocked)
        n_pas = len(passed)

        rag_blk = _safe_div(sum(1 for r in blocked if r["correct_rag"]), n_blk)
        zs_blk = _safe_div(sum(1 for r in blocked if r["correct_zeroshot"]), n_blk)
        n_rescued = sum(1 for r in blocked if r["correct_zeroshot"] and not r["correct_rag"])
        n_hurt = sum(1 for r in blocked if r["correct_rag"] and not r["correct_zeroshot"])

        rag_pas = _safe_div(sum(1 for r in passed if r["correct_rag"]), n_pas)
        zs_pas = _safe_div(sum(1 for r in passed if r["correct_zeroshot"]), n_pas)

        cutoff_rows.append(
            {
                "kb_group": grp,
                "n_total": n,
                "n_routed_med_high": n_mh,
                "n_blocked_by_cutoff": n_blk,
                "block_rate_among_med_high": _safe_div(n_blk, n_mh),
                "block_rate_overall": _safe_div(n_blk, n),
                "rag_acc_on_blocked": rag_blk,
                "zs_acc_on_blocked": zs_blk,
                "cutoff_net_gain_on_blocked": _round_or_none(
                    None if (zs_blk is None or rag_blk is None) else (zs_blk - rag_blk)
                ),
                "n_rescued_by_cutoff": n_rescued,
                "n_hurt_by_cutoff": n_hurt,
                "n_passed_cutoff": n_pas,
                "rag_acc_on_passed": rag_pas,
                "zs_acc_on_passed": zs_pas,
                "rag_net_gain_on_passed": _round_or_none(
                    None if (zs_pas is None or rag_pas is None) else (rag_pas - zs_pas)
                ),
            }
        )

    return pd.DataFrame(cov_rows), pd.DataFrame(cutoff_rows)


def compute_router_diagnostics(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dist_rows: list[dict[str, Any]] = []
    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        *[(t, [r for r in rows if r["difficulty_tier"] == t]) for t in DIFFICULTY_TIERS],
        ("Overall", rows),
    ]
    for tier_name, tier_sub in buckets:
        n_tier = len(tier_sub)
        if n_tier == 0:
            continue
        for lbl in ROUTE_LABELS:
            cell = [r for r in tier_sub if r["route_label"] == lbl]
            n_cell = len(cell)
            confs = [float(r["route_confidence"]) for r in cell if r.get("route_confidence") is not None]
            entry: dict[str, Any] = {
                "difficulty_tier": tier_name,
                "route_label": lbl,
                "count": n_cell,
                "pct_within_tier": _safe_div(n_cell, n_tier),
                "mean_confidence": _round_or_none(sum(confs) / len(confs) if confs else None),
            }
            for sys_name in SYSTEMS:
                entry[f"acc_{sys_name}"] = _safe_div(
                    sum(1 for r in cell if r[f"correct_{sys_name}"]), n_cell
                )
            dist_rows.append(entry)

    diag_rows: list[dict[str, Any]] = []
    n_total = len(rows)
    low_rows = [r for r in rows if r["route_label"] == "LOW"]
    mh_rows = [r for r in rows if r["route_label"] in ("MEDIUM", "HIGH")]
    n_low = len(low_rows)
    n_mh = len(mh_rows)

    for pipeline, target, fb_col in (
        ("router_cot", "cot", "p1_fallback"),
        ("router_rag", "rag", "p2_fallback"),
    ):
        under_cnt = sum(
            1 for r in low_rows if (not r["correct_zeroshot"]) and r[f"correct_{target}"]
        )
        over_cnt = sum(
            1 for r in mh_rows if r["correct_zeroshot"] and (not r[f"correct_{pipeline}"])
        )
        beneficial_cnt = sum(
            1 for r in mh_rows if (not r["correct_zeroshot"]) and r[f"correct_{pipeline}"]
        )
        fb_rows = [r for r in rows if r[fb_col]]
        fb_rescued = sum(
            1 for r in fb_rows if r["correct_zeroshot"] and (not r[f"correct_{target}"])
        )
        diag_rows.append(
            {
                "pipeline": pipeline,
                "escalated_target": target,
                "n_total": n_total,
                "n_low": n_low,
                "n_med_high": n_mh,
                "pct_low": _safe_div(n_low, n_total),
                "pct_med_high": _safe_div(n_mh, n_total),
                "under_routing_count": under_cnt,
                "under_routing_rate_among_low": _safe_div(under_cnt, n_low),
                "under_routing_acc_loss": _safe_div(under_cnt, n_total),
                "over_routing_degradation_count": over_cnt,
                "over_routing_rate_among_med_high": _safe_div(over_cnt, n_mh),
                "over_routing_acc_loss": _safe_div(over_cnt, n_total),
                "beneficial_escalation_count": beneficial_cnt,
                "net_escalation_gain_count": beneficial_cnt - over_cnt,
                "net_escalation_acc_gain": _safe_div(beneficial_cnt - over_cnt, n_total),
                "fallback_count": len(fb_rows),
                "fallback_rescued_count": fb_rescued,
            }
        )

    return pd.DataFrame(dist_rows), pd.DataFrame(diag_rows)


def _pareto_flags(accs: list[float], costs: list[float]) -> list[bool]:
    flags: list[bool] = []
    for i, (ai, ci) in enumerate(zip(accs, costs)):
        dominated = False
        for j, (aj, cj) in enumerate(zip(accs, costs)):
            if i == j:
                continue
            if cj <= ci and aj >= ai and (cj < ci or aj > ai):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def compute_cost_pareto(rows: list[dict[str, Any]]) -> pd.DataFrame:
    n = len(rows)
    raw_entries: list[dict[str, Any]] = []
    zs_acc = sum(1 for r in rows if r["correct_zeroshot"]) / n if n else 0.0
    zs_tot_tok = sum(r["total_tokens_zeroshot"] for r in rows)
    cot_tot_tok = sum(r["total_tokens_cot"] for r in rows)
    rag_tot_tok = sum(r["total_tokens_rag"] for r in rows)
    zs_tot_lat = sum(r["latency_zeroshot"] for r in rows)

    for sys_name in SYSTEMS:
        acc = sum(1 for r in rows if r[f"correct_{sys_name}"]) / n if n else 0.0
        pt_sum = sum(r[f"prompt_tokens_{sys_name}"] for r in rows)
        ct_sum = sum(r[f"completion_tokens_{sys_name}"] for r in rows)
        tot_tok = sum(r[f"total_tokens_{sys_name}"] for r in rows)
        tot_lat = sum(r[f"latency_{sys_name}"] for r in rows)

        raw_entries.append(
            {
                "system": sys_name,
                "label": SYSTEM_LABELS[sys_name],
                "overall_accuracy": round(acc, 4),
                "delta_acc_vs_zeroshot": round(acc - zs_acc, 4),
                "total_prompt_tokens": int(pt_sum),
                "total_completion_tokens": int(ct_sum),
                "total_tokens": int(tot_tok),
                "avg_tokens_per_q": _safe_div(tot_tok, n, ndigits=2),
                "token_ratio_vs_zeroshot": _safe_div(tot_tok, zs_tot_tok, ndigits=4),
                "token_savings_vs_cot_pct": _round_or_none(
                    None if cot_tot_tok == 0 else (1.0 - tot_tok / cot_tot_tok) * 100.0, ndigits=2
                ),
                "token_savings_vs_rag_pct": _round_or_none(
                    None if rag_tot_tok == 0 else (1.0 - tot_tok / rag_tot_tok) * 100.0, ndigits=2
                ),
                "total_latency_sec": round(tot_lat, 4),
                "avg_latency_sec": _safe_div(tot_lat, n, ndigits=4),
                "latency_ratio_vs_zeroshot": _safe_div(tot_lat, zs_tot_lat, ndigits=4),
            }
        )

    tok_pareto = _pareto_flags(
        [e["overall_accuracy"] for e in raw_entries],
        [float(e["total_tokens"]) for e in raw_entries],
    )
    lat_pareto = _pareto_flags(
        [e["overall_accuracy"] for e in raw_entries],
        [float(e["total_latency_sec"]) for e in raw_entries],
    )
    for entry, tp, lp in zip(raw_entries, tok_pareto, lat_pareto):
        entry["is_pareto_optimal_tokens"] = tp
        entry["is_pareto_optimal_latency"] = lp

    return pd.DataFrame(raw_entries)


def compute_oracle_and_complementarity(rows: list[dict[str, Any]]) -> pd.DataFrame:
    out_rows: list[dict[str, Any]] = []
    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        ("Overall", rows),
        *[(t, [r for r in rows if r["difficulty_tier"] == t]) for t in DIFFICULTY_TIERS],
    ]
    for tier_name, sub in buckets:
        n = len(sub)
        if n == 0:
            continue
        acc = {s: sum(1 for r in sub if r[f"correct_{s}"]) / n for s in SYSTEMS}
        ora_zs_cot = sum(1 for r in sub if r["correct_zeroshot"] or r["correct_cot"]) / n
        ora_zs_rag = sum(1 for r in sub if r["correct_zeroshot"] or r["correct_rag"]) / n
        ora_3 = sum(
            1 for r in sub if r["correct_zeroshot"] or r["correct_cot"] or r["correct_rag"]
        ) / n

        p1_gain = acc["router_cot"] - acc["zeroshot"]
        p1_headroom = ora_zs_cot - acc["zeroshot"]
        p2_gain = acc["router_rag"] - acc["zeroshot"]
        p2_headroom = ora_zs_rag - acc["zeroshot"]

        both_ok = sum(1 for r in sub if r["correct_router_cot"] and r["correct_router_rag"])
        p1_only = sum(1 for r in sub if r["correct_router_cot"] and not r["correct_router_rag"])
        p2_only = sum(1 for r in sub if not r["correct_router_cot"] and r["correct_router_rag"])
        both_wrong = n - both_ok - p1_only - p2_only
        ora_p1_p2 = (both_ok + p1_only + p2_only) / n
        best_single = max(acc["zeroshot"], acc["cot"], acc["rag"])
        best_pipe = max(acc["router_cot"], acc["router_rag"])

        out_rows.append(
            {
                "tier": tier_name,
                "n": n,
                "acc_zeroshot": round(acc["zeroshot"], 4),
                "acc_cot": round(acc["cot"], 4),
                "acc_rag": round(acc["rag"], 4),
                "acc_router_cot": round(acc["router_cot"], 4),
                "acc_router_rag": round(acc["router_rag"], 4),
                "oracle_0shot_cot": round(ora_zs_cot, 4),
                "p1_gap_to_oracle": round(ora_zs_cot - acc["router_cot"], 4),
                "p1_oracle_capture_rate": _safe_div(p1_gain, p1_headroom),
                "oracle_0shot_rag": round(ora_zs_rag, 4),
                "p2_gap_to_oracle": round(ora_zs_rag - acc["router_rag"], 4),
                "p2_oracle_capture_rate": _safe_div(p2_gain, p2_headroom),
                "oracle_all_3_base": round(ora_3, 4),
                "best_single_gap_to_oracle3": round(ora_3 - best_single, 4),
                "best_pipeline_gap_to_oracle3": round(ora_3 - best_pipe, 4),
                "p1_p2_both_correct": both_ok,
                "p1_only_correct": p1_only,
                "p2_only_correct": p2_only,
                "p1_p2_both_wrong": both_wrong,
                "oracle_p1_p2": round(ora_p1_p2, 4),
                "judge_headroom_over_best_pipeline": round(ora_p1_p2 - best_pipe, 4),
                "p1_p2_disagreement_rate": _safe_div(p1_only + p2_only, n),
            }
        )
    return pd.DataFrame(out_rows)


def _df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    if df is None or df.empty:
        return "_(Không có dữ liệu)_"
    frame = df.reset_index() if include_index else df
    headers = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            val = row[col]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                cells.append("—")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown_report(
    *,
    n_common: int,
    rag_score_threshold: float,
    accuracy_df: pd.DataFrame,
    m2_matrices: dict[str, pd.DataFrame],
    pval_mat: pd.DataFrame,
    stats_df: pd.DataFrame,
    kb_cov_df: pd.DataFrame,
    p2_cutoff_df: pd.DataFrame,
    router_dist_df: pd.DataFrame,
    router_diag_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    n_union: Optional[int] = None,
    input_audit_df: Optional[pd.DataFrame] = None,
    router_escalate_threshold: Optional[float] = None,
) -> str:
    header_lines = [
        "# Báo cáo đối sánh 5 hệ thống (0-shot / CoT / RAG / P1 / P2)",
        "",
        f"- **Số câu giao nhau (`N`)**: `{n_common}`",
    ]
    if n_union is not None:
        header_lines.append(
            f"- **Tổng số id hợp (Union)**: `{n_union}` (giảm `{n_union - n_common}` câu so với hợp)"
        )
    if router_escalate_threshold is not None:
        header_lines.append(
            f"- **Ngưỡng định tuyến chung Router (`--router_escalate_threshold`)**: `1 - P(LOW) >= {router_escalate_threshold}`"
        )
    else:
        header_lines.append(
            "- **Quy tắc định tuyến Router (`--router_escalate_threshold`)**: `argmax (MEDIUM/HIGH)`"
        )
    header_lines.extend(
        [
            f"- **Ngưỡng điểm mức câu hỏi `P2` (`--rag_score_threshold`)**: `{rag_score_threshold}`",
            "- **Quy tắc `parse_fail`**: `pred_answer` là `null` hoặc rỗng được tính là **sai**.",
            "",
        ]
    )
    if input_audit_df is not None and not input_audit_df.empty:
        header_lines.extend(
            [
                "## 0. Kiểm tra dữ liệu đầu vào theo từng tệp",
                _df_to_markdown(input_audit_df),
                "",
            ]
        )

    sections = [
        *header_lines,
        "## 1. Bảng Độ chính xác tuyệt đối",
        _df_to_markdown(accuracy_df),
        "",
        "## 2. Ma trận 5x5 Hàng Đúng – Cột Sai (M2)",
        "### Overall",
        _df_to_markdown(m2_matrices["Overall"], include_index=True),
        "",
        "### Easy",
        _df_to_markdown(m2_matrices["Easy"], include_index=True),
        "",
        "### Medium",
        _df_to_markdown(m2_matrices["Medium"], include_index=True),
        "",
        "### Challenging + Hard",
        _df_to_markdown(m2_matrices["Challenging_Hard"], include_index=True),
        "",
        "## 3. Kiểm định Exact McNemar 5x5 (Overall) & Paired Bootstrap 95% CI",
        "### Ma trận p-value Exact McNemar (Overall)",
        _df_to_markdown(pval_mat.round(6), include_index=True),
        "",
        "### Chi tiết cặp (Overall)",
        _df_to_markdown(stats_df[stats_df["tier"] == "Overall"] if not stats_df.empty else stats_df),
        "",
        "## 4. Phân tầng theo độ phủ KB (`is_kb_covered`) & Hiệu quả cutoff ở P2",
        "### Accuracy 5 hệ thống theo độ phủ KB",
        _df_to_markdown(kb_cov_df),
        "",
        "### Hiệu quả chặn nhiễu của cutoff ở P2",
        _df_to_markdown(p2_cutoff_df),
        "",
        "## 5. Chẩn đoán hành vi Router (`LOW / MEDIUM / HIGH`)",
        "### Phân phối nhãn Router theo độ khó",
        _df_to_markdown(router_dist_df),
        "",
        "### Under-routing & Over-routing",
        _df_to_markdown(router_diag_df),
        "",
        "## 6. Bảng đánh đổi Chi phí – Hiệu năng (Pareto)",
        _df_to_markdown(pareto_df),
        "",
        "## 7. Khoảng cách tới cận trên lý thuyết (Oracle Gap) & Tính bổ trợ P1 vs P2",
        _df_to_markdown(oracle_df),
        "",
    ]
    return "\n".join(sections)


def run_5way_evaluation(
    *,
    router_jsonl: Path,
    zeroshot_jsonl: Path,
    cot_jsonl: Path,
    rag_jsonl: Path,
    rag_score_threshold: float,
    output_dir: Path,
    router_escalate_threshold: Optional[float] = None,
    retrieval_cache: Optional[Path] = None,
    manifest_json: Optional[Path] = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    router_map, router_err = load_clean_map(Path(router_jsonl), is_router=True)
    zs_map, zs_err = load_clean_map(Path(zeroshot_jsonl))
    cot_map, cot_err = load_clean_map(Path(cot_jsonl))
    rag_map, rag_err = load_clean_map(Path(rag_jsonl))

    input_audit_df, n_union, n_common_check = compute_input_audit(
        [
            ("router", Path(router_jsonl), router_map, router_err),
            ("zeroshot", Path(zeroshot_jsonl), zs_map, zs_err),
            ("cot", Path(cot_jsonl), cot_map, cot_err),
            ("rag", Path(rag_jsonl), rag_map, rag_err),
        ]
    )
    print_input_audit(input_audit_df, n_common_check, n_union)

    auto_cache = retrieval_cache
    if auto_cache is None:
        candidate = Path(rag_jsonl).with_suffix(".retrieval.jsonl")
        if candidate.exists():
            auto_cache = candidate
    retrieval_map = load_retrieval_latency_map(auto_cache)
    manifest_map = load_manifest_map(manifest_json)

    composed = compose_5way(
        router_map,
        zs_map,
        cot_map,
        rag_map,
        rag_score_threshold=rag_score_threshold,
        router_escalate_threshold=router_escalate_threshold,
        retrieval_map=retrieval_map,
        manifest_map=manifest_map,
    )
    rows = composed["rows"]

    # Write composed JSONLs
    write_composed_jsonl(composed["router_cot_records"], out_dir / "composed_router_cot.jsonl")
    write_composed_jsonl(composed["router_rag_records"], out_dir / "composed_router_rag.jsonl")

    # Compute tables & matrices
    accuracy_df = compute_accuracy_table(rows)
    m2_matrices = compute_all_m2_matrices(rows)
    pval_mat, stats_df = compute_statistical_tests(rows, n_resamples=bootstrap_samples, seed=seed)
    kb_cov_df, p2_cutoff_df = compute_kb_coverage_reports(rows)
    router_dist_df, router_diag_df = compute_router_diagnostics(rows)
    pareto_df = compute_cost_pareto(rows)
    oracle_df = compute_oracle_and_complementarity(rows)

    # Persist CSVs
    accuracy_df.to_csv(out_dir / "accuracy_5way.csv", index=False)
    m2_matrices["Easy"].to_csv(out_dir / "m2_matrix_easy.csv")
    m2_matrices["Medium"].to_csv(out_dir / "m2_matrix_medium.csv")
    m2_matrices["Challenging_Hard"].to_csv(out_dir / "m2_matrix_challenging_hard.csv")
    m2_matrices["Overall"].to_csv(out_dir / "m2_matrix_overall.csv")
    pval_mat.to_csv(out_dir / "mcnemar_pvalues_overall.csv")
    stats_df.to_csv(out_dir / "statistical_tests_5way.csv", index=False)
    kb_cov_df.to_csv(out_dir / "kb_coverage_5way.csv", index=False)
    p2_cutoff_df.to_csv(out_dir / "p2_cutoff_analysis.csv", index=False)
    router_dist_df.to_csv(out_dir / "router_distribution_by_difficulty.csv", index=False)
    router_diag_df.to_csv(out_dir / "router_diagnostics.csv", index=False)
    pareto_df.to_csv(out_dir / "cost_pareto_5way.csv", index=False)
    oracle_df.to_csv(out_dir / "oracle_and_complementarity.csv", index=False)

    md = render_markdown_report(
        n_common=len(rows),
        rag_score_threshold=float(rag_score_threshold),
        accuracy_df=accuracy_df,
        m2_matrices=m2_matrices,
        pval_mat=pval_mat,
        stats_df=stats_df,
        kb_cov_df=kb_cov_df,
        p2_cutoff_df=p2_cutoff_df,
        router_dist_df=router_dist_df,
        router_diag_df=router_diag_df,
        pareto_df=pareto_df,
        oracle_df=oracle_df,
        n_union=n_union,
        input_audit_df=input_audit_df,
        router_escalate_threshold=composed["router_escalate_threshold"],
    )
    (out_dir / "report_5way.md").write_text(md, encoding="utf-8")

    return {
        "n_common": len(rows),
        "n_union": n_union,
        "input_audit_df": input_audit_df,
        "output_dir": str(out_dir),
        "accuracy_df": accuracy_df,
        "m2_matrices": m2_matrices,
        "pval_mat": pval_mat,
        "stats_df": stats_df,
        "kb_cov_df": kb_cov_df,
        "p2_cutoff_df": p2_cutoff_df,
        "router_dist_df": router_dist_df,
        "router_diag_df": router_diag_df,
        "pareto_df": pareto_df,
        "oracle_df": oracle_df,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Hợp thành tất định 2 pipeline định tuyến (P1, P2) và đánh giá đối sánh 5 hệ thống."
    )
    ap.add_argument("--router_jsonl", required=True, help="Tệp JSONL đầu ra của run_router_quyet.py")
    ap.add_argument("--zeroshot_jsonl", required=True, help="Tệp JSONL kết quả 0-shot")
    ap.add_argument("--cot_jsonl", required=True, help="Tệp JSONL kết quả CoT")
    ap.add_argument("--rag_jsonl", required=True, help="Tệp JSONL kết quả hybrid_rag không cutoff")
    ap.add_argument(
        "--retrieval_cache",
        default=None,
        help="Tệp .retrieval.jsonl (tùy chọn; tự phát hiện cùng tên rag_jsonl nếu bỏ trống)",
    )
    ap.add_argument(
        "--manifest_json",
        default=None,
        help="Tệp split_manifest.json chứa cờ is_kb_covered (tùy chọn)",
    )
    ap.add_argument(
        "--rag_score_threshold",
        type=float,
        default=0.35,
        help="Ngưỡng điểm top_rerank_score mức câu hỏi cho pipeline P2 (router_rag)",
    )
    ap.add_argument(
        "--router_escalate_threshold",
        type=float,
        default=None,
        help=(
            "Ngưỡng định tuyến chung áp dụng cho cả P1 và P2 theo xác suất 1 - P(LOW) >= T "
            "(đặt None/bỏ trống để giữ quy tắc argmax MEDIUM/HIGH mặc định)."
        ),
    )
    ap.add_argument("--output_dir", default="results/eval_5way")
    ap.add_argument("--bootstrap_samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    res = run_5way_evaluation(
        router_jsonl=Path(args.router_jsonl),
        zeroshot_jsonl=Path(args.zeroshot_jsonl),
        cot_jsonl=Path(args.cot_jsonl),
        rag_jsonl=Path(args.rag_jsonl),
        rag_score_threshold=args.rag_score_threshold,
        router_escalate_threshold=args.router_escalate_threshold,
        output_dir=Path(args.output_dir),
        retrieval_cache=Path(args.retrieval_cache) if args.retrieval_cache else None,
        manifest_json=Path(args.manifest_json) if args.manifest_json else None,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    print(f"[DONE] Đã tổng hợp 5 hệ thống trên {res['n_common']} câu -> {res['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
