"""
Gom toàn bộ results/*.jsonl, tính metric, đánh giá Oracle Router trên phần giao id,
in bảng so sánh, lưu CSV.

Chạy:
    python evaluate.py
    python evaluate.py --results_dir /content/drive/MyDrive/results --skip_abstractive
"""
import argparse
from collections import defaultdict
import glob
import itertools
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

RESULTS_DIR = Path("results")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_error_record(rec: dict[str, Any]) -> bool:
    raw = rec.get("raw_output")
    pred = rec.get("pred_answer")
    return (isinstance(raw, str) and raw.startswith("[ERROR]")) or (
        isinstance(pred, str) and pred.startswith("[ERROR]")
    )


def clean_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Lọc bỏ bản ghi [ERROR] và khử trùng lặp theo id (giữ bản ghi cuối cùng)."""
    valid: list[dict[str, Any]] = []
    n_errors = 0
    for rec in records:
        if is_error_record(rec):
            n_errors += 1
            continue
        valid.append(rec)

    last_idx_by_id: dict[Any, int] = {}
    for idx, rec in enumerate(valid):
        rec_id = rec.get("id")
        if rec_id is not None:
            last_idx_by_id[rec_id] = idx

    deduped: list[dict[str, Any]] = []
    for idx, rec in enumerate(valid):
        rec_id = rec.get("id")
        if rec_id is None or last_idx_by_id.get(rec_id) == idx:
            deduped.append(rec)
    return deduped, n_errors


def evaluate_mcq(results_dir: Path = RESULTS_DIR):
    results_dir = Path(results_dir)
    files = sorted(
        fp
        for fp in glob.glob(str(results_dir / "vm14k_*.jsonl"))
        if not fp.endswith(".errors.jsonl")
    )
    if not files:
        print("Không tìm thấy kết quả VM14K trong results/")
        return None

    rows = []
    for fp in files:
        raw_records = load_jsonl(fp)
        records, n_errors = clean_records(raw_records)
        if not records:
            continue
        model = records[0]["model"]
        strategy = records[0]["strategy"]

        df = pd.DataFrame(records)
        is_parse_fail = df["pred_answer"].isna() | (
            df["pred_answer"].astype(str).str.strip() == ""
        )
        n_parse_fail = int(is_parse_fail.sum())
        parse_fail_rate = round(float(is_parse_fail.mean()), 4)

        is_correct = (~is_parse_fail) & (df["pred_answer"] == df["gold_answer"])
        overall_acc = round(float(is_correct.mean()), 4)
        parsed_mask = ~is_parse_fail
        parsed_acc = (
            round(float(is_correct[parsed_mask].mean()), 4)
            if bool(parsed_mask.any())
            else None
        )

        avg_latency = df["latency_sec"].dropna().mean() if "latency_sec" in df else None
        if "prompt_tokens" in df and "completion_tokens" in df:
            avg_tokens = (
                df["prompt_tokens"].dropna().mean()
                + df["completion_tokens"].dropna().mean()
            )
        else:
            avg_tokens = None

        row = {
            "model": model,
            "strategy": strategy,
            "overall_accuracy": overall_acc,
            "parsed_accuracy": parsed_acc,
            "parse_fail_rate": parse_fail_rate,
            "n_parse_fail": n_parse_fail,
            "n_errors": n_errors,
            "avg_latency_sec": round(float(avg_latency), 2) if pd.notna(avg_latency) else None,
            "avg_tokens_per_q": round(float(avg_tokens), 1) if pd.notna(avg_tokens) else None,
            "n_questions": len(df),
        }
        # Accuracy breakdown theo difficulty — cốt lõi để sau này validate router
        for level, sub in df.groupby("difficulty"):
            row[f"acc_{level}"] = round(float(is_correct.loc[sub.index].mean()), 4)
        rows.append(row)

    if not rows:
        print("Không có bản ghi VM14K hợp lệ trong results/")
        return None

    out = pd.DataFrame(rows).sort_values(
        ["strategy", "overall_accuracy"], ascending=[True, False]
    )
    out.to_csv(results_dir / "summary_mcq.csv", index=False)
    print("\n=== VM14K — Accuracy tổng quan + theo độ khó ===")
    print(out.to_string(index=False))
    return out


def _is_record_correct(rec: dict[str, Any]) -> bool:
    pred = rec.get("pred_answer")
    gold = rec.get("gold_answer")
    return pred is not None and str(pred).strip() != "" and pred == gold


def _record_tokens(rec: dict[str, Any]) -> Optional[float]:
    pt = rec.get("prompt_tokens")
    ct = rec.get("completion_tokens")
    if pt is None or ct is None:
        return None
    try:
        val = float(pt) + float(ct)
        return val if pd.notna(val) else None
    except (TypeError, ValueError):
        return None


def _mean_or_none(vals: list[Optional[float]], ndigits: int = 1) -> Optional[float]:
    valid = [v for v in vals if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), ndigits)


def evaluate_router_oracle(results_dir: Path = RESULTS_DIR):
    """Tính đánh giá cặp trên phần giao id, ma trận 2x2 và cận trên Oracle Router."""
    results_dir = Path(results_dir)
    files = sorted(
        fp
        for fp in glob.glob(str(results_dir / "vm14k_*.jsonl"))
        if not fp.endswith(".errors.jsonl")
    )
    if not files:
        return None

    by_model: dict[str, dict[str, dict[Any, dict[str, Any]]]] = defaultdict(dict)
    for fp in files:
        raw_records = load_jsonl(fp)
        records, _ = clean_records(raw_records)
        if not records:
            continue
        model = str(records[0]["model"])
        strategy = str(records[0]["strategy"])
        rec_map: dict[Any, dict[str, Any]] = {}
        for rec in records:
            qid = rec.get("id")
            if qid is not None:
                rec_map[qid] = rec
        if rec_map:
            by_model[model][strategy] = rec_map

    oracle_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []

    strategy_priority = {"rag": 0, "cot": 1}

    for model in sorted(by_model):
        strat_maps = by_model[model]
        if len(strat_maps) < 2:
            continue

        if "zeroshot" in strat_maps:
            alts = sorted(
                (s for s in strat_maps if s != "zeroshot"),
                key=lambda s: (strategy_priority.get(s, 2), s),
            )
            pairs = [("zeroshot", alt) for alt in alts]
        else:
            pairs = list(itertools.combinations(sorted(strat_maps), 2))

        for base_strat, alt_strat in pairs:
            base_map = strat_maps[base_strat]
            alt_map = strat_maps[alt_strat]
            common_ids = sorted(set(base_map) & set(alt_map), key=str)
            if not common_ids:
                continue

            n_common = len(common_ids)
            both_correct = 0
            base_only_correct = 0
            alt_only_correct = 0
            both_wrong = 0
            by_diff: dict[str, list[tuple[bool, bool]]] = defaultdict(list)

            base_toks: list[Optional[float]] = []
            alt_toks: list[Optional[float]] = []
            hard_router_toks: list[Optional[float]] = []
            hard_router_correct = 0

            for qid in common_ids:
                b_rec = base_map[qid]
                a_rec = alt_map[qid]
                b_ok = _is_record_correct(b_rec)
                a_ok = _is_record_correct(a_rec)
                diff = str(b_rec.get("difficulty") or a_rec.get("difficulty") or "UNKNOWN")

                if b_ok and a_ok:
                    both_correct += 1
                elif b_ok and not a_ok:
                    base_only_correct += 1
                elif not b_ok and a_ok:
                    alt_only_correct += 1
                else:
                    both_wrong += 1

                by_diff[diff].append((b_ok, a_ok))

                use_alt_hard = diff == "Hard"
                hard_router_correct += int(a_ok if use_alt_hard else b_ok)

                bt = _record_tokens(b_rec)
                at = _record_tokens(a_rec)
                base_toks.append(bt)
                alt_toks.append(at)
                hard_router_toks.append(at if use_alt_hard else bt)

            base_acc = round((both_correct + base_only_correct) / n_common, 4)
            alt_acc = round((both_correct + alt_only_correct) / n_common, 4)
            oracle_correct = both_correct + base_only_correct + alt_only_correct
            oracle_acc = round(oracle_correct / n_common, 4)
            hard_router_acc = round(hard_router_correct / n_common, 4)

            diff_router_correct = 0
            pair_name = f"{base_strat} -> {alt_strat}"
            for diff in sorted(by_diff):
                outcomes = by_diff[diff]
                nd = len(outcomes)
                d_both_ok = sum(1 for b, a in outcomes if b and a)
                d_base_only = sum(1 for b, a in outcomes if b and not a)
                d_alt_only = sum(1 for b, a in outcomes if not b and a)
                d_both_wrong = nd - d_both_ok - d_base_only - d_alt_only
                d_base_ok = d_both_ok + d_base_only
                d_alt_ok = d_both_ok + d_alt_only
                diff_router_correct += max(d_base_ok, d_alt_ok)

                d_base_acc = round(d_base_ok / nd, 4)
                d_alt_acc = round(d_alt_ok / nd, 4)
                d_oracle_acc = round((d_both_ok + d_base_only + d_alt_only) / nd, 4)
                diff_rows.append(
                    {
                        "model": model,
                        "pair": pair_name,
                        "difficulty": diff,
                        "n_common": nd,
                        "base_acc": d_base_acc,
                        "alt_acc": d_alt_acc,
                        "delta_alt_vs_base": round(d_alt_acc - d_base_acc, 4),
                        "oracle_acc": d_oracle_acc,
                        "oracle_gain_over_base": round(d_oracle_acc - d_base_acc, 4),
                        "both_correct": d_both_ok,
                        "base_only_correct": d_base_only,
                        "alt_only_correct": d_alt_only,
                        "both_wrong": d_both_wrong,
                    }
                )

            diff_router_acc = round(diff_router_correct / n_common, 4)
            oracle_rows.append(
                {
                    "model": model,
                    "pair": pair_name,
                    "n_common": n_common,
                    "base_acc": base_acc,
                    "alt_acc": alt_acc,
                    "delta_alt_vs_base": round(alt_acc - base_acc, 4),
                    "oracle_acc": oracle_acc,
                    "oracle_gain_over_base": round(oracle_acc - base_acc, 4),
                    "oracle_gain_over_best": round(oracle_acc - max(base_acc, alt_acc), 4),
                    "hard_router_acc": hard_router_acc,
                    "hard_router_gain_over_base": round(hard_router_acc - base_acc, 4),
                    "diff_router_acc": diff_router_acc,
                    "diff_router_gain_over_base": round(diff_router_acc - base_acc, 4),
                    "both_correct": both_correct,
                    "base_only_correct": base_only_correct,
                    "alt_only_correct": alt_only_correct,
                    "both_wrong": both_wrong,
                    "avg_tokens_base": _mean_or_none(base_toks),
                    "avg_tokens_alt": _mean_or_none(alt_toks),
                    "avg_tokens_hard_router": _mean_or_none(hard_router_toks),
                }
            )

        if len(strat_maps) >= 3:
            sorted_strats = sorted(
                strat_maps,
                key=lambda s: (0 if s == "zeroshot" else 1 + strategy_priority.get(s, 2), s),
            )
            common_all = sorted(
                set.intersection(*(set(strat_maps[s]) for s in sorted_strats)),
                key=str,
            )
            if common_all:
                n_all = len(common_all)
                strat_accs = {
                    s: round(
                        sum(_is_record_correct(strat_maps[s][qid]) for qid in common_all) / n_all,
                        4,
                    )
                    for s in sorted_strats
                }
                base_acc_all = strat_accs["zeroshot"] if "zeroshot" in strat_accs else max(strat_accs.values())
                best_single_acc = max(strat_accs.values())
                oracle_all_ok = sum(
                    any(_is_record_correct(strat_maps[s][qid]) for s in sorted_strats)
                    for qid in common_all
                )
                oracle_all_acc = round(oracle_all_ok / n_all, 4)
                oracle_rows.append(
                    {
                        "model": model,
                        "pair": f"all_experts({'+'.join(sorted_strats)})",
                        "n_common": n_all,
                        "base_acc": base_acc_all,
                        "alt_acc": None,
                        "delta_alt_vs_base": None,
                        "oracle_acc": oracle_all_acc,
                        "oracle_gain_over_base": round(oracle_all_acc - base_acc_all, 4),
                        "oracle_gain_over_best": round(oracle_all_acc - best_single_acc, 4),
                        "hard_router_acc": None,
                        "hard_router_gain_over_base": None,
                        "diff_router_acc": None,
                        "diff_router_gain_over_base": None,
                        "both_correct": None,
                        "base_only_correct": None,
                        "alt_only_correct": None,
                        "both_wrong": n_all - oracle_all_ok,
                        "avg_tokens_base": None,
                        "avg_tokens_alt": None,
                        "avg_tokens_hard_router": None,
                    }
                )

    if not oracle_rows:
        print("\n[INFO] Chưa có mô hình nào có >= 2 chiến lược trùng tập id để tính Oracle Router.")
        return None

    out_oracle = pd.DataFrame(oracle_rows)
    out_oracle.to_csv(results_dir / "summary_router_oracle.csv", index=False)

    out_diff = pd.DataFrame(diff_rows)
    if not out_diff.empty:
        out_diff.to_csv(results_dir / "summary_router_by_difficulty.csv", index=False)

    print("\n=== ORACLE ROUTER (Cận trên Complexity Router trên phần giao id) ===")
    print(out_oracle.to_string(index=False))
    if not out_diff.empty:
        print("\n=== ORACLE ROUTER BREAKDOWN THEO ĐỘ KHÓ ===")
        print(out_diff.to_string(index=False))
    print(
        "\n[Ghi chú] oracle_gain_over_base = cận trên cải thiện tối đa mà Complexity Router "
        "có thể đạt so với base (zeroshot); alt_only_correct = số câu base sai nhưng nhánh mở rộng cứu được."
    )
    return out_oracle


def clean_cot_prediction(text: str) -> str:
    """Tách lấy phần câu trả lời cuối cùng sau tiền tố 'Trả lời:' của chiến lược CoT."""
    if "Trả lời:" in text:
        # Lấy phần văn bản nằm sau chữ 'Trả lời:' cuối cùng
        return text.split("Trả lời:")[-1].strip()
    return text.strip()


def evaluate_abstractive(results_dir: Path = RESULTS_DIR):
    results_dir = Path(results_dir)
    files = sorted(
        fp
        for fp in glob.glob(str(results_dir / "vimedaqa_*.jsonl"))
        if not fp.endswith(".errors.jsonl")
    )
    if not files:
        print("Không tìm thấy kết quả ViMedAQA trong results/")
        return None

    try:
        import sacrebleu
        from rouge_score import rouge_scorer
        from bert_score import score as bertscore
    except ImportError as exc:
        print(f"[SKIP] Thiếu thư viện đánh giá abstractive ({exc}); bỏ qua summary_abstractive.csv.")
        return None

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    rows = []
    for fp in files:
        raw_records = load_jsonl(fp)
        records, n_errors = clean_records(raw_records)
        records = [r for r in records if r.get("gold_answer") and r.get("pred_answer")]
        if not records:
            continue
        model = records[0]["model"]
        strategy = records[0]["strategy"]

        preds = [clean_cot_prediction(r["pred_answer"]) for r in records]
        golds = [r["gold_answer"] for r in records]

        bleu = sacrebleu.corpus_bleu(preds, [golds]).score
        rouge_l = (
            sum(scorer.score(g, p)["rougeL"].fmeasure for g, p in zip(golds, preds))
            / len(records)
        )

        # BERTScore multilingual — dùng model mặc định đa ngôn ngữ (bert-base-multilingual-cased)
        # Đổi lang="vi" nếu bert-score hỗ trợ checkpoint tiếng Việt riêng trong môi trường của bạn.
        P, R, F1 = bertscore(preds, golds, lang="vi", verbose=False)
        bertscore_f1 = F1.mean().item()

        df = pd.DataFrame(records)
        avg_latency = df["latency_sec"].dropna().mean()
        avg_tokens = (
            df["prompt_tokens"].dropna().mean()
            + df["completion_tokens"].dropna().mean()
        )

        rows.append(
            {
                "model": model,
                "strategy": strategy,
                "BLEU": round(bleu, 2),
                "ROUGE_L": round(rouge_l, 4),
                "BERTScore_F1": round(bertscore_f1, 4),
                "n_errors": n_errors,
                "avg_latency_sec": round(float(avg_latency), 2) if pd.notna(avg_latency) else None,
                "avg_tokens_per_q": round(float(avg_tokens), 1) if pd.notna(avg_tokens) else None,
                "n_questions": len(records),
            }
        )

    if not rows:
        return None

    out = pd.DataFrame(rows).sort_values(
        ["strategy", "BERTScore_F1"], ascending=[True, False]
    )
    out.to_csv(results_dir / "summary_abstractive.csv", index=False)
    print("\n=== ViMedAQA — BLEU / ROUGE-L / BERTScore ===")
    print(out.to_string(index=False))
    print(
        "\n[Lưu ý] BLEU/ROUGE/BERTScore chỉ đo độ trùng khớp bề mặt/ngữ nghĩa, "
        "KHÔNG đo factual consistency. Để đánh giá đúng mức độ 'bịa' hay 'bỏ sót "
        "bằng chứng', cần bổ sung NLI-based hoặc LLM-as-judge faithfulness ở vòng sau."
    )
    return out


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tổng hợp kết quả đánh giá VM14K / ViMedAQA và Oracle Router.")
    ap.add_argument("--results_dir", default=str(RESULTS_DIR), help="Thư mục chứa các file kết quả .jsonl")
    ap.add_argument(
        "--skip_abstractive",
        action="store_true",
        help="Bỏ qua phần đánh giá ViMedAQA (hữu ích khi chỉ đánh giá VM14K + Router trên Colab)",
    )
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    res_dir = Path(args.results_dir)
    evaluate_mcq(res_dir)
    evaluate_router_oracle(res_dir)
    if not args.skip_abstractive:
        evaluate_abstractive(res_dir)
