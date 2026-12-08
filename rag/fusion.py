"""Rank-based candidate fusion utilities for Hybrid RAG."""

from typing import Mapping, Sequence


def weighted_rrf(
    ranked_lists: Mapping[str, Sequence[tuple[str, float]]],
    weights: Mapping[str, float],
    k_rrf: int = 60,
) -> list[tuple[str, float]]:
    """Fuse ranked (child_id, score) lists via Weighted Reciprocal Rank Fusion.

    Each branch uses 1-based rank: score += w_branch / (k_rrf + rank).
    Branches with weight == 0 are skipped; ties are broken deterministically by child_id.
    """
    if k_rrf <= 0:
        raise ValueError(f"k_rrf must be > 0; got {k_rrf}.")
    for branch, w in weights.items():
        if float(w) < 0.0:
            raise ValueError(f"Weight for branch {branch!r} must be >= 0; got {w}.")

    fused: dict[str, float] = {}
    for branch, items in ranked_lists.items():
        w = float(weights.get(branch, 1.0))
        if w < 0.0:
            raise ValueError(f"Weight for branch {branch!r} must be >= 0; got {w}.")
        if w == 0.0 or not items:
            continue
        seen: set[str] = set()
        rank = 0
        for cid, _ in items:
            if cid in seen:
                continue
            seen.add(cid)
            rank += 1
            fused[cid] = fused.get(cid, 0.0) + w / (k_rrf + rank)

    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
