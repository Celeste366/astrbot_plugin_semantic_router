"""Offline F2 threshold grid search over a JSONL benchmark dataset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_LOW_GRID: tuple[float, ...] = (0.10, 0.14, 0.18, 0.22, 0.26)
DEFAULT_HIGH_GRID: tuple[float, ...] = (0.40, 0.46, 0.52, 0.58, 0.64)
DEFAULT_DROPOFF_GRID: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65)
DEFAULT_GRAY_KEEP = 0.28
DEFAULT_FINAL_TOP_K = 10
_DEFAULT_PARAMS = (0.18, 0.52, 0.45)


def _score_of(item: Mapping[str, Any]) -> float:
    for key in ("score", "rerank_score", "wrrf_score", "relevance_score"):
        value = item.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _id_of(item: Mapping[str, Any]) -> str | None:
    for key in ("resource_id", "id", "name"):
        value = item.get(key)
        if value is not None:
            return str(value)
    return None


def _evaluate(
    rows: Sequence[Mapping[str, Any]],
    low: float,
    high: float,
    dropoff: float,
    *,
    beta: float,
    gray_keep: float,
    final_top_k: int,
) -> dict[str, float]:
    tp = fp = fn = 0
    chat_total = 0
    chat_zero = 0

    for row in rows:
        scores = [
            (rid, _score_of(item))
            for item in row.get("candidate_scores", ()) or ()
            if (rid := _id_of(item)) is not None
        ]
        max_score = max((s for _, s in scores), default=0.0)
        cutline = dropoff * max_score
        predicted: list[str] = []
        for rid, score in sorted(scores, key=lambda pair: (-pair[1], pair[0])):
            if score < low or score < cutline:
                continue
            if score >= high or score >= gray_keep:
                predicted.append(rid)
        predicted = predicted[:final_top_k]

        if bool(row.get("is_chat_only", False)):
            chat_total += 1
            if not predicted:
                chat_zero += 1
            continue

        expected = {str(x) for x in (row.get("expected_ids", ()) or ())}
        if not expected:
            continue
        predicted_set = set(predicted)
        tp += len(expected & predicted_set)
        fp += len(predicted_set - expected)
        fn += len(expected - predicted_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    beta_sq = beta * beta
    denominator = beta_sq * precision + recall
    f2 = (1 + beta_sq) * precision * recall / denominator if denominator else 0.0
    zero_tool_rate = chat_zero / chat_total if chat_total else 1.0
    return {
        "precision": precision,
        "recall": recall,
        "f2": f2,
        "zero_tool_rate": zero_tool_rate,
    }


def calibrate_from_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    low_grid: Sequence[float] = DEFAULT_LOW_GRID,
    high_grid: Sequence[float] = DEFAULT_HIGH_GRID,
    dropoff_grid: Sequence[float] = DEFAULT_DROPOFF_GRID,
    beta: float = 2.0,
    min_zero_tool_rate: float = 0.85,
    gray_keep_threshold: float = DEFAULT_GRAY_KEEP,
    final_top_k: int = DEFAULT_FINAL_TOP_K,
) -> dict[str, Any]:
    """Return the grid point maximising tool-turn F2 subject to the chat constraint.

    Ties are resolved towards the shipped defaults so calibration is stable.
    """
    data = [row for row in rows if isinstance(row, Mapping)]
    best: tuple[tuple[float, ...], float, float, float] | None = None
    best_metrics: dict[str, float] = {}
    evaluated = 0

    for low in low_grid:
        for high in high_grid:
            if high < low:
                continue
            for dropoff in dropoff_grid:
                evaluated += 1
                metrics = _evaluate(
                    data,
                    float(low),
                    float(high),
                    float(dropoff),
                    beta=beta,
                    gray_keep=gray_keep_threshold,
                    final_top_k=final_top_k,
                )
                if metrics["zero_tool_rate"] < min_zero_tool_rate:
                    continue
                key = (
                    -metrics["f2"],
                    -metrics["zero_tool_rate"],
                    abs(float(low) - _DEFAULT_PARAMS[0]),
                    abs(float(high) - _DEFAULT_PARAMS[1]),
                    abs(float(dropoff) - _DEFAULT_PARAMS[2]),
                )
                if best is None or key < best[0]:
                    best = (key, float(low), float(high), float(dropoff))
                    best_metrics = metrics

    if best is None:
        low, high, dropoff = _DEFAULT_PARAMS
        best_metrics = _evaluate(
            data,
            low,
            high,
            dropoff,
            beta=beta,
            gray_keep=gray_keep_threshold,
            final_top_k=final_top_k,
        )
    else:
        _, low, high, dropoff = best

    return {
        "recommended": {
            "low_threshold": low,
            "high_threshold": high,
            "dropoff_ratio": dropoff,
        },
        "low_threshold": low,
        "high_threshold": high,
        "dropoff_ratio": dropoff,
        "metrics": {
            "recall": round(best_metrics.get("recall", 0.0), 6),
            "precision": round(best_metrics.get("precision", 0.0), 6),
            "f2": round(best_metrics.get("f2", 0.0), 6),
            "zero_tool_rate": round(best_metrics.get("zero_tool_rate", 0.0), 6),
        },
        "beta": beta,
        "min_zero_tool_rate": min_zero_tool_rate,
        "rows": len(data),
        "evaluated": evaluated,
    }
