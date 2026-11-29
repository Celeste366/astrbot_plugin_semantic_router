import asyncio
import re

from ..contracts import DecisionMode
from ..contracts import SelectionReason as Reason
from ..discovery.extractor import estimate

MULTI_INTENT = re.compile(r"并且|另外|同时|顺便|然后|以及|\band\b|\balso\b", re.I)


def clip(text, budget):
    lo, hi = 0, min(len(text), (budget + 1) * 4)
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if estimate(text[:middle]) <= budget:
            lo = middle
        else:
            hi = middle - 1
    return text[:lo]


class DecisionEnhancer:
    async def apply(self, selection, query, persona, docs, backend, settings):
        original = {item.resource_id: item.reason for item in selection.candidates}
        hot = {
            rid: Reason.FALLBACK_RETAINED
            if original.get(rid) == Reason.FALLBACK_RETAINED
            else Reason.HIGH_CONFIDENCE
            for rid in selection.direct_keep_ids
        }
        gray = [
            candidate.resource_id
            for candidate in selection.candidates
            if candidate.resource_id in selection.gray_zone_ids
            and candidate.rerank_score is not None
            and candidate.rerank_score
            >= max(
                settings.gray_keep_threshold,
                selection.top_score * settings.dropoff_ratio,
            )
        ]
        # The reranker can supply an already chosen fallback when scores are unavailable.
        if selection.gray_zone_ids and all(
            c.rerank_score is None for c in selection.candidates
        ):
            gray = selection.gray_zone_ids
        fallback = {
            **hot,
            **dict.fromkeys(gray[: settings.gray_max_keep], Reason.GRAY_ZONE_RECALL),
        }
        scores = [
            c.rerank_score for c in selection.candidates if c.rerank_score is not None
        ]
        flat = (
            len(scores) >= 5
            and scores[0] - scores[4] < 0.08
            and MULTI_INTENT.search(query.primary)
        )
        use_decision = settings.decision_mode == DecisionMode.ALWAYS or (
            settings.decision_mode == DecisionMode.GRAY_ZONE
            and (selection.needs_decision or selection.gray_zone_ids or flat)
        )
        if not use_decision or not scores:
            return fallback, []
        if backend is None or not backend.is_available:
            return fallback, ["decision_unavailable"]

        batch_size = min(settings.decision_batch_size, backend.max_questions_per_batch)
        if batch_size <= 0:
            return fallback, ["decision_unavailable"]
        candidates = sorted(
            (
                c
                for c in selection.candidates
                if c.resource_id in docs
                and c.rerank_score is not None
                and (
                    settings.decision_mode == DecisionMode.ALWAYS
                    or c.rerank_score >= settings.low_threshold
                )
            ),
            key=lambda c: (
                c.resource_id not in selection.gray_zone_ids,
                -c.rerank_score,
            ),
        )[: max(16, settings.decision_batch_size)]
        if not candidates:
            return fallback, []
        budget = settings.decision_context_tokens
        state = clip(
            f"用户请求：{clip(query.primary, budget // 2)}\n"
            f"近期对话：{clip(query.context_summary, budget // 4)}\n"
            f"角色：{clip(persona, budget // 4)}",
            budget,
        )
        batches = []
        for i in range(0, len(candidates), batch_size):
            batch = {
                c.resource_id: f"{docs[c.resource_id].name} ({docs[c.resource_id].description[:160]})"
                for c in candidates[i : i + batch_size]
            }
            batches.append(
                backend.judge_candidates(state, batch, settings.decision_threshold)
            )

        results = await asyncio.gather(*batches, return_exceptions=True)
        if any(isinstance(result, Exception) for result in results):
            return fallback, ["decision_failed"]
        chosen = dict(fallback)
        for result in results:
            for rid, verdict in result.items():
                if selection_item := next(
                    (item for item in candidates if item.resource_id == rid), None
                ):
                    selection_item.decision_prob = verdict.probability
                    if verdict.keep:
                        chosen[rid] = Reason.DECISION_APPROVED
                    elif rid not in hot:
                        chosen.pop(rid, None)
                        selection_item.reason = Reason.DECISION_REJECTED
        return chosen, []
