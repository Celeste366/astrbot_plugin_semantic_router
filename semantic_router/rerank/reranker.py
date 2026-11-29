"""Stage 4: rerank invocation + three-zone / dropout-bias truncation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ..contracts import (
    CandidateTrace,
    DecisionMode,
    ResourceDocument,
    RerankBackendProtocol,
    RerankScoreItem,
    RerankSelection,
    RerankerProtocol,
    RouterSettings,
    SelectionReason,
)

_FALLBACK_KEEP_CAP = 8
_FLAT_TOP5_GAP = 0.08


class SemanticReranker(RerankerProtocol):
    """Pure partitioner; never mutates the caller's CandidateTrace objects."""

    async def rerank_and_partition(
        self,
        *,
        rerank_query: str,
        candidates: Sequence[CandidateTrace],
        documents_by_id: Mapping[str, ResourceDocument],
        backend: RerankBackendProtocol | None,
        settings: RouterSettings,
    ) -> tuple[RerankSelection, list[str]]:
        if not candidates:
            return (
                RerankSelection(
                    direct_keep_ids=[],
                    gray_zone_ids=[],
                    needs_decision=False,
                    is_cold_chat=False,
                    top_score=0.0,
                    candidates=[],
                ),
                [],
            )

        # ---- backend unavailable / failed -> WRRF rank fallback ----------
        try:
            available = backend is not None and bool(backend.is_available)
            items: list[RerankScoreItem] = []
            if available and backend is not None:
                docs = [
                    getattr(documents_by_id.get(c.resource_id), "embedding_text", "")
                    or c.name
                    for c in candidates
                ]
                items = list(
                    await backend.rerank(
                        rerank_query, docs, top_n=len(candidates)
                    )
                )
        except Exception:
            available = False
            items = []

        if not available:
            return self._wrrf_fallback(candidates, settings)

        scores_by_index = {
            int(item.index): float(item.score)
            for item in items
            if 0 <= int(item.index) < len(candidates)
        }
        scored: list[tuple[CandidateTrace, float]] = [
            (c, scores_by_index.get(i, 0.0)) for i, c in enumerate(candidates)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].resource_id))

        # Attach rerank scores to fresh copies so both sides stay side-effect free.
        ordered = [replace(c, rerank_score=s) for c, s in scored]
        top_score = max(s for _, s in scored)
        low = float(settings.low_threshold)
        high = float(settings.high_threshold)
        dropoff = float(settings.dropoff_ratio)

        # ---- cold zone: no business tool at all --------------------------
        if top_score < low:
            below = [
                replace(
                    c,
                    selected=False,
                    reason=SelectionReason.BELOW_LOW_THRESHOLD,
                )
                for c in ordered
            ]
            return (
                RerankSelection(
                    direct_keep_ids=[],
                    gray_zone_ids=[],
                    needs_decision=False,
                    is_cold_chat=True,
                    top_score=top_score,
                    candidates=below,
                ),
                [],
            )

        cutline = dropoff * top_score
        final_cap = max(0, int(settings.final_top_k))
        gray_cap = max(0, int(settings.gray_max_keep))
        gray_floor = float(settings.gray_keep_threshold)
        decision_mode = settings.decision_mode
        mode_value = getattr(decision_mode, "value", decision_mode)

        kept: list[CandidateTrace] = []
        gray_ids: list[str] = []
        gray_kept = 0

        for candidate in ordered:
            score = float(candidate.rerank_score or 0.0)
            if score < low:
                kept.append(
                    replace(candidate, selected=False,
                            reason=SelectionReason.BELOW_LOW_THRESHOLD)
                )
                continue
            if score < cutline:
                kept.append(
                    replace(candidate, selected=False,
                            reason=SelectionReason.DROP_OFF_FILTERED)
                )
                continue

            if score >= high:
                if sum(1 for c in kept if c.selected) < final_cap:
                    kept.append(
                        replace(candidate, selected=True,
                                reason=SelectionReason.HIGH_CONFIDENCE)
                    )
                else:
                    kept.append(
                        replace(candidate, selected=False,
                                reason=SelectionReason.TOP_K_TRUNCATED)
                    )
                continue

            # Gray zone [low, high) and not drop-off filtered.
            gray_ids.append(candidate.resource_id)
            if mode_value == DecisionMode.OFF.value:
                selected_count = sum(1 for c in kept if c.selected)
                remaining = final_cap - selected_count
                if (
                    remaining > 0
                    and gray_kept < gray_cap
                    and score >= gray_floor
                ):
                    kept.append(
                        replace(candidate, selected=True,
                                reason=SelectionReason.GRAY_ZONE_RECALL)
                    )
                    gray_kept += 1
                else:
                    reason = (
                        SelectionReason.TOP_K_TRUNCATED
                        if remaining <= 0 or gray_kept >= gray_cap
                        else SelectionReason.DROP_OFF_FILTERED
                    )
                    kept.append(replace(candidate, selected=False, reason=reason))
            else:
                kept.append(
                    replace(candidate, selected=False,
                            reason=SelectionReason.BELOW_LOW_THRESHOLD)
                )

        direct_keep_ids = [c.resource_id for c in kept if c.selected]
        needs_decision = False
        if mode_value == DecisionMode.ALWAYS.value:
            needs_decision = True
        elif mode_value == DecisionMode.GRAY_ZONE.value:
            top5 = [s for _, s in scored[:5]]
            gap = top_score - top5[-1] if top5 else 0.0
            needs_decision = bool(gray_ids) or gap < _FLAT_TOP5_GAP

        return (
            RerankSelection(
                direct_keep_ids=direct_keep_ids,
                gray_zone_ids=gray_ids,
                needs_decision=needs_decision,
                is_cold_chat=False,
                top_score=top_score,
                candidates=kept,
            ),
            [],
        )

    @staticmethod
    def _wrrf_fallback(
        candidates: Sequence[CandidateTrace], settings: RouterSettings
    ) -> tuple[RerankSelection, list[str]]:
        cap = min(_FALLBACK_KEEP_CAP, max(0, int(settings.final_top_k)))
        ordered = sorted(
            candidates, key=lambda c: (-c.wrrf_score, c.resource_id)
        )
        keep_set = {c.resource_id for c in ordered[:cap]}
        kept = [
            replace(
                c,
                selected=c.resource_id in keep_set,
                reason=(
                    SelectionReason.FALLBACK_RETAINED
                    if c.resource_id in keep_set
                    else SelectionReason.TOP_K_TRUNCATED
                ),
            )
            for c in ordered
        ]
        top_score = max((c.wrrf_score for c in candidates), default=0.0)
        return (
            RerankSelection(
                direct_keep_ids=[c.resource_id for c in kept if c.selected],
                gray_zone_ids=[],
                needs_decision=False,
                is_cold_chat=False,
                top_score=top_score,
                candidates=kept,
            ),
            ["rerank_fallback_wrrf"],
        )
