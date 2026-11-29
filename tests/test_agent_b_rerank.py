"""Agent B: reranker fallback, cold zone, three temperature zones, dropout."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_router.contracts import (  # noqa: E402
    CandidateTrace,
    DecisionMode,
    ResourceDocument,
    ResourceKind,
    RerankBackendProtocol,
    RerankScoreItem,
    RouterSettings,
    RerankerProtocol,
    SelectionReason,
)
from semantic_router.rerank import SemanticReranker  # noqa: E402


def candidate(rid: str, wrrf: float = 0.01) -> CandidateTrace:
    return CandidateTrace(
        resource_id=rid, name=rid, kind=ResourceKind.TOOL, wrrf_score=wrrf
    )


def docs(candidates: list[CandidateTrace]) -> dict[str, ResourceDocument]:
    return {
        c.resource_id: ResourceDocument(
            resource_id=c.resource_id,
            kind=c.kind,
            name=c.name,
            origin="unit_test",
            description=c.name,
            parameters_summary="",
            embedding_text=c.name,
            content_hash="hash",
        )
        for c in candidates
    }


class FakeBackend:
    def __init__(self, scores: list[float], *, available: bool = True,
                 raises: bool = False) -> None:
        self._scores = scores
        self._available = available
        self._raises = raises
        self.calls: int = 0
        self.top_n: int | None = None

    @property
    def is_available(self) -> bool:
        return self._available

    async def rerank(self, query: str, documents, top_n: int):
        self.calls += 1
        self.top_n = top_n
        if self._raises:
            raise RuntimeError("rerank provider timeout")
        return [RerankScoreItem(index=i, score=s) for i, s in enumerate(self._scores)]


def run(candidates, backend, settings):
    reranker = SemanticReranker()
    assert isinstance(reranker, RerankerProtocol)
    return asyncio.run(
        reranker.rerank_and_partition(
            rerank_query="test query",
            candidates=candidates,
            documents_by_id=docs(list(candidates)),
            backend=backend,
            settings=settings,
        )
    )


def test_empty_candidates_and_backend_fallback() -> None:
    reranker = SemanticReranker()
    empty, flags = asyncio.run(
        reranker.rerank_and_partition(
            rerank_query="q", candidates=[], documents_by_id={},
            backend=None, settings=RouterSettings(),
        )
    )
    assert empty.direct_keep_ids == [] and empty.candidates == []
    assert empty.needs_decision is False and flags == []

    candidates = [
        candidate("tool:c", 0.030), candidate("tool:a", 0.020),
        candidate("tool:b", 0.010),
    ]
    selection, flags = run(candidates, None, RouterSettings(final_top_k=2))
    assert flags == ["rerank_fallback_wrrf"]
    assert selection.direct_keep_ids == ["tool:c", "tool:a"]
    assert all(c.reason is SelectionReason.FALLBACK_RETAINED
               for c in selection.candidates if c.selected)
    assert selection.candidates[2].reason is SelectionReason.TOP_K_TRUNCATED

    failed, failed_flags = run(candidates, FakeBackend([0.9], raises=True), RouterSettings())
    assert failed_flags == ["rerank_fallback_wrrf"]
    assert len(failed.direct_keep_ids) == 3

    unavailable, _ = run(candidates, FakeBackend([], available=False), RouterSettings())
    assert unavailable.direct_keep_ids == ["tool:c", "tool:a", "tool:b"]


def test_cold_chat_zero_tool() -> None:
    candidates = [candidate("tool:a"), candidate("tool:b")]
    selection, flags = run(candidates, FakeBackend([0.15, 0.10]), RouterSettings())
    assert flags == []
    assert selection.is_cold_chat is True
    assert selection.direct_keep_ids == []
    assert selection.gray_zone_ids == []
    assert selection.needs_decision is False
    assert all(c.reason is SelectionReason.BELOW_LOW_THRESHOLD
               for c in selection.candidates)


def test_three_zones_dropoff_gray_recall_and_top_k() -> None:
    candidates = [
        candidate("tool:hot"), candidate("tool:warm"), candidate("tool:gray"),
        candidate("tool:drop"), candidate("tool:low"),
    ]
    backend = FakeBackend([0.80, 0.55, 0.40, 0.30, 0.10])
    assert isinstance(backend, RerankBackendProtocol)
    selection, flags = run(candidates, backend, RouterSettings(decision_mode=DecisionMode.OFF))
    assert flags == []
    assert backend.calls == 1 and backend.top_n == 5
    assert selection.is_cold_chat is False
    assert selection.top_score == pytest.approx(0.80)
    assert selection.direct_keep_ids == ["tool:hot", "tool:warm", "tool:gray"]
    assert selection.gray_zone_ids == ["tool:gray"]
    reasons = {c.resource_id: c.reason for c in selection.candidates}
    assert reasons["tool:hot"] is SelectionReason.HIGH_CONFIDENCE
    assert reasons["tool:warm"] is SelectionReason.HIGH_CONFIDENCE
    assert reasons["tool:gray"] is SelectionReason.GRAY_ZONE_RECALL
    assert reasons["tool:drop"] is SelectionReason.DROP_OFF_FILTERED
    assert reasons["tool:low"] is SelectionReason.BELOW_LOW_THRESHOLD
    assert selection.needs_decision is False

    truncated, _ = run(
        candidates, FakeBackend([0.80, 0.55, 0.40, 0.30, 0.10]),
        RouterSettings(final_top_k=1, decision_mode=DecisionMode.OFF),
    )
    assert truncated.direct_keep_ids == ["tool:hot"]
    trunc_reasons = {c.resource_id: c.reason for c in truncated.candidates}
    assert trunc_reasons["tool:warm"] is SelectionReason.TOP_K_TRUNCATED
    assert trunc_reasons["tool:gray"] is SelectionReason.TOP_K_TRUNCATED


def test_decision_trigger_gray_flat_top5_and_always() -> None:
    candidates = [
        candidate("tool:hot"), candidate("tool:warm"), candidate("tool:gray"),
        candidate("tool:drop"), candidate("tool:low"),
    ]
    scores = [0.80, 0.55, 0.40, 0.30, 0.10]

    gray_mode, _ = run(
        candidates, FakeBackend(scores),
        RouterSettings(decision_mode=DecisionMode.GRAY_ZONE),
    )
    assert gray_mode.needs_decision is True

    flat = [candidate(f"tool:{i}") for i in range(6)]
    flat_selection, _ = run(
        flat, FakeBackend([0.60, 0.59, 0.58, 0.57, 0.56, 0.10]),
        RouterSettings(decision_mode=DecisionMode.GRAY_ZONE),
    )
    assert flat_selection.gray_zone_ids == []
    assert flat_selection.needs_decision is True  # s1 - s5 = 0.04 < 0.08

    always, _ = run(
        candidates, FakeBackend(scores),
        RouterSettings(decision_mode=DecisionMode.ALWAYS),
    )
    assert always.needs_decision is True
