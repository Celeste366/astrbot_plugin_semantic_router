"""Stage 3: dense + BM25 hybrid recall with weighted reciprocal-rank fusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..contracts import (
    CandidateTrace,
    ResourceDocument,
    ResourcePolicy,
    RetrieverProtocol,
    RouterSettings,
)
from ..storage.index_snapshot import IndexSnapshot, build_index_snapshot, l2_normalize
from .tokenizer import build_corpus_tokens, tokenize_query


def _is_blacklisted(doc: ResourceDocument) -> bool:
    policy = doc.enrichment.policy
    value = getattr(policy, "value", policy)
    return value == ResourcePolicy.BLACKLIST.value


class HybridRetriever(RetrieverProtocol):
    """Lock-free reader of a single atomically-replaced IndexSnapshot."""

    def __init__(self) -> None:
        self._snapshot: IndexSnapshot | None = None

    def rebuild_snapshot(
        self,
        documents: Sequence[ResourceDocument],
        vectors_f32: Mapping[str, bytes] | None,
        dim: int | None,
    ) -> None:
        snapshot = build_index_snapshot(
            documents, vectors_f32, dim, build_corpus_tokens
        )
        # Single-reference assignment: readers see either the old or new snapshot.
        self._snapshot = snapshot

    @property
    def snapshot(self) -> IndexSnapshot | None:
        return self._snapshot

    def retrieve(
        self,
        *,
        query_text: str,
        query_vector: Sequence[float] | None,
        allowed_ids: set[str],
        settings: RouterSettings,
    ) -> tuple[list[CandidateTrace], list[str]]:
        snap = self._snapshot
        if snap is None or not snap.resource_ids or not allowed_ids:
            return [], []

        rows = [
            row
            for row in snap.allowed_rows(set(allowed_ids))
            if not _is_blacklisted(snap.documents_by_id[snap.resource_ids[row]])
        ]
        if not rows:
            return [], []

        degraded_flags: list[str] = []
        dense_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        dense_ok = False

        if query_vector is not None and snap.dim > 0:
            q_vec = l2_normalize(query_vector)
            if q_vec.size == snap.dim:
                scores = snap.matrix[rows] @ q_vec
                order = sorted(
                    range(len(rows)),
                    key=lambda i: (-float(scores[i]), snap.resource_ids[rows[i]]),
                )
                top_k = max(0, int(settings.vector_top_k))
                for rank, idx in enumerate(order[:top_k], start=1):
                    rid = snap.resource_ids[rows[idx]]
                    dense_scores[rid] = float(scores[idx])
                    dense_ranks[rid] = rank
                dense_ok = True

        if not dense_ok:
            # Embedding failure / dimension mismatch -> BM25-only degradation.
            degraded_flags.append("embed_fallback_bm25")

        bm25_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        if snap.bm25 is not None:
            query_tokens = tokenize_query(query_text)
            all_scores = np.asarray(snap.bm25.get_scores(query_tokens), dtype=float)
            if all_scores.size == len(snap.resource_ids):
                # On embedding fallback, recall more candidates to compensate.
                bm25_k = (
                    max(0, int(settings.bm25_top_k))
                    if dense_ok
                    else max(0, int(settings.rerank_max_candidates))
                )
                ordered_rows = sorted(
                    rows,
                    key=lambda row: (
                        -float(all_scores[row]),
                        snap.resource_ids[row],
                    ),
                )
                for rank, row in enumerate(ordered_rows[:bm25_k], start=1):
                    rid = snap.resource_ids[row]
                    bm25_scores[rid] = float(all_scores[row])
                    bm25_ranks[rid] = rank

        k = max(0, int(settings.wrrf_k))
        w_dense = float(settings.wrrf_dense_weight)
        w_bm25 = float(settings.wrrf_bm25_weight)
        fused: list[tuple[float, str]] = []
        for rid in set(dense_scores) | set(bm25_scores):
            score = 0.0
            if rid in dense_ranks:
                score += w_dense / (k + dense_ranks[rid])
            if rid in bm25_ranks:
                score += w_bm25 / (k + bm25_ranks[rid])
            fused.append((score, rid))

        fused.sort(key=lambda pair: (-pair[0], pair[1]))
        cap = max(0, int(settings.rerank_max_candidates))
        candidates: list[CandidateTrace] = []
        for score, rid in fused[:cap]:
            doc = snap.documents_by_id[rid]
            candidates.append(
                CandidateTrace(
                    resource_id=rid,
                    name=doc.name,
                    kind=doc.kind,
                    origin=doc.origin,
                    dense_score=dense_scores.get(rid),
                    dense_rank=dense_ranks.get(rid),
                    bm25_score=bm25_scores.get(rid),
                    bm25_rank=bm25_ranks.get(rid),
                    wrrf_score=score,
                )
            )
        return candidates, degraded_flags
