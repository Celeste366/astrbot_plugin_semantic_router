"""Immutable, atomically-swappable in-memory retrieval snapshot (Stage 1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ..contracts import ResourceDocument


def l2_normalize(vector: Sequence[float] | np.ndarray, dtype: str = "<f4") -> np.ndarray:
    """Return a 1-D L2-normalised vector. Zero vectors stay zero (no NaN)."""
    arr = np.asarray(vector, dtype=dtype)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return np.asarray(arr, dtype=dtype)


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    """Single immutable reference swapped in one assignment -> lock-free reads."""

    resource_ids: tuple[str, ...]
    matrix: np.ndarray  # (N, D) float32, L2-normalised, read-only
    id_to_row: Mapping[str, int]
    documents_by_id: Mapping[str, ResourceDocument]
    bm25: BM25Okapi | None
    dim: int

    def __post_init__(self) -> None:
        self.matrix.flags.writeable = False

    def allowed_rows(self, allowed_ids: set[str]) -> list[int]:
        return [
            self.id_to_row[rid]
            for rid in self.resource_ids
            if rid in allowed_ids and rid in self.id_to_row
        ]


def build_index_snapshot(
    documents: Sequence[ResourceDocument],
    vectors_f32: Mapping[str, bytes] | None,
    dim: int | None,
    tokenize_document: Any,
) -> IndexSnapshot:
    """Build a fresh snapshot from documents + cached f32 byte blobs.

    ``tokenize_document`` is a callable ``(ResourceDocument) -> Sequence[str]``
    supplied by Agent B's tokenizer; passing it in avoids a circular import
    between ``storage`` and ``retrieval``.
    """
    docs = tuple(documents)
    vectors = vectors_f32 or {}
    ids = tuple(doc.resource_id for doc in docs)

    inferred_dim = int(dim) if dim else 0
    if not inferred_dim:
        for rid in ids:
            blob = vectors.get(rid)
            if blob:
                inferred_dim = len(blob) // 4
                break

    matrix = np.zeros((len(docs), inferred_dim), dtype="<f4")
    for row, rid in enumerate(ids):
        blob = vectors.get(rid)
        if blob and inferred_dim:
            vec = np.frombuffer(blob, dtype="<f4")
            if vec.size == inferred_dim:
                matrix[row] = l2_normalize(vec)

    corpus = [list(tokenize_document(doc)) for doc in docs]
    bm25 = BM25Okapi(corpus) if corpus else None

    return IndexSnapshot(
        resource_ids=ids,
        matrix=matrix,
        id_to_row=MappingProxyType({rid: i for i, rid in enumerate(ids)}),
        documents_by_id=MappingProxyType({doc.resource_id: doc for doc in docs}),
        bm25=bm25,
        dim=inferred_dim,
    )
