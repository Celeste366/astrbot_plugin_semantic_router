"""Agent B: SQLite storage, WAL concurrency, vector byte fidelity, traces."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import aiosqlite
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_router.contracts import (  # noqa: E402
    CandidateTrace,
    ManualEnrichment,
    PromptFragment,
    ResourceDocument,
    ResourceKind,
    ResourcePolicy,
    RoutingDecisionTrace,
    SelectionReason,
    StorageProtocol,
)
from semantic_router.storage import SQLiteStore  # noqa: E402


def make_doc(resource_id: str, values: tuple[float, ...]) -> tuple[ResourceDocument, bytes]:
    doc = ResourceDocument(
        resource_id=resource_id,
        kind=ResourceKind.TOOL,
        name=resource_id.split(":")[-1],
        origin="test_plugin",
        description="demo",
        parameters_summary="x: int",
        embedding_text="demo tool",
        content_hash=f"hash-{resource_id}",
        estimated_schema_tokens=42,
    )
    return doc, np.asarray(values, dtype="<f4").tobytes()


def test_store_implements_protocol_and_enables_wal(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "router.db")
    assert isinstance(store, StorageProtocol)

    async def scenario() -> None:
        await store.initialize()

        async with aiosqlite.connect(tmp_path / "router.db") as conn:
            cursor = await conn.execute("PRAGMA journal_mode")
            assert (await cursor.fetchone())[0].lower() == "wal"

        # synchronous=NORMAL is per-connection: verify on a store connection.
        async with store._connection() as conn:
            cursor = await conn.execute("PRAGMA synchronous")
            assert (await cursor.fetchone())[0] == 1  # NORMAL

        tables = {
            "resource_embeddings", "resource_overrides",
            "prompt_fragments", "routing_traces",
        }
        async with aiosqlite.connect(tmp_path / "router.db") as conn:
            cursor = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            found = {row[0] for row in await cursor.fetchall()}
        assert tables <= found
        await store.close()

    asyncio.run(scenario())


def test_concurrent_wal_read_write_and_float32_roundtrip(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "router.db")
    values = (0.1, 0.25, -0.75, 1.5)
    doc, blob = make_doc("tool:alpha", values)

    async def scenario() -> None:
        await store.initialize()

        async def writer(i: int) -> None:
            d, b = make_doc(f"tool:alpha{i}", (i * 0.1, 0.2, 0.3, 0.4))
            await store.upsert_embeddings("prov:model:4", [(d, b)])

        await asyncio.gather(
            store.upsert_embeddings("prov:model:4", [(doc, blob)]),
            writer(1),
            writer(2),
            store.load_cached_embeddings("prov:model:4"),
        )
        cached = await store.load_cached_embeddings("prov:model:4")
        assert set(cached) == {"tool:alpha", "tool:alpha1", "tool:alpha2"}
        content_hash, restored = cached["tool:alpha"]
        assert content_hash == doc.content_hash
        np.testing.assert_array_equal(
            np.frombuffer(restored, dtype="<f4"),
            np.asarray(values, dtype="<f4"),
        )
        assert restored == blob

        removed = await store.prune_stale_embeddings(
            "prov:model:4", {"tool:alpha"}
        )
        assert removed == 2
        assert set(await store.load_cached_embeddings("prov:model:4")) == {"tool:alpha"}
        await store.close()

    asyncio.run(scenario())


def test_overrides_and_prompt_fragments_crud(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "router.db")

    async def scenario() -> None:
        await store.initialize()
        await store.upsert_override(
            "tool:alpha",
            ManualEnrichment(
                policy=ResourcePolicy.ALWAYS_KEEP,
                aliases=["阿尔法", "alpha tool"],
                use_cases=["日常查询"],
                custom_desc="核心工具",
                depends_on=["tool:beta"],
                bound_prompt_ids=["frag-1"],
            ),
        )
        overrides = await store.get_all_overrides()
        enrichment = overrides["tool:alpha"]
        assert enrichment.policy is ResourcePolicy.ALWAYS_KEEP
        assert enrichment.aliases == ["阿尔法", "alpha tool"]
        assert enrichment.depends_on == ["tool:beta"]

        fragment = PromptFragment(
            fragment_id="frag-1",
            source_plugin="demo",
            title="演示片段",
            content="这是一段提示词",
            bind_resources=["tool:alpha"],
            always_keep=True,
            priority=5,
        )
        await store.upsert_prompt_fragment(fragment)
        fragments = await store.list_prompt_fragments()
        assert len(fragments) == 1
        assert fragments[0].fragment_id == "frag-1"
        assert fragments[0].content == "这是一段提示词"
        assert fragments[0].always_keep is True

        assert await store.delete_prompt_fragment("frag-1") is True
        assert await store.delete_prompt_fragment("frag-1") is False
        assert await store.list_prompt_fragments() == []
        await store.close()

    asyncio.run(scenario())


def make_trace(request_id: str, created_at: float, *, selected: int = 3,
               degraded: bool = False, before: int = 1000, after: int = 400) -> RoutingDecisionTrace:
    return RoutingDecisionTrace(
        request_id=request_id,
        created_at=created_at,
        umo="aiocqhttp:group:123" if not degraded else "aiocqhttp:group:999",
        conversation_id="cid-1",
        router_mode="active",
        query_primary=f"query {request_id}",
        query_retrieval=f"query {request_id}\n上下文: ...",
        degraded_stages=["embed_fallback_bm25"] if degraded else [],
        latency_ms={"embed": 12.5, "rerank": 30.0},
        initial_tool_count=10,
        selected_tool_count=selected,
        tokens_before=before,
        tokens_after=after,
        candidates=[
            CandidateTrace(
                resource_id="tool:alpha", name="alpha", kind=ResourceKind.TOOL,
                wrrf_score=0.012, selected=True, reason=SelectionReason.HIGH_CONFIDENCE,
            )
        ],
    )


def test_trace_query_filters_stats_and_trimming(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "router.db")

    async def scenario() -> None:
        await store.initialize()
        now = time.time()
        await store.insert_trace(make_trace("r1", now - 50))
        await store.insert_trace(make_trace("r2", now - 40, selected=0, before=800, after=200))
        await store.insert_trace(make_trace("r3", now - 30, degraded=True))

        all_rows = await store.query_traces(limit=10)
        assert [row["request_id"] for row in all_rows] == ["r3", "r2", "r1"]
        assert all_rows[0]["degraded_stages"] == ["embed_fallback_bm25"]
        assert all_rows[0]["candidates"][0]["reason"] == "high_confidence"

        scoped = await store.query_traces(limit=10, umo="aiocqhttp:group:123")
        assert len(scoped) == 2
        degraded = await store.query_traces(limit=10, degraded_only=True)
        assert [row["request_id"] for row in degraded] == ["r3"]
        paged = await store.query_traces(limit=1, offset=1)
        assert paged[0]["request_id"] == "r2"

        stats = await store.get_stats_summary(now - 100)
        assert stats["total_requests"] == 3
        assert stats["avg_latency_ms"] == pytest.approx(42.5)
        assert stats["p95_latency_ms"] == pytest.approx(42.5)
        assert stats["total_tokens_saved"] == 1800
        assert stats["zero_tool_rate"] == pytest.approx(1 / 3)

        deleted = await store.delete_oldest_traces(keep=1)
        assert deleted == 2
        assert [row["request_id"] for row in await store.query_traces()] == ["r3"]
        await store.close()

    asyncio.run(scenario())
