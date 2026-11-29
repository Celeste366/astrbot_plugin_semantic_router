"""aiosqlite-backed persistence for the semantic router.

Every connection enables WAL + synchronous=NORMAL as required by the frozen
spec. Connections are short-lived per operation so that the recorder task and
the chat主链路 never block each other; WAL allows one writer and many readers.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

import aiosqlite

from ..contracts import (
    ManualEnrichment,
    PromptFragment,
    ResourceDocument,
    ResourcePolicy,
    RoutingDecisionTrace,
    StorageProtocol,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS resource_embeddings (
    resource_id       TEXT NOT NULL,
    embedding_profile TEXT NOT NULL,
    kind              TEXT NOT NULL DEFAULT '',
    name              TEXT NOT NULL DEFAULT '',
    origin            TEXT NOT NULL DEFAULT '',
    content_hash      TEXT NOT NULL DEFAULT '',
    schema_tokens     INTEGER NOT NULL DEFAULT 0,
    embedding_blob    BLOB NOT NULL,
    updated_at        REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (resource_id, embedding_profile)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_profile
    ON resource_embeddings(embedding_profile);

CREATE TABLE IF NOT EXISTS resource_overrides (
    resource_id        TEXT PRIMARY KEY,
    policy             TEXT NOT NULL DEFAULT 'auto',
    aliases_json       TEXT NOT NULL DEFAULT '[]',
    use_cases_json     TEXT NOT NULL DEFAULT '[]',
    custom_desc        TEXT NOT NULL DEFAULT '',
    depends_on_json    TEXT NOT NULL DEFAULT '[]',
    bound_prompts_json TEXT NOT NULL DEFAULT '[]',
    updated_at         REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS prompt_fragments (
    fragment_id        TEXT PRIMARY KEY,
    source_plugin      TEXT NOT NULL DEFAULT '',
    title              TEXT NOT NULL DEFAULT '',
    content            TEXT NOT NULL DEFAULT '',
    bind_resources_json TEXT NOT NULL DEFAULT '[]',
    always_keep        INTEGER NOT NULL DEFAULT 0,
    enabled            INTEGER NOT NULL DEFAULT 1,
    priority           INTEGER NOT NULL DEFAULT 0,
    updated_at         REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS routing_traces (
    request_id          TEXT PRIMARY KEY,
    created_at          REAL NOT NULL,
    umo                 TEXT NOT NULL DEFAULT '',
    conversation_id     TEXT NOT NULL DEFAULT '',
    query_preview       TEXT NOT NULL DEFAULT '',
    initial_tool_count  INTEGER NOT NULL DEFAULT 0,
    selected_tool_count INTEGER NOT NULL DEFAULT 0,
    tokens_before       INTEGER NOT NULL DEFAULT 0,
    tokens_after        INTEGER NOT NULL DEFAULT 0,
    total_latency_ms    REAL NOT NULL DEFAULT 0,
    degraded_json       TEXT NOT NULL DEFAULT '[]',
    detail_json         TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_traces_created_at ON routing_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_umo ON routing_traces(umo);
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _loads_json(text: str | None, fallback: Any) -> Any:
    if not text:
        return fallback
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return fallback


class SQLiteStore(StorageProtocol):
    """Concrete StorageProtocol implementation (Agent B ownership)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._closed = False
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def _ensure_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=NORMAL")
            await conn.execute("PRAGMA busy_timeout=5000")
            self._conn = conn
        return self._conn

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._lock:
            conn = await self._ensure_conn()
            try:
                yield conn
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connection() as conn:
            await conn.executescript(_SCHEMA)
        self._closed = False

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    async def load_cached_embeddings(
        self, embedding_profile: str
    ) -> dict[str, tuple[str, bytes]]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT resource_id, content_hash, embedding_blob "
                "FROM resource_embeddings WHERE embedding_profile = ?",
                (embedding_profile,),
            )
            rows = await cursor.fetchall()
        result: dict[str, tuple[str, bytes]] = {}
        for row in rows:
            blob = row["embedding_blob"]
            result[row["resource_id"]] = (
                row["content_hash"],
                bytes(blob) if blob is not None else b"",
            )
        return result

    async def upsert_embeddings(
        self,
        embedding_profile: str,
        items: Sequence[tuple[ResourceDocument, bytes]],
    ) -> None:
        if not items:
            return
        import time

        now = time.time()
        payload = [
            (
                doc.resource_id,
                embedding_profile,
                doc.kind.value if hasattr(doc.kind, "value") else str(doc.kind),
                doc.name,
                doc.origin,
                doc.content_hash,
                int(doc.estimated_schema_tokens),
                sqlite_blob(blob),
                now,
            )
            for doc, blob in items
        ]
        async with self._connection() as conn:
            await conn.executemany(
                "INSERT INTO resource_embeddings ("
                "resource_id, embedding_profile, kind, name, origin, content_hash, "
                "schema_tokens, embedding_blob, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(resource_id, embedding_profile) DO UPDATE SET "
                "kind=excluded.kind, name=excluded.name, origin=excluded.origin, "
                "content_hash=excluded.content_hash, schema_tokens=excluded.schema_tokens, "
                "embedding_blob=excluded.embedding_blob, updated_at=excluded.updated_at",
                payload,
            )

    async def prune_stale_embeddings(
        self, embedding_profile: str, active_resource_ids: set[str]
    ) -> int:
        async with self._connection() as conn:
            if active_resource_ids:
                placeholders = ",".join("?" for _ in active_resource_ids)
                cursor = await conn.execute(
                    f"DELETE FROM resource_embeddings "
                    f"WHERE embedding_profile = ? AND resource_id NOT IN ({placeholders})",
                    (embedding_profile, *active_resource_ids),
                )
            else:
                cursor = await conn.execute(
                    "DELETE FROM resource_embeddings WHERE embedding_profile = ?",
                    (embedding_profile,),
                )
            return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # Manual enrichment / overrides
    # ------------------------------------------------------------------
    async def get_all_overrides(self) -> dict[str, ManualEnrichment]:
        async with self._connection() as conn:
            cursor = await conn.execute("SELECT * FROM resource_overrides")
            rows = await cursor.fetchall()
        result: dict[str, ManualEnrichment] = {}
        for row in rows:
            try:
                policy = ResourcePolicy(row["policy"])
            except ValueError:
                policy = ResourcePolicy.AUTO
            result[row["resource_id"]] = ManualEnrichment(
                policy=policy,
                aliases=list(_loads_json(row["aliases_json"], [])),
                use_cases=list(_loads_json(row["use_cases_json"], [])),
                custom_desc=row["custom_desc"] or "",
                depends_on=list(_loads_json(row["depends_on_json"], [])),
                bound_prompt_ids=list(_loads_json(row["bound_prompts_json"], [])),
            )
        return result

    async def upsert_override(
        self, resource_id: str, enrichment: ManualEnrichment
    ) -> None:
        import time

        payload = (
            resource_id,
            enrichment.policy.value
            if hasattr(enrichment.policy, "value")
            else str(enrichment.policy),
            _dumps(list(enrichment.aliases)),
            _dumps(list(enrichment.use_cases)),
            enrichment.custom_desc or "",
            _dumps(list(enrichment.depends_on)),
            _dumps(list(enrichment.bound_prompt_ids)),
            time.time(),
        )
        async with self._connection() as conn:
            await conn.execute(
                "INSERT INTO resource_overrides ("
                "resource_id, policy, aliases_json, use_cases_json, custom_desc, "
                "depends_on_json, bound_prompts_json, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(resource_id) DO UPDATE SET "
                "policy=excluded.policy, aliases_json=excluded.aliases_json, "
                "use_cases_json=excluded.use_cases_json, custom_desc=excluded.custom_desc, "
                "depends_on_json=excluded.depends_on_json, "
                "bound_prompts_json=excluded.bound_prompts_json, "
                "updated_at=excluded.updated_at",
                payload,
            )

    # ------------------------------------------------------------------
    # Prompt fragments
    # ------------------------------------------------------------------
    async def list_prompt_fragments(self) -> list[PromptFragment]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT * FROM prompt_fragments "
                "ORDER BY priority DESC, updated_at DESC, fragment_id ASC"
            )
            rows = await cursor.fetchall()
        return [
            PromptFragment(
                fragment_id=row["fragment_id"],
                source_plugin=row["source_plugin"] or "",
                title=row["title"] or "",
                content=row["content"] or "",
                bind_resources=list(_loads_json(row["bind_resources_json"], [])),
                always_keep=bool(row["always_keep"]),
                enabled=bool(row["enabled"]),
                priority=int(row["priority"]),
                updated_at=float(row["updated_at"]),
            )
            for row in rows
        ]

    async def upsert_prompt_fragment(self, fragment: PromptFragment) -> None:
        import time

        updated_at = fragment.updated_at or time.time()
        payload = (
            fragment.fragment_id,
            fragment.source_plugin,
            fragment.title,
            fragment.content,
            _dumps(list(fragment.bind_resources)),
            int(bool(fragment.always_keep)),
            int(bool(fragment.enabled)),
            int(fragment.priority),
            updated_at,
        )
        async with self._connection() as conn:
            await conn.execute(
                "INSERT INTO prompt_fragments ("
                "fragment_id, source_plugin, title, content, bind_resources_json, "
                "always_keep, enabled, priority, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(fragment_id) DO UPDATE SET "
                "source_plugin=excluded.source_plugin, title=excluded.title, "
                "content=excluded.content, bind_resources_json=excluded.bind_resources_json, "
                "always_keep=excluded.always_keep, enabled=excluded.enabled, "
                "priority=excluded.priority, updated_at=excluded.updated_at",
                payload,
            )

    async def delete_prompt_fragment(self, fragment_id: str) -> bool:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "DELETE FROM prompt_fragments WHERE fragment_id = ?", (fragment_id,)
            )
            return int(cursor.rowcount) > 0

    # ------------------------------------------------------------------
    # Traces
    # ------------------------------------------------------------------
    @staticmethod
    def _trace_row(trace: RoutingDecisionTrace) -> tuple[Any, ...]:
        detail = {
            "router_mode": trace.router_mode,
            "query_retrieval": trace.query_retrieval,
            "latency_ms": dict(trace.latency_ms),
            "candidates": [asdict(c) for c in trace.candidates],
            "progressive_calls": list(trace.progressive_calls),
        }
        return (
            trace.request_id,
            trace.created_at,
            trace.umo,
            trace.conversation_id,
            trace.query_primary[:500],
            int(trace.initial_tool_count),
            int(trace.selected_tool_count),
            int(trace.tokens_before),
            int(trace.tokens_after),
            float(sum(trace.latency_ms.values())),
            _dumps(list(trace.degraded_stages)),
            _dumps(detail),
        )

    async def insert_trace(self, trace: RoutingDecisionTrace) -> None:
        await self.insert_traces_batch((trace,))

    async def insert_traces_batch(
        self, traces: Sequence[RoutingDecisionTrace]
    ) -> None:
        if not traces:
            return
        payload = [self._trace_row(trace) for trace in traces]
        async with self._connection() as conn:
            await conn.executemany(
                "INSERT INTO routing_traces ("
                "request_id, created_at, umo, conversation_id, query_preview, "
                "initial_tool_count, selected_tool_count, tokens_before, tokens_after, "
                "total_latency_ms, degraded_json, detail_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(request_id) DO UPDATE SET "
                "created_at=excluded.created_at, umo=excluded.umo, "
                "conversation_id=excluded.conversation_id, "
                "query_preview=excluded.query_preview, "
                "initial_tool_count=excluded.initial_tool_count, "
                "selected_tool_count=excluded.selected_tool_count, "
                "tokens_before=excluded.tokens_before, tokens_after=excluded.tokens_after, "
                "total_latency_ms=excluded.total_latency_ms, "
                "degraded_json=excluded.degraded_json, detail_json=excluded.detail_json",
                payload,
            )

    async def query_traces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        umo: str | None = None,
        degraded_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if umo is not None:
            clauses.append("umo = ?")
            params.append(umo)
        if degraded_only:
            clauses.append("(degraded_json IS NOT NULL AND degraded_json <> '[]' "
                           "AND degraded_json <> '')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM routing_traces {where} "
            f"ORDER BY created_at DESC, request_id DESC LIMIT ? OFFSET ?"
        )
        params.extend((int(limit), int(offset)))
        async with self._connection() as conn:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["degraded_stages"] = _loads_json(item.pop("degraded_json", None), [])
            detail = _loads_json(item.pop("detail_json", None), {})
            item["detail"] = detail
            for key in ("router_mode", "query_retrieval", "latency_ms",
                        "candidates", "progressive_calls"):
                item[key] = detail.get(
                    key,
                    [] if key in ("latency_ms", "candidates", "progressive_calls") else "",
                )
            result.append(item)
        return result

    async def get_stats_summary(self, since_ts: float) -> dict[str, Any]:
        async with self._connection() as conn:
            cursor = await conn.execute(
                "SELECT total_latency_ms, tokens_before, tokens_after, "
                "selected_tool_count FROM routing_traces WHERE created_at >= ?",
                (float(since_ts),),
            )
            rows = await cursor.fetchall()
        latencies = sorted(float(r["total_latency_ms"]) for r in rows)
        count = len(rows)
        if not count:
            return {
                "since_ts": float(since_ts),
                "total_requests": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_tokens_saved": 0,
                "avg_tokens_saved": 0.0,
                "zero_tool_rate": 0.0,
                "zero_tool_count": 0,
            }
        # Nearest-rank P95, clamped to the available sample.
        p95_index = max(0, min(count - 1, int(round(0.95 * count)) - 1))
        saved = [
            max(0, int(r["tokens_before"]) - int(r["tokens_after"])) for r in rows
        ]
        zero_tools = sum(1 for r in rows if int(r["selected_tool_count"]) == 0)
        return {
            "since_ts": float(since_ts),
            "total_requests": count,
            "avg_latency_ms": sum(latencies) / count,
            "p95_latency_ms": latencies[p95_index],
            "total_tokens_saved": int(sum(saved)),
            "avg_tokens_saved": sum(saved) / count,
            "zero_tool_rate": zero_tools / count,
            "zero_tool_count": zero_tools,
        }

    async def delete_oldest_traces(self, keep: int) -> int:
        """Extra helper (not part of StorageProtocol) used by TraceRecorder trimming."""
        keep = max(0, int(keep))
        async with self._connection() as conn:
            cursor = await conn.execute(
                "DELETE FROM routing_traces WHERE request_id IN ("
                "SELECT request_id FROM routing_traces "
                "ORDER BY created_at DESC, request_id DESC LIMIT -1 OFFSET ?"
                ")",
                (keep,),
            )
            return int(cursor.rowcount)


def sqlite_blob(blob: bytes | bytearray | memoryview | Sequence[float]) -> bytes:
    """Normalise an embedding to the exact little-endian float32 byte layout."""
    if isinstance(blob, (bytes, bytearray, memoryview)):
        return bytes(blob)
    import numpy as np

    return np.asarray(blob, dtype="<f4").tobytes()
