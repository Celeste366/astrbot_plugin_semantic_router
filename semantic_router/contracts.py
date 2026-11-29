"""Frozen shared contracts between Agent A (Host/Engine/Policy) and Agent B (Storage/IR/WebUI).

IMPORTANT FOR ALL AGENTS:
- Place this file at `astrbot_plugin_semantic_router/semantic_router/contracts.py`.
- DO NOT rename or alter existing classes, fields, enum values, or method signatures in this file.
- Both Agent A and Agent B import from this module so their work integrates with zero merge conflicts.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class ResourceKind(str, enum.Enum):
    TOOL = "tool"
    MCP_TOOL = "mcp_tool"
    SKILL = "skill"
    SUBAGENT = "subagent"


class ResourcePolicy(str, enum.Enum):
    AUTO = "auto"
    ALWAYS_KEEP = "always_keep"
    BLACKLIST = "blacklist"


class RouterMode(str, enum.Enum):
    ACTIVE = "active"
    ON_DEMAND = "on_demand"
    SHADOW = "shadow"
    BYPASS = "bypass"


class MetaToolMode(str, enum.Enum):
    ALWAYS = "always"
    CONDITIONAL = "conditional"
    DISABLED = "disabled"


class DecisionMode(str, enum.Enum):
    OFF = "off"
    GRAY_ZONE = "gray_zone"
    ALWAYS = "always"


class SelectionReason(str, enum.Enum):
    # Kept reasons
    META_TOOL = "meta_tool"
    WHITELIST_PINNED = "whitelist_pinned"
    SPECIAL_PROTECTED = "special_protected"
    STICKY_SESSION = "sticky_session"
    HIGH_CONFIDENCE = "high_confidence"
    GRAY_ZONE_RECALL = "gray_zone_recall"
    DECISION_APPROVED = "decision_approved"
    DEPENDENCY_COMPLETED = "dependency_completed"
    PROGRESSIVE_LOADED = "progressive_loaded"
    FALLBACK_RETAINED = "fallback_retained"
    # Filtered reasons
    BLACKLISTED = "blacklisted"
    NOT_IN_ALLOWED_POOL = "not_in_allowed_pool"
    BELOW_LOW_THRESHOLD = "below_low_threshold"
    DROP_OFF_FILTERED = "drop_off_filtered"
    TOP_K_TRUNCATED = "top_k_truncated"
    DECISION_REJECTED = "decision_rejected"


@dataclass(slots=True)
class ManualEnrichment:
    policy: ResourcePolicy = ResourcePolicy.AUTO
    aliases: list[str] = field(default_factory=list)
    use_cases: list[str] = field(default_factory=list)
    custom_desc: str = ""
    depends_on: list[str] = field(default_factory=list)
    bound_prompt_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ResourceDocument:
    resource_id: str  # "tool:{name}" | "mcp:{server}:{name}" | "skill:{name}" | "subagent:{name}"
    kind: ResourceKind
    name: str
    origin: str
    description: str
    parameters_summary: str
    embedding_text: str
    content_hash: str
    estimated_schema_tokens: int = 0
    active_globally: bool = True
    enrichment: ManualEnrichment = field(default_factory=ManualEnrichment)


@dataclass(slots=True)
class PromptFragment:
    fragment_id: str
    source_plugin: str
    title: str
    content: str
    bind_resources: list[str] = field(default_factory=list)
    always_keep: bool = False
    enabled: bool = True
    priority: int = 0
    updated_at: float = 0.0


@dataclass(slots=True)
class RouterSettings:
    router_mode: RouterMode = RouterMode.ON_DEMAND
    meta_tool_mode: MetaToolMode = MetaToolMode.ALWAYS
    meta_wake_floor: float = 0.08
    max_meta_calls_per_turn: int = 3
    decision_mode: DecisionMode = DecisionMode.OFF
    vector_top_k: int = 30
    bm25_top_k: int = 20
    wrrf_k: int = 60
    wrrf_dense_weight: float = 0.65
    wrrf_bm25_weight: float = 0.35
    rerank_max_candidates: int = 30
    final_top_k: int = 10
    gray_max_keep: int = 4
    low_threshold: float = 0.18
    gray_keep_threshold: float = 0.28
    high_threshold: float = 0.52
    dropoff_ratio: float = 0.45
    decision_threshold: float = 0.45
    decision_context_tokens: int = 2048
    decision_batch_size: int = 16
    sticky_turns: int = 3
    sticky_max_keep: int = 4
    embed_timeout_ms: int = 1200
    rerank_timeout_ms: int = 1500
    decision_timeout_ms: int = 1800
    ultimate_fallback_strategy: str = "keep_all"  # "keep_all" | "minimal_safe"
    always_keep_resources: list[str] = field(default_factory=list)
    scope_umos: list[str] = field(default_factory=list)
    scope_is_blacklist: bool = True
    on_demand_sticky_turns: int = 5
    on_demand_sticky_max_keep: int = 8
    progressive_top_k: int = 4


@dataclass(slots=True)
class TurnAllowedPool:
    umo: str
    conversation_id: str
    request_id: str
    allowed_resource_ids: set[str]
    tools_by_resource_id: dict[str, Any]  # resource_id -> outer FunctionTool (_PermissionGuardedTool preserved)
    tool_name_to_resource_id: dict[str, str]
    skills_by_resource_id: dict[str, Any]  # resource_id -> SkillInfo
    protected_resource_ids: set[str] = field(default_factory=set)
    sticky_resource_ids: set[str] = field(default_factory=set)
    loaded_resource_ids: set[str] = field(default_factory=set)
    meta_calls_used: int = 0
    baseline_system_prompt: str = ""
    initial_estimated_tokens: int = 0


@dataclass(slots=True)
class BuiltQuery:
    primary: str
    context_summary: str
    retrieval_text: str
    rerank_text: str
    expanded: bool = False


@dataclass(slots=True)
class RerankScoreItem:
    index: int
    score: float


@dataclass(slots=True)
class DecisionVerdict:
    keep: bool
    probability: float


@dataclass(slots=True)
class CandidateTrace:
    resource_id: str
    name: str
    kind: ResourceKind
    origin: str = ""
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    wrrf_score: float = 0.0
    rerank_score: float | None = None
    decision_prob: float | None = None
    selected: bool = False
    reason: SelectionReason = SelectionReason.BELOW_LOW_THRESHOLD


@dataclass(slots=True)
class RerankSelection:
    direct_keep_ids: list[str]
    gray_zone_ids: list[str]
    needs_decision: bool
    is_cold_chat: bool
    top_score: float
    candidates: list[CandidateTrace]


@dataclass(slots=True)
class RoutingDecisionTrace:
    request_id: str
    created_at: float
    umo: str
    conversation_id: str
    router_mode: str
    query_primary: str
    query_retrieval: str
    degraded_stages: list[str] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    initial_tool_count: int = 0
    selected_tool_count: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    candidates: list[CandidateTrace] = field(default_factory=list)
    progressive_calls: list[dict[str, Any]] = field(default_factory=list)


# ==================== Cross-Agent Protocols ====================


@runtime_checkable
class EmbeddingBackendProtocol(Protocol):
    @property
    def profile_key(self) -> str: ...
    @property
    def is_available(self) -> bool: ...
    async def embed_query(self, text: str) -> list[float]: ...
    async def embed_documents(
        self, texts: Sequence[str], batch_size: int = 16
    ) -> list[list[float]]: ...


@runtime_checkable
class RerankBackendProtocol(Protocol):
    @property
    def is_available(self) -> bool: ...
    async def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> list[RerankScoreItem]: ...


@runtime_checkable
class DecisionBackendProtocol(Protocol):
    @property
    def is_available(self) -> bool: ...
    @property
    def max_questions_per_batch(self) -> int: ...
    async def judge_candidates(
        self, state_text: str, candidates: Mapping[str, str], threshold: float
    ) -> Mapping[str, DecisionVerdict]: ...


@runtime_checkable
class StorageProtocol(Protocol):
    """Implemented by Agent B: `semantic_router.storage.db.SQLiteStore(db_path: Path)`."""

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def load_cached_embeddings(
        self, embedding_profile: str
    ) -> dict[str, tuple[str, bytes]]: ...  # resource_id -> (content_hash, f32_bytes)
    async def upsert_embeddings(
        self,
        embedding_profile: str,
        items: Sequence[tuple[ResourceDocument, bytes]],
    ) -> None: ...
    async def prune_stale_embeddings(
        self, embedding_profile: str, active_resource_ids: set[str]
    ) -> int: ...
    async def get_all_overrides(self) -> dict[str, ManualEnrichment]: ...
    async def upsert_override(
        self, resource_id: str, enrichment: ManualEnrichment
    ) -> None: ...
    async def list_prompt_fragments(self) -> list[PromptFragment]: ...
    async def upsert_prompt_fragment(self, fragment: PromptFragment) -> None: ...
    async def delete_prompt_fragment(self, fragment_id: str) -> bool: ...
    async def insert_trace(self, trace: RoutingDecisionTrace) -> None: ...
    async def query_traces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        umo: str | None = None,
        degraded_only: bool = False,
    ) -> list[dict[str, Any]]: ...
    async def get_stats_summary(self, since_ts: float) -> dict[str, Any]: ...


@runtime_checkable
class QueryBuilderProtocol(Protocol):
    """Implemented by Agent B: `semantic_router.retrieval.query_builder.QueryBuilder()`."""

    def build(
        self,
        *,
        prompt: str,
        contexts: Sequence[Mapping[str, Any]],
        has_images: bool = False,
        has_audios: bool = False,
        file_exts: Sequence[str] = (),
        quoted_text: str = "",
        recent_tool_names: Sequence[str] = (),
        context_user_turns: int = 2,
    ) -> BuiltQuery: ...


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Implemented by Agent B: `semantic_router.retrieval.hybrid.HybridRetriever()`."""

    def rebuild_snapshot(
        self,
        documents: Sequence[ResourceDocument],
        vectors_f32: Mapping[str, bytes] | None,
        dim: int | None,
    ) -> None: ...
    def retrieve(
        self,
        *,
        query_text: str,
        query_vector: Sequence[float] | None,
        allowed_ids: set[str],
        settings: RouterSettings,
    ) -> tuple[list[CandidateTrace], list[str]]:
        """Return (ranked_candidates_up_to_rerank_cap, degraded_flags)."""
        ...


@runtime_checkable
class RerankerProtocol(Protocol):
    """Implemented by Agent B: `semantic_router.rerank.reranker.SemanticReranker()`."""

    async def rerank_and_partition(
        self,
        *,
        rerank_query: str,
        candidates: Sequence[CandidateTrace],
        documents_by_id: Mapping[str, ResourceDocument],
        backend: RerankBackendProtocol | None,
        settings: RouterSettings,
    ) -> tuple[RerankSelection, list[str]]:
        """Return (selection_partition, degraded_flags)."""
        ...


@runtime_checkable
class TraceRecorderProtocol(Protocol):
    """Implemented by Agent B: `semantic_router.observability.recorder.TraceRecorder(store, max_traces=2000)`."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def submit(self, trace: RoutingDecisionTrace) -> None: ...


@runtime_checkable
class RouterFacadeProtocol(Protocol):
    """Implemented by Agent A (`SemanticRouterEngine`), called by Agent B's WebUI handlers."""

    def get_overview_payload(self) -> dict[str, Any]: ...
    def list_indexed_resources(self) -> list[ResourceDocument]: ...
    async def update_resource_override(
        self, resource_id: str, enrichment: ManualEnrichment
    ) -> ResourceDocument | None: ...
    async def trigger_reindex(self, force_full: bool = False) -> dict[str, Any]: ...
    def get_settings_dict(self) -> dict[str, Any]: ...
    async def save_settings_dict(self, updates: Mapping[str, Any]) -> dict[str, Any]: ...
    async def list_prompts(self) -> list[PromptFragment]: ...
    async def save_prompt(self, fragment: PromptFragment) -> PromptFragment: ...
    async def remove_prompt(self, fragment_id: str) -> bool: ...
    async def dry_run_playground(
        self,
        *,
        prompt: str,
        contexts: Sequence[Mapping[str, Any]] = (),
        umo: str = "playground:session",
    ) -> dict[str, Any]: ...
    async def query_recent_traces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        umo: str | None = None,
        degraded_only: bool = False,
    ) -> list[dict[str, Any]]: ...
    async def calibrate_thresholds(
        self, benchmark_rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]: ...
