import asyncio
import json
import struct
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import PurePath
from time import monotonic, time
from types import SimpleNamespace
from weakref import WeakValueDictionary

from astrbot.api import ToolSet, logger
from astrbot.core.message.components import File, Reply
from astrbot.core.skills.skill_manager import SkillManager, build_skills_prompt

from .api import registration_revision, registrations
from .constants import BASELINE_KEY, META_ID, META_NAME, PLUGIN_NAME, TURN_KEY
from .contracts import (
    CandidateTrace,
    DecisionMode,
    MetaToolMode,
    ResourceKind,
    ResourcePolicy,
    RouterMode,
    RoutingDecisionTrace,
    TurnAllowedPool,
)
from .contracts import (
    SelectionReason as Reason,
)
from .decision.enhancer import DecisionEnhancer
from .discovery.extractor import (
    discover,
    estimate,
    estimate_tool_tokens,
    skill_document,
    snapshot,
    tool_document,
)
from .discovery.sidecar import read_sidecars
from .meta_tool.search_tools import SearchToolsMetaTool, build_search_tools_description
from .policy.dependency import DependencyGraph
from .policy.selector import Selector
from .policy.session_sticky import (
    SessionStickyStore,
    chronological_history_tool_names,
    history_tool_names,
)
from .prompt_router.rewriter import SKILLS_BLOCK, PromptRewriter, append_text
from .providers.circuit_breaker import ProviderUnavailable
from .providers.native_adapters import DecisionAdapter, EmbeddingAdapter, RerankAdapter
from .retrieval.tokenizer import tokenize_query


_SKILL_CACHE_TTL = 30.0


@dataclass(slots=True)
class TurnState:
    request: object
    pool: object
    settings: object
    documents: dict
    prompt: object
    query: object
    trace: RoutingDecisionTrace
    turn_number: int
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    resident_resource_ids: set[str] = field(default_factory=set)


class SemanticRouterEngine:
    def __init__(
        self, context, settings, store, query_builder, retriever, reranker, recorder
    ):
        self.context = context
        self.settings = settings
        self.store = store
        self.query_builder = query_builder
        self.retriever = retriever
        self.reranker = reranker
        self.recorder = recorder
        self.embedding = EmbeddingAdapter(context, settings)
        self.rerank = RerankAdapter(context, settings)
        self.decision = DecisionAdapter(context, settings)
        self.backends = {
            "embedding": self.embedding,
            "rerank": self.rerank,
            "decision": self.decision,
        }
        self.documents = {}
        self.enrichments = {}
        self.skills = []
        self.fragments = {}
        self.profile = ""
        self.generation = 0
        self.registration_revision = -1
        self.query_cache = OrderedDict()
        self._skill_cache: dict[tuple[str, str], tuple[float, tuple]] = {}
        self._skill_cache_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            WeakValueDictionary()
        )
        self.selector = Selector()
        self.sticky = SessionStickyStore()
        self.rewriter = PromptRewriter()
        self.enhancer = DecisionEnhancer()
        self.meta = SearchToolsMetaTool(self)
        self.index_building = False
        self.index_lock = asyncio.Lock()
        self.admin_lock = asyncio.Lock()
        self.stats = {}
        self.warned_conflict = False

    async def start(self):
        await self.store.initialize()
        await self.recorder.start()
        self.conflict_warnings()

    async def close(self):
        self.invalidate_skill_cache()
        try:
            await self.recorder.stop()
        finally:
            await self.store.close()

    def conflict_warnings(self):
        star = self.context.get_registered_star("astrbot_plugin_decision")
        conflict = bool(
            star
            and star.activated
            and (star.config or {}).get("tools_subagents_decision_enabled", True)
        )
        message = "请关闭 astrbot_plugin_decision 的 tools_subagents_decision_enabled，避免重复筛选工具。"
        if conflict and not self.warned_conflict:
            logger.warning(message)
        self.warned_conflict = conflict
        return [message] if conflict else []

    def get_overview_payload(self):
        conflicts = self.conflict_warnings()
        return {
            "router_mode": self.settings.router().router_mode.value,
            "resource_count": len(self.documents),
            "resource_counts": {
                kind.value: sum(d.kind == kind for d in self.documents.values())
                for kind in ResourceKind
            },
            "providers": {
                kind: backend.status() for kind, backend in self.backends.items()
            },
            "embedding_profile": self.profile,
            **self.stats,
            "stats": self.stats,
            "conflict_warnings": conflicts,
            "decision_conflict": bool(conflicts),
            "tokens_saved": self.stats.get("total_tokens_saved", 0),
        }

    def needs_reindex(self):
        return registration_revision() != self.registration_revision or (
            bool(key := self.embedding.profile_key) and key != self.profile
        )

    async def refresh_stats(self):
        self.stats = await self.store.get_stats_summary(time() - 86400)

    def list_indexed_resources(self):
        pins = set(self.settings.router().always_keep_resources)
        return [
            replace(
                doc,
                enrichment=replace(doc.enrichment, policy=ResourcePolicy.ALWAYS_KEEP),
            )
            if doc.enrichment.policy == ResourcePolicy.AUTO
            and {doc.resource_id, doc.name} & pins
            else doc
            for doc in self.documents.values()
        ]

    async def trigger_reindex(self, force_full=False):
        self.invalidate_skill_cache()
        async with self.index_lock:
            tools, skills = await asyncio.to_thread(discover, self.context)
            side, fragments = await asyncio.to_thread(
                read_sidecars,
                list(self.context.get_all_stars()),
                logger.warning,
            )
            revision, api_fragments, api_enrichments = registrations()
            enrichments = {
                **side,
                **api_enrichments,
                **await self.store.get_all_overrides(),
            }
            stored = {
                f.fragment_id: f for f in await self.store.list_prompt_fragments()
            }
            fragments.update(api_fragments)
            fragments.update(stored)

            def build(profile):
                items = [tool_document(tool, enrichments, profile) for tool in tools]
                items.extend(
                    skill_document(skill, enrichments, profile) for skill in skills
                )
                return {item.resource_id: item for item in items}

            vectors, dim, profile, updated = {}, None, "", 0
            degraded = []
            docs = build("")
            for key, size, _, _ in self.embedding.profiles():
                candidates = build(key)
                cached = (
                    {} if force_full else await self.store.load_cached_embeddings(key)
                )
                valid = {
                    rid: blob
                    for rid, (hash_value, blob) in cached.items()
                    if rid in candidates
                    and hash_value == candidates[rid].content_hash
                    and len(blob) == size * 4
                }
                pending = [doc for rid, doc in candidates.items() if rid not in valid]
                if pending:
                    try:
                        rows = await self.embedding.embed_documents(
                            [doc.embedding_text for doc in pending],
                            profile=key,
                        )
                    except ProviderUnavailable:
                        degraded.append("embedding_index_failed")
                        continue
                    fresh = [
                        (doc, struct.pack(f"<{size}f", *row))
                        for doc, row in zip(pending, rows, strict=True)
                    ]
                    await self.store.upsert_embeddings(key, fresh)
                    valid.update((doc.resource_id, blob) for doc, blob in fresh)
                await self.store.prune_stale_embeddings(key, set(candidates))
                docs, vectors, dim, profile, updated = (
                    candidates,
                    valid,
                    size,
                    key,
                    len(pending),
                )
                break
            if not profile:
                degraded.append("embedding_index_unavailable")
            # The retriever swaps its complete snapshot by reference. Use only
            # lexical retrieval until the corresponding profile is published.
            self.index_building = True
            build_task = asyncio.create_task(
                asyncio.to_thread(
                    self.retriever.rebuild_snapshot,
                    list(docs.values()),
                    vectors or None,
                    dim,
                )
            )
            try:
                try:
                    await asyncio.shield(build_task)
                except asyncio.CancelledError:
                    await build_task
                    raise
                finally:
                    if (
                        build_task.done()
                        and not build_task.cancelled()
                        and build_task.exception() is None
                    ):
                        self.documents, self.skills, self.fragments = (
                            docs,
                            skills,
                            fragments,
                        )
                        self.enrichments, self.registration_revision = (
                            enrichments,
                            revision,
                        )
                        self.profile = profile
                        self.generation += 1
                        self.query_cache.clear()
            finally:
                self.index_building = False
            return {
                "resource_count": len(docs),
                "embedded": updated,
                "embedding_profile": profile,
                "degraded_stages": list(dict.fromkeys(degraded)),
            }

    async def update_resource_override(self, resource_id, enrichment):
        async with self.admin_lock:
            doc = self.documents.get(resource_id)
            if doc is None:
                return None
            pins = [
                p
                for p in self.settings.router().always_keep_resources
                if p not in (resource_id, doc.name)
            ]
            if enrichment.policy == ResourcePolicy.ALWAYS_KEEP:
                pins.append(resource_id)
            await self.store.upsert_override(resource_id, enrichment)
            self.enrichments = {**self.enrichments, resource_id: enrichment}
            self.documents = {
                **self.documents,
                resource_id: replace(doc, enrichment=enrichment),
            }
            self.settings.save({"always_keep_resources": pins})
            await self.trigger_reindex()
            return self.documents.get(resource_id)

    def get_settings_dict(self):
        return self.settings.values()

    async def save_settings_dict(self, updates):
        async with self.admin_lock:
            if "always_keep_resources" in updates:
                old_pins = set(self.settings.router().always_keep_resources)
                values = self.settings.save(updates)
                pins = set(values["always_keep_resources"])
                overrides = await self.store.get_all_overrides()
                for rid, doc in self.documents.items():
                    keys = {rid, doc.name}
                    enrichment = doc.enrichment
                    if (
                        keys & pins
                        and not keys & old_pins
                        and enrichment.policy != ResourcePolicy.BLACKLIST
                    ):
                        updated = replace(enrichment, policy=ResourcePolicy.ALWAYS_KEEP)
                    elif (
                        keys & old_pins
                        and not keys & pins
                        and enrichment.policy == ResourcePolicy.ALWAYS_KEEP
                    ):
                        updated = replace(enrichment, policy=ResourcePolicy.AUTO)
                    else:
                        continue
                    if rid not in overrides or overrides[rid] != updated:
                        await self.store.upsert_override(rid, updated)
                await self.trigger_reindex()
            else:
                values = self.settings.save(updates)
                if any("embedding_provider_id" in key for key in updates):
                    await self.trigger_reindex()
            return values

    async def list_prompts(self):
        return sorted(self.fragments.values(), key=lambda f: f.fragment_id)

    async def save_prompt(self, fragment):
        fragment = replace(fragment, updated_at=time())
        async with self.index_lock:
            await self.store.upsert_prompt_fragment(fragment)
            self.fragments = {**self.fragments, fragment.fragment_id: fragment}
        return fragment

    async def remove_prompt(self, fragment_id):
        async with self.index_lock:
            removed = await self.store.delete_prompt_fragment(fragment_id)
            if removed:
                self.fragments = {
                    key: f for key, f in self.fragments.items() if key != fragment_id
                }
        return removed

    async def query_recent_traces(
        self, *, limit=50, offset=0, umo=None, degraded_only=False
    ):
        return await self.store.query_traces(
            limit=limit, offset=offset, umo=umo, degraded_only=degraded_only
        )

    def note_tool(self, event, tool):
        state = event.get_extra(TURN_KEY)
        if state is None:
            return
        rid = state.pool.tool_name_to_resource_id.get(tool.name)
        if rid is None or (
            state.settings.router_mode == RouterMode.ON_DEMAND
            and rid in state.resident_resource_ids
        ):
            return
        key = state.pool.umo, state.pool.conversation_id
        self.sticky.note(key, state.turn_number, tool.name)

    @staticmethod
    def eligible(event, settings):
        names = getattr(event, "plugins_name", None)
        return (
            settings.router_mode != RouterMode.BYPASS
            and not event.get_extra("handlers_parsed_params")
            and (names is None or PLUGIN_NAME in names)
            and (
                (event.unified_msg_origin in settings.scope_umos)
                != settings.scope_is_blacklist
                if settings.scope_umos or not settings.scope_is_blacklist
                else True
            )
        )

    def build_query(self, event, req, names):
        segments = event.get_messages() if hasattr(event, "get_messages") else ()
        files = [
            PurePath(segment.name or "").suffix
            for segment in segments
            if isinstance(segment, File)
        ]
        quoted = " ".join(
            segment.message_str or ""
            for segment in segments
            if isinstance(segment, Reply)
        )
        return self.query_builder.build(
            prompt=req.prompt or "",
            contexts=req.contexts or [],
            has_images=bool(req.image_urls),
            has_audios=bool(req.audio_urls),
            file_exts=[ext.lstrip(".") for ext in files if ext],
            quoted_text=quoted,
            recent_tool_names=names,
            context_user_turns=self.settings.values()["context_user_turns"],
        )

    async def recall(self, query, allowed, settings, docs, trace, persona):
        if not allowed:
            return {}, 0.0, []
        started = monotonic()
        vector = None
        profile, generation = self.profile, self.generation
        if profile and query.retrieval_text:
            cache_key = (profile, " ".join(query.retrieval_text.split()))
            cached = self.query_cache.get(cache_key)
            if cached and monotonic() - cached[0] <= 300:
                vector = cached[1]
                self.query_cache.move_to_end(cache_key)
            else:
                try:
                    vector = await self.embedding.embed_query(
                        query.retrieval_text, profile=profile
                    )
                except ProviderUnavailable:
                    pass
                if vector is not None and generation == self.generation:
                    self.query_cache[cache_key] = monotonic(), vector
                    self.query_cache.move_to_end(cache_key)
                    if len(self.query_cache) > 128:
                        self.query_cache.popitem(last=False)
        if generation != self.generation or self.index_building:
            vector = None
        if vector is None:
            trace.degraded_stages.append("embedding_unavailable")
            settings = replace(settings, bm25_top_k=settings.rerank_max_candidates)
        trace.latency_ms["embedding"] = (monotonic() - started) * 1000
        started = monotonic()
        candidates, flags = self.retriever.retrieve(
            query_text=query.retrieval_text,
            query_vector=vector,
            allowed_ids=allowed & docs.keys(),
            settings=settings,
        )
        candidates = [
            candidate
            for candidate in candidates
            if candidate.resource_id in allowed and candidate.resource_id in docs
        ]
        trace.degraded_stages.extend(flags)
        trace.latency_ms["retrieval"] = (monotonic() - started) * 1000
        started = monotonic()
        selection, flags = await self.reranker.rerank_and_partition(
            rerank_query=query.rerank_text,
            candidates=candidates,
            documents_by_id=docs,
            backend=self.rerank,
            settings=settings,
        )
        trace.degraded_stages.extend(flags)
        trace.latency_ms["rerank"] = (monotonic() - started) * 1000
        started = monotonic()
        chosen, flags = await self.enhancer.apply(
            selection, query, persona, docs, self.decision, settings
        )
        trace.degraded_stages.extend(flags)
        trace.latency_ms["decision"] = (monotonic() - started) * 1000
        return (
            dict(list(chosen.items())[: settings.final_top_k]),
            selection.top_score,
            selection.candidates,
        )

    def turn_documents(self, pool):
        docs = dict(self.documents)
        for rid, tool in pool.tools_by_resource_id.items():
            if rid not in docs:
                docs[rid] = tool_document(tool, self.enrichments, self.profile)
        for rid, skill in pool.skills_by_resource_id.items():
            if rid not in docs:
                docs[rid] = skill_document(skill, self.enrichments, self.profile)
        return docs

    def invalidate_skill_cache(self):
        # In-flight scans keep their old cache reference and cannot refill this one.
        self._skill_cache = {}

    async def current_skills(self, umo):
        runtime = (
            self.context.get_config(umo)
            .get("provider_settings", {})
            .get("computer_use_runtime", "none")
        )
        workspace = None
        if runtime == "local":
            from astrbot.core.astr_agent_runtime.main_agent.workspace import (
                resolve_workspace_path,
            )

            workspace = await resolve_workspace_path(umo, self.context)
        key = runtime, str(workspace) if workspace else ""
        cached = self._skill_cache.get(key)
        if cached is not None and monotonic() < cached[0]:
            return list(cached[1])

        lock = self._skill_cache_locks.setdefault(key, asyncio.Lock())
        async with lock:
            cache = self._skill_cache
            now = monotonic()
            cached = cache.get(key)
            if cached is not None and now < cached[0]:
                return list(cached[1])
            for expired_key in [k for k, (expiry, _) in cache.items() if expiry <= now]:
                del cache[expired_key]

            manager = SkillManager()
            skills = tuple(
                await asyncio.to_thread(
                    manager.list_skills, active_only=True, runtime=runtime
                )
            )
            if runtime == "local":
                workspace_skills = await asyncio.to_thread(
                    manager.list_workspace_skills, workspace
                )
                skills += tuple(workspace_skills)
            cache[key] = monotonic() + _SKILL_CACHE_TTL, skills
            return list(skills)

    async def route(self, event, req):
        event.set_extra(TURN_KEY, None)
        settings = self.settings.router()
        if not self.eligible(event, settings):
            return None
        started = monotonic()
        original_prompt = req.system_prompt
        baseline = event.get_extra(BASELINE_KEY) or original_prompt or ""
        # Capture the exact authorized request before the first background await.
        # The snapshot only reads the tool sequence, so it needs no new ToolSet.
        entry = SimpleNamespace(
            func_tool=SimpleNamespace(
                tools=tuple(getattr(req.func_tool, "tools", ()) or ())
            ),
            system_prompt=original_prompt,
            conversation=req.conversation,
            session_id=req.session_id,
        )
        try:
            skill_list = (
                await self.current_skills(event.unified_msg_origin)
                if SKILLS_BLOCK.search(original_prompt or "")
                else []
            )
        except Exception as exc:
            logger.warning(
                f"Semantic Router: skill discovery failed ({type(exc).__name__})"
            )
            skill_list = self.skills
        pool = snapshot(
            event,
            entry,
            skill_list,
            baseline,
            known_tokens={
                rid: doc.estimated_schema_tokens for rid, doc in self.documents.items()
            },
        )
        if pool.tools_by_resource_id and not req.session_id and not req.conversation:
            # Host-created requests carry a conversation. Ad-hoc requests use
            # their own turn ID when they supply no conversation identity.
            pool.conversation_id = pool.request_id
        docs = self.turn_documents(pool)
        key = pool.umo, pool.conversation_id
        allowed = self.selector.allowed(pool, docs)
        on_demand = settings.router_mode == RouterMode.ON_DEMAND
        resident = {}
        if on_demand:
            resident = self.selector.select_resident(pool, docs, settings)
            eligible_names = {
                name
                for name, rid in pool.tool_name_to_resource_id.items()
                if rid in allowed and rid not in resident
            }
            # Stale permissions and newly pinned tools must not spend sticky slots.
            self.sticky.retain(key, eligible_names)
            turn = self.sticky.begin(
                key,
                settings.on_demand_sticky_turns,
                max_keep=settings.on_demand_sticky_max_keep,
            )
        else:
            turn = self.sticky.begin(key, settings.sticky_turns)
            names = list(
                dict.fromkeys(
                    self.sticky.recent(key)
                    + history_tool_names(req.contexts or [], settings.sticky_turns)
                )
            )
            pool.sticky_resource_ids = set(
                [
                    pool.tool_name_to_resource_id[name]
                    for name in names
                    if name in pool.tool_name_to_resource_id
                    and pool.tool_name_to_resource_id[name] in allowed
                ][: settings.sticky_max_keep]
            )
        trace = RoutingDecisionTrace(
            pool.request_id,
            time(),
            *key,
            settings.router_mode.value,
            (req.prompt or "")[:600],
            "",
            initial_tool_count=len(pool.tools_by_resource_id),
            tokens_before=pool.initial_estimated_tokens,
        )
        plan = self.rewriter.parse(original_prompt or "", self.fragments.values())
        state = TurnState(
            req,
            pool,
            settings,
            docs,
            plan,
            None,
            trace,
            turn,
            resident_resource_ids=set(resident),
        )
        try:
            if on_demand:
                reasons = self._apply_on_demand(
                    state, resident, eligible_names, allowed
                )
            else:
                if not self.generation and allowed:
                    raise RuntimeError("resource index initializing")
                query = state.query = self.build_query(event, req, names)
                trace.query_primary, trace.query_retrieval = (
                    query.primary,
                    query.retrieval_text,
                )
                ranked, score, candidates = await self.recall(
                    query, allowed, settings, docs, trace, baseline
                )
                reasons = self.selector.select(pool, docs, settings, ranked)
                add_meta = settings.meta_tool_mode == MetaToolMode.ALWAYS or (
                    settings.meta_tool_mode == MetaToolMode.CONDITIONAL
                    and score >= settings.meta_wake_floor
                    and bool(allowed - reasons.keys())
                )
                self.apply(
                    req,
                    plan,
                    pool,
                    docs,
                    settings,
                    reasons,
                    add_meta,
                    trace,
                    candidates,
                )
        except Exception as exc:
            logger.warning(f"Semantic Router: route failed ({type(exc).__name__})")
            trace.degraded_stages.append("internal_error")
            reasons = self.selector.select(pool, docs, settings, {}, fallback=True)
            if (
                settings.ultimate_fallback_strategy == "keep_all"
                and allowed == pool.allowed_resource_ids
            ):
                reasons = dict.fromkeys(allowed, Reason.FALLBACK_RETAINED)
                trace.selected_tool_count = trace.initial_tool_count
                trace.tokens_after = trace.tokens_before
                self.annotate(trace, [], reasons, pool, docs)
            elif on_demand:
                layer2 = [
                    tool
                    for rid, tool in pool.tools_by_resource_id.items()
                    if rid in reasons and rid not in resident
                ]
                self._install_on_demand(state, resident, allowed, reasons, layer2)
            else:
                self.apply(
                    req,
                    plan,
                    pool,
                    docs,
                    settings,
                    reasons,
                    settings.ultimate_fallback_strategy == "minimal_safe"
                    and settings.meta_tool_mode == MetaToolMode.ALWAYS,
                    trace,
                    [],
                )
        pool.loaded_resource_ids.update(reasons)
        trace.latency_ms["total"] = (monotonic() - started) * 1000
        trace.degraded_stages = list(dict.fromkeys(trace.degraded_stages))
        event.set_extra(TURN_KEY, state)
        self.submit_trace(trace)
        return trace

    def _apply_on_demand(self, state, resident, eligible_names, allowed):
        pool, docs, settings = state.pool, state.documents, state.settings
        key = pool.umo, pool.conversation_id
        limit = settings.on_demand_sticky_max_keep
        ordered_names = self.sticky.ordered(key)
        if not ordered_names and state.request.contexts:
            history = chronological_history_tool_names(
                state.request.contexts, settings.on_demand_sticky_turns
            )
            ordered_names = [name for name in history if name in eligible_names][
                -limit:
            ]
            self.sticky.note_many(key, state.turn_number, ordered_names)
        by_name = pool.tool_name_to_resource_id
        sticky_ids = list(
            dict.fromkeys(
                by_name[name] for name in ordered_names if name in eligible_names
            )
        )[:limit]
        pool.sticky_resource_ids.update(sticky_ids)
        reasons = {**resident, **dict.fromkeys(sticky_ids, Reason.STICKY_SESSION)}

        tools = pool.tools_by_resource_id
        closed = DependencyGraph().expand(reasons, pool, docs, allowed, max_depth=None)
        dependencies = closed - reasons.keys()
        reasons.update(dict.fromkeys(dependencies, Reason.DEPENDENCY_COMPLETED))
        extra_tools = sorted(
            (tools[rid] for rid in dependencies & tools.keys()),
            key=lambda tool: tool.name,
        )
        layer2 = [tools[rid] for rid in sticky_ids] + extra_tools
        self._install_on_demand(state, resident, allowed, reasons, layer2)
        self.sticky.note_many(
            key, state.turn_number, (tool.name for tool in extra_tools)
        )
        return reasons

    def _install_on_demand(self, state, resident, allowed, reasons, layer2):
        pool, docs = state.pool, state.documents
        tools = pool.tools_by_resource_id
        layer1 = [tools[rid] for rid in resident if rid in tools]
        if (
            state.settings.meta_tool_mode != MetaToolMode.DISABLED
            and META_NAME not in pool.tool_name_to_resource_id
        ):
            description = build_search_tools_description(allowed, resident, docs)
            layer1.append(SearchToolsMetaTool(self, description))
            reasons[META_ID] = Reason.META_TOOL
        layer1.sort(key=lambda tool: tool.name)

        selection = layer1 + layer2
        output = state.prompt.render(pool.skills_by_resource_id, set(resident), docs)
        self._record_selection(state.trace, [], reasons, pool, docs, selection, output)
        state.request.func_tool = ToolSet(selection)
        state.request.system_prompt = output

    def apply(
        self, req, plan, pool, docs, settings, reasons, add_meta, trace, candidates
    ):
        chosen = set(reasons)
        tools = [
            tool for rid, tool in pool.tools_by_resource_id.items() if rid in chosen
        ]
        if add_meta and META_NAME not in pool.tool_name_to_resource_id:
            tools.append(self.meta)
            reasons[META_ID] = Reason.META_TOOL
        output = plan.render(pool.skills_by_resource_id, chosen, docs)
        self._record_selection(trace, candidates, reasons, pool, docs, tools, output)
        if settings.router_mode == RouterMode.ACTIVE:
            req.func_tool = ToolSet(sorted(tools, key=lambda tool: tool.name))
            req.system_prompt = output

    def _record_selection(self, trace, candidates, reasons, pool, docs, tools, output):
        trace.selected_tool_count = len(tools)
        trace.tokens_after = estimate(output)
        for tool in tools:
            rid = pool.tool_name_to_resource_id.get(tool.name)
            doc = docs.get(rid)
            if doc is None:
                trace.tokens_after += estimate_tool_tokens(tool)
            else:
                trace.tokens_after += doc.estimated_schema_tokens
        self.annotate(trace, candidates, reasons, pool, docs)

    def annotate(self, trace, candidates, reasons, pool, docs):
        by_id = {
            item.resource_id: item
            for item in candidates
            if item.resource_id in pool.allowed_resource_ids
        }
        for rid in sorted(pool.allowed_resource_ids | reasons.keys()):
            doc = docs.get(rid)
            item = by_id.get(rid)
            if item is None:
                item = CandidateTrace(
                    rid,
                    doc.name if doc else META_NAME,
                    doc.kind if doc else ResourceKind.TOOL,
                    doc.origin if doc else PLUGIN_NAME,
                )
                by_id[rid] = item
            item.selected = rid in reasons
            if item.selected:
                item.reason = reasons[rid]
            elif doc and doc.enrichment.policy == ResourcePolicy.BLACKLIST:
                item.reason = Reason.BLACKLISTED
            elif item.reason in (
                Reason.HIGH_CONFIDENCE,
                Reason.GRAY_ZONE_RECALL,
                Reason.DECISION_APPROVED,
            ):
                item.reason = Reason.TOP_K_TRUNCATED
        trace.candidates = list(by_id.values())

    def submit_trace(self, trace):
        try:
            self.recorder.submit(deepcopy(trace))
        except Exception as exc:
            logger.warning(f"Semantic Router: trace unavailable ({type(exc).__name__})")

    @staticmethod
    def _lexical_matches(terms, fields):
        fields = [field.casefold() for field in fields]
        return sum(any(term in field for field in fields) for term in terms)

    async def _progressive_recall(
        self, built, remaining, settings, docs, probe, persona
    ):
        top_k = settings.progressive_top_k
        if settings.router_mode == RouterMode.ON_DEMAND:
            top_k = min(top_k, settings.on_demand_sticky_max_keep)
        if not self.generation:
            probe.degraded_stages.append("index_initializing_lexical")
            terms = set(tokenize_query(built.retrieval_text))
            scored = []
            for rid in remaining & docs.keys():
                doc = docs[rid]
                score = (
                    3
                    * self._lexical_matches(terms, [doc.name, *doc.enrichment.aliases])
                    + 2 * self._lexical_matches(terms, doc.enrichment.use_cases)
                    + self._lexical_matches(terms, [doc.description, doc.origin])
                )
                if score > 0:
                    scored.append((score, rid))
            scored.sort(key=lambda item: (-item[0], item[1]))
            return dict.fromkeys(
                (rid for _, rid in scored[:top_k]), Reason.FALLBACK_RETAINED
            )

        progressive_settings = replace(
            settings,
            decision_mode=DecisionMode.OFF,
            final_top_k=top_k,
            low_threshold=min(settings.low_threshold, 0.03),
            gray_keep_threshold=min(settings.gray_keep_threshold, 0.03),
            high_threshold=min(settings.high_threshold, 0.08),
        )
        ranked, _, candidates = await self.recall(
            built, remaining, progressive_settings, docs, probe, persona
        )
        if "rerank_fallback_wrrf" in probe.degraded_stages and not any(
            candidate.dense_score is not None for candidate in candidates
        ):
            terms = set(tokenize_query(built.retrieval_text))
            lexical_ids = []
            for candidate in candidates:
                doc = docs[candidate.resource_id]
                if (candidate.bm25_score or 0) > 0 or self._lexical_matches(
                    terms, [doc.name, doc.description, *doc.enrichment.aliases]
                ):
                    lexical_ids.append(candidate.resource_id)
            ranked = dict.fromkeys(lexical_ids[: len(ranked)], Reason.FALLBACK_RETAINED)
        return ranked

    def _progressive_selection(self, state, docs, ranked):
        pool, settings = state.pool, state.settings
        loaded = pool.loaded_resource_ids
        chosen = self.selector.select(pool, docs, settings, ranked, progressive=True)
        added = chosen.keys() - loaded
        if settings.router_mode != RouterMode.ON_DEMAND:
            return added, False

        tool_ids = pool.tools_by_resource_id.keys()
        used = len((loaded - state.resident_resource_ids) & tool_ids)
        slots = settings.on_demand_sticky_max_keep - used
        if len(added & tool_ids) <= slots:
            return added, False

        # Reserve room for the whole dependency closure so all appended tools
        # can survive the next turn with the same order.
        accepted = {}
        added = set()
        for rid, reason in ranked.items():
            trial = {**accepted, rid: reason}
            chosen = self.selector.select(pool, docs, settings, trial, progressive=True)
            new_ids = chosen.keys() - loaded
            if len(new_ids & tool_ids) <= slots:
                accepted, added = trial, new_ids
        return added, True

    async def progressive_search(self, state, query, attach):
        async with state.lock:
            pool, settings = state.pool, state.settings
            if pool.meta_calls_used >= settings.max_meta_calls_per_turn:
                return "本轮工具发现次数已用完。"
            pool.meta_calls_used += 1
            docs = self.turn_documents(pool)
            allowed = self.selector.allowed(pool, docs)
            remaining = allowed - pool.loaded_resource_ids
            start = monotonic()
            probe = replace(
                state.trace,
                degraded_stages=[],
                latency_ms={},
                candidates=[],
                progressive_calls=[],
            )
            added, text = set(), "没有找到尚未挂载的匹配能力。"
            if remaining:
                try:
                    built = self.query_builder.build(prompt=query, contexts=())
                    ranked = await self._progressive_recall(
                        built,
                        remaining,
                        settings,
                        docs,
                        probe,
                        pool.baseline_system_prompt,
                    )
                    # Recheck policy after awaiting providers and keep the request's original permission ceiling.
                    docs = self.turn_documents(pool)
                    added, capacity_limited = self._progressive_selection(
                        state, docs, ranked
                    )
                    if capacity_limited:
                        text = "剩余粘性名额不足，匹配能力需要和依赖一起挂载。"
                    tools = sorted(
                        (
                            pool.tools_by_resource_id[rid]
                            for rid in added
                            if rid in pool.tools_by_resource_id
                        ),
                        key=lambda t: t.name,
                    )
                    skills = [
                        pool.skills_by_resource_id[rid]
                        for rid in sorted(added & pool.skills_by_resource_id.keys())
                    ]
                    if added:
                        previously = {
                            f.fragment_id
                            for f in state.prompt.matching(
                                pool.loaded_resource_ids, docs
                            )
                        }
                        parts = [
                            f.content
                            for f in state.prompt.matching(
                                added, docs, include_always=False
                            )
                            if f.fragment_id not in previously
                        ]
                        if skills:
                            parts.insert(0, build_skills_prompt(skills))
                        if attach(tools):
                            pool.loaded_resource_ids.update(added)
                            if tools:
                                self.sticky.note_many(
                                    (pool.umo, pool.conversation_id),
                                    state.turn_number,
                                    (tool.name for tool in tools),
                                )
                            text = append_text(
                                "已挂载能力："
                                + ", ".join(docs[rid].name for rid in sorted(added)),
                                parts,
                            )
                        else:
                            added = set()
                            text = "当前请求已结束。"
                except Exception as exc:
                    added = set()
                    probe.degraded_stages.append("progressive_error")
                    logger.warning(
                        f"Semantic Router: search_tools failed ({type(exc).__name__})"
                    )
            state.trace.progressive_calls.append(
                {
                    "query": query,
                    "selected_resource_ids": sorted(added),
                    "reason": Reason.PROGRESSIVE_LOADED.value,
                    "latency_ms": (monotonic() - start) * 1000,
                    "degraded_stages": probe.degraded_stages,
                }
            )
            self.submit_trace(state.trace)
            return text

    async def dry_run_playground(
        self, *, prompt, contexts=(), umo="playground:session"
    ):
        settings = replace(self.settings.router(), router_mode=RouterMode.SHADOW)
        docs = self.documents
        query = self.query_builder.build(prompt=prompt, contexts=contexts)
        active = {rid: doc for rid, doc in docs.items() if doc.active_globally}
        tools = {
            rid: doc for rid, doc in active.items() if doc.kind != ResourceKind.SKILL
        }
        skills = {
            rid: doc for rid, doc in active.items() if doc.kind == ResourceKind.SKILL
        }
        pool = TurnAllowedPool(
            umo,
            "",
            "playground",
            set(active),
            tools,
            {doc.name: rid for rid, doc in tools.items()},
            skills,
            initial_estimated_tokens=estimate(prompt)
            + sum(d.estimated_schema_tokens for d in active.values()),
        )
        trace = RoutingDecisionTrace(
            "playground",
            time(),
            umo,
            "",
            "shadow",
            query.primary,
            query.retrieval_text,
            tokens_before=pool.initial_estimated_tokens,
            initial_tool_count=sum(
                d.kind != ResourceKind.SKILL
                for rid, d in docs.items()
                if rid in pool.allowed_resource_ids
            ),
        )
        allowed = self.selector.allowed(pool, docs)
        ranked, score, candidates = await self.recall(
            query, allowed, settings, docs, trace, ""
        )
        reasons = self.selector.select(pool, docs, settings, ranked)
        trace.selected_tool_count = sum(
            docs[rid].kind != ResourceKind.SKILL for rid in reasons
        )
        trace.tokens_after = estimate(prompt) + sum(
            docs[rid].estimated_schema_tokens for rid in reasons
        )
        if settings.meta_tool_mode == MetaToolMode.ALWAYS or (
            settings.meta_tool_mode == MetaToolMode.CONDITIONAL
            and score >= settings.meta_wake_floor
            and bool(allowed - reasons.keys())
        ):
            reasons[META_ID] = Reason.META_TOOL
            trace.selected_tool_count += 1
            trace.tokens_after += estimate(
                str(self.meta.parameters) + self.meta.description + self.meta.name
            )
        self.annotate(trace, candidates, reasons, pool, docs)
        return {
            **asdict(trace),
            "selected_resource_ids": sorted(reasons),
            "top_score": score,
        }

    async def calibrate_thresholds(self, benchmark_rows):
        from .observability.calibrator import calibrate_from_dataset

        rows = []
        for row in benchmark_rows:
            if "candidate_scores" not in row:
                result = await self.dry_run_playground(
                    prompt=row.get("prompt", ""),
                    contexts=row.get("contexts", ()),
                )
                row = {
                    **row,
                    "candidate_scores": [
                        candidate
                        for candidate in result["candidates"]
                        if candidate["rerank_score"] is not None
                    ],
                }
            rows.append(row)
        settings = self.settings.router()
        return await asyncio.to_thread(
            calibrate_from_dataset,
            rows,
            gray_keep_threshold=settings.gray_keep_threshold,
            final_top_k=settings.final_top_k,
        )
