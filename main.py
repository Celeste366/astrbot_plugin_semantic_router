import asyncio
import json
from time import monotonic
from weakref import ref

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, StarTools
from astrbot.core.provider.entities import ProviderRequest

from .semantic_router.config import SettingsStore
from .semantic_router.constants import BASELINE_KEY, PLUGIN_NAME
from .semantic_router.engine import SemanticRouterEngine
from .semantic_router.providers.native_adapters import refresh_schema


class SemanticRouterPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.engine = None
        self._index_task = None
        self._refresh_stats_task = None
        self._closed = False
        self._provider_hook = None

    async def initialize(self):
        from .semantic_router.observability.recorder import TraceRecorder
        from .semantic_router.rerank.reranker import SemanticReranker
        from .semantic_router.retrieval.hybrid import HybridRetriever
        from .semantic_router.retrieval.query_builder import QueryBuilder
        from .semantic_router.storage.db import SQLiteStore
        from .semantic_router.webui.routes import register_webui_routes

        data = StarTools.get_data_dir(PLUGIN_NAME)
        store = SQLiteStore(data / "router.db")
        settings = SettingsStore(self.config, data / "detail_settings.json")
        self.engine = SemanticRouterEngine(
            self.context,
            settings,
            store,
            QueryBuilder(),
            HybridRetriever(),
            SemanticReranker(),
            TraceRecorder(store, max_traces=2000),
        )
        try:
            await self.engine.start()
            refresh_schema(self.config, self.engine.backends)
            register_webui_routes(self.context, PLUGIN_NAME, self.engine)
        except BaseException:
            await self.engine.close()
            self.engine = None
            raise

        plugin_ref = ref(self)

        def provider_changed(provider_id, provider_type, umo):
            plugin = plugin_ref()
            if plugin is not None and not plugin._closed:
                refresh_schema(plugin.config, plugin.engine.backends)
                plugin.schedule_reindex()

        self._provider_hook = provider_changed
        self.context.provider_manager.register_provider_change_hook(provider_changed)
        self._refresh_stats_task = asyncio.create_task(self.refresh_stats())
        self.schedule_reindex()

    def schedule_reindex(self, *, debounce=True):
        if self._closed or self.engine is None:
            return
        task = self._index_task
        if task is not None and not task.done():
            if not debounce:
                return
            task.cancel()
        self._index_task = asyncio.create_task(
            self.reindex_after_delay(task, 2 if debounce else 0)
        )

    async def reindex_after_delay(self, previous, delay):
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        await asyncio.sleep(delay)
        try:
            await self.engine.trigger_reindex()
        except Exception as exc:
            logger.warning(f"Semantic Router: reindex failed ({type(exc).__name__})")

    async def refresh_stats(self):
        while True:
            try:
                await self.engine.refresh_stats()
            except Exception as exc:
                logger.warning(
                    f"Semantic Router: stats unavailable ({type(exc).__name__})"
                )
            await asyncio.sleep(30)

    async def terminate(self):
        self._closed = True
        # v4.29.4 has registration but no public unsubscribe.
        manager = self.context.provider_manager
        hooks = getattr(manager, "_provider_change_hooks", ())
        if self._provider_hook in hooks:
            hooks.remove(self._provider_hook)
        tasks = [
            task
            for task in (self._index_task, self._refresh_stats_task)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.engine is not None:
            await self.engine.close()

    @filter.on_astrbot_loaded()
    async def astrbot_loaded(self):
        refresh_schema(self.config, self.engine.backends)
        self.schedule_reindex()

    @filter.on_plugin_loaded()
    async def plugin_loaded(self, metadata):
        self.engine.conflict_warnings()
        self.schedule_reindex()

    @filter.on_plugin_unloaded()
    async def plugin_unloaded(self, metadata):
        self.schedule_reindex()

    @filter.on_llm_request(priority=999)
    async def capture_pre_hook_baseline(
        self, event: AstrMessageEvent, req: ProviderRequest
    ):
        event.set_extra(BASELINE_KEY, req.system_prompt or "")
        event.set_extra("_sr_baseline_time", monotonic())

    @filter.on_llm_request(priority=-999)
    async def execute_semantic_routing(
        self, event: AstrMessageEvent, req: ProviderRequest
    ):
        if self.engine is None or self._closed:
            return
        try:
            trace = await self.engine.route(event, req)
            if trace is not None and self.engine.needs_reindex():
                self.schedule_reindex(debounce=False)
        except Exception as exc:
            logger.warning(
                f"Semantic Router: request preparation failed ({type(exc).__name__})"
            )

    @filter.on_using_llm_tool()
    async def remember_tool(self, event: AstrMessageEvent, tool, tool_args):
        if self.engine is not None:
            self.engine.note_tool(event, tool)

    @filter.command_group("srouter")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def srouter(self, event: AstrMessageEvent):
        pass

    @srouter.command("status")
    async def status(self, event: AstrMessageEvent):
        if event.is_admin():
            await self.engine.refresh_stats()
            yield event.plain_result(
                json.dumps(
                    self.engine.get_overview_payload(), ensure_ascii=False, indent=2
                )
            )

    @srouter.command("test")
    async def test_route(self, event: AstrMessageEvent, prompt: str = ""):
        if not event.is_admin():
            return
        # Use the full command tail. The native string argument parser takes one token.
        words = event.message_str.split(maxsplit=2)
        prompt = words[2] if len(words) > 2 else prompt
        if not prompt:
            yield event.plain_result("用法：/srouter test <模拟句子>")
            return
        manager = self.context.conversation_manager
        umo = event.unified_msg_origin
        cid = await manager.get_curr_conversation_id(umo)
        conversation = await manager.get_conversation(umo, cid) if cid else None
        history = getattr(conversation, "history", None)
        if isinstance(history, str):
            try:
                history = json.loads(history)
            except json.JSONDecodeError:
                history = None
        result = await self.engine.dry_run_playground(
            prompt=prompt,
            contexts=history if isinstance(history, list) else [],
            umo=umo,
        )
        lines = [
            f"{c['name']} · {c['rerank_score'] if c['rerank_score'] is not None else '—'} · {c['reason']}"
            for c in result["candidates"]
            if c["selected"]
        ]
        yield event.plain_result("\n".join(lines) if lines else "未命中资源。")

    @srouter.command("reindex")
    async def reindex(self, event: AstrMessageEvent, force: str = ""):
        if event.is_admin():
            result = await self.engine.trigger_reindex(force_full=force == "force")
            yield event.plain_result(json.dumps(result, ensure_ascii=False))

    @srouter.command("mode")
    async def mode(self, event: AstrMessageEvent, mode: str = ""):
        if not event.is_admin():
            return
        if mode not in ("active", "on_demand", "shadow", "bypass"):
            yield event.plain_result(
                "用法：/srouter mode <active|on_demand|shadow|bypass>"
            )
            return
        await self.engine.save_settings_dict({"router_mode": mode})
        yield event.plain_result(f"路由模式已切换为 {mode}。")
