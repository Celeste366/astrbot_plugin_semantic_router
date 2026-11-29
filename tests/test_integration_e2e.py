"""End-to-end routing through real storage, retrieval, reranking and engine."""
import asyncio
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from test_agent_a_core import (
    host, AstrMessageEvent, FunctionTool, MCPTool, ProviderRequest, ToolSet,
    _PermissionGuardedTool,
)


def make_engine(host, tmp_path, tools):
    package = host.engine.__package__
    def module(name):
        return import_module(f"{package}.{name}")
    embedding = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="embed"), get_model=lambda: "test",
        get_dim=lambda: 2,
        get_embeddings=AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts]),
        get_embedding=AsyncMock(return_value=[1.0, 0.0]),
    )
    async def score(query, documents, top_n):
        value = 0.9 if "lookup" in query.lower() else 0.01
        return [SimpleNamespace(index=i, relevance_score=value) for i in range(len(documents))]
    rerank = SimpleNamespace(meta=lambda: SimpleNamespace(id="rank"), rerank=AsyncMock(side_effect=score))
    manager = SimpleNamespace(embedding_provider_insts=[embedding], rerank_provider_insts=[rerank])
    context = SimpleNamespace(
        provider_manager=manager, get_provider_by_id=lambda name: None,
        get_registered_star=lambda name: None, get_all_stars=list,
        get_llm_tool_manager=lambda: SimpleNamespace(func_list=tools, iter_builtin_tools=lambda: []),
        subagent_orchestrator=SimpleNamespace(handoffs=[]),
    )
    # The host's skill registry is an external AstrBot dependency.
    host.engine.discover.__globals__["SkillManager"].return_value.list_skills.return_value = []
    settings = host.schema.SettingsStore({}, tmp_path / "settings.json")
    store = module("storage.db").SQLiteStore(tmp_path / "router.db")
    engine = host.engine.SemanticRouterEngine(
        context, settings, store, module("retrieval.query_builder").QueryBuilder(),
        module("retrieval.hybrid").HybridRetriever(),
        module("rerank.reranker").SemanticReranker(),
        module("observability.recorder").TraceRecorder(store),
    )
    return engine, embedding, rerank


def test_index_survives_restart_without_reembedding(host, tmp_path):
    tools = [FunctionTool("lookup", "lookup documents"), FunctionTool("pinned")]
    async def run():
        first, embedding, _ = make_engine(host, tmp_path, tools)
        await first.start()
        try:
            assert (await first.trigger_reindex())["embedded"] == 2
            assert embedding.get_embeddings.await_count == 1
        finally:
            await first.close()
        second, embedding2, _ = make_engine(host, tmp_path, tools)
        await second.start()
        try:
            assert (await second.trigger_reindex())["embedded"] == 0
            assert embedding2.get_embeddings.await_count == 0
        finally:
            await second.close()
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["full", "skills_like"])
def test_chat_guarded_tool_and_progressive_discovery(host, tmp_path, mode):
    wrapped = _PermissionGuardedTool(MCPTool("lookup", "lookup documents", {"type": "object"}))
    pinned = FunctionTool("pinned", "always available")
    async def run():
        engine, _, _ = make_engine(host, tmp_path, [wrapped, pinned])
        engine.settings.save({"router_mode": "active", "always_keep_resources": ["pinned"]})
        await engine.start()
        try:
            await engine.trigger_reindex()
            event = AstrMessageEvent()
            req = ProviderRequest(ToolSet([wrapped, pinned]), "hello")
            trace = await engine.route(event, req)
            assert not trace.degraded_stages
            assert {t.name for t in req.func_tool.tools} == {"pinned", "search_tools"}
            runner = SimpleNamespace(req=req, tool_schema_mode=mode, _skill_like_raw_tool_set=None)
            raw = req.func_tool
            if mode == "skills_like":
                runner._skill_like_raw_tool_set = raw
                runner._tool_schema_param_set = raw.get_param_only_tool_set()
                req.func_tool = raw.get_light_tool_set()
            host.runners[event.unified_msg_origin] = runner
            result = await engine.meta.call(SimpleNamespace(context=SimpleNamespace(event=event)), query="lookup")
            assert "lookup" in result
            assert wrapped in raw.tools
            with pytest.raises(PermissionError):
                next(t for t in raw.tools if t.name == "lookup").invoke(False)
            if mode == "skills_like":
                assert any(t.name == "lookup" for t in req.func_tool.tools)
                assert any(t.name == "lookup" for t in runner._tool_schema_param_set.tools)
            direct = ProviderRequest(ToolSet([wrapped, pinned]), "lookup")
            await engine.route(AstrMessageEvent("other"), direct)
            assert next(t for t in direct.func_tool.tools if t.name == "lookup") is wrapped
        finally:
            await engine.close()
    asyncio.run(run())


def test_provider_timeouts_open_breakers_and_route_continues(host, tmp_path):
    tool = FunctionTool("lookup", "lookup documents")
    async def run():
        engine, embedding, rerank = make_engine(host, tmp_path, [tool])
        engine.settings.save({"router_mode": "active", "embed_timeout_ms": 1, "rerank_timeout_ms": 1})
        await engine.start()
        try:
            await engine.trigger_reindex()
            async def slow(*args, **kwargs):
                await asyncio.sleep(1)
            embedding.get_embedding.side_effect = slow
            rerank.rerank.side_effect = slow
            for i in range(4):
                req = ProviderRequest(ToolSet([tool]), f"lookup {i}")
                trace = await engine.route(AstrMessageEvent(str(i)), req)
                assert "embedding_unavailable" in trace.degraded_stages
                assert "rerank_fallback_wrrf" in trace.degraded_stages
                assert "internal_error" not in trace.degraded_stages
                assert any(t.name == "search_tools" for t in req.func_tool.tools)
            assert not engine.embedding.breakers["embed"].available
            assert not engine.rerank.breakers["rank"].available
            assert embedding.get_embedding.await_count == 3
            assert rerank.rerank.await_count == 3
        finally:
            await engine.close()
    asyncio.run(run())


def test_calibration_route_uses_real_engine(host, tmp_path):
    import json as _json

    async def run():
        engine, _, _ = make_engine(host, tmp_path, [])
        await engine.start()
        try:
            routes = import_module(f"{host.engine.__package__}.webui.routes")
            handlers = {}
            context = SimpleNamespace(register_web_api=lambda path, handler, methods, desc: handlers.update({path: handler}))
            routes.register_webui_routes(context, "router", engine)
            body = {"rows": [{"is_chat_only": True, "expected_ids": [], "candidate_scores": []}]}
            if getattr(routes, "_ASTRBOT_WEB_AVAILABLE", False):
                from astrbot.api.web import bind_request_context

                async def _json_body(default=None):
                    return body

                req_proxy = SimpleNamespace(query={}, json=_json_body)
                with bind_request_context(req_proxy):
                    raw_resp = await handlers["/router/calibrate"]()
                payload = raw_resp["data"] if isinstance(raw_resp, dict) else _json.loads(raw_resp.body.decode("utf-8"))
            else:
                routes.set_fallback_request(body=body)
                raw_resp = await handlers["/router/calibrate"]()
                payload = raw_resp["data"]
            assert payload["rows"] == 1
            assert set(payload["recommended"]) == {"low_threshold", "high_threshold", "dropoff_ratio"}
        finally:
            await engine.close()
    asyncio.run(run())
