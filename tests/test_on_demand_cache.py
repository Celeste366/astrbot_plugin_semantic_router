"""Cache-prefix and permission invariants for the on-demand routing mode."""

import asyncio
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_agent_a_core import (
    AstrMessageEvent,
    FunctionTool,
    MCPTool,
    ProviderRequest,
    SkillInfo,
    ToolSet,
    _PermissionGuardedTool,
    build_skills_prompt,
)
from test_agent_a_core import (
    host as host,
)
from test_agent_a_core import (
    router as router,
)
from test_integration_e2e import make_engine


def request(tools, prompt="你好", system_prompt="固定人格", **kwargs):
    return ProviderRequest(
        ToolSet(list(tools)), prompt, system_prompt, session_id="conversation", **kwargs
    )


def names(req):
    return [tool.name for tool in req.func_tool.tools]


def meta(req):
    return next(tool for tool in req.func_tool.tools if tool.name == "search_tools")


async def search(req, event, query):
    return await meta(req).call(
        SimpleNamespace(context=SimpleNamespace(event=event)), query=query
    )


def schemas(req):
    return json.dumps(
        [
            (tool.name, tool.description, tool.parameters)
            for tool in req.func_tool.tools
        ],
        ensure_ascii=False,
    ).encode()


def test_on_demand_config_and_command(router, host):
    assert router.settings.router().router_mode == host.contracts.RouterMode.ON_DEMAND
    assert router.settings.router().sticky_turns == 3
    assert router.settings.router().sticky_max_keep == 4
    root = Path(__file__).resolve().parents[1]
    native = json.loads((root / "_conf_schema.json").read_text())
    assert native["router_mode"]["options"] == [
        "on_demand",
        "active",
        "shadow",
        "bypass",
    ]
    assert native["router_mode"]["default"] == "on_demand"

    plugin = import_module(f"{root.name}.main").SemanticRouterPlugin
    event = SimpleNamespace(is_admin=lambda: True, plain_result=lambda text: text)

    async def run():
        to_active = plugin.mode(SimpleNamespace(engine=router), event, "active")
        assert [result async for result in to_active] == ["路由模式已切换为 active。"]
        command = plugin.mode(SimpleNamespace(engine=router), event, "on_demand")
        assert [result async for result in command] == ["路由模式已切换为 on_demand。"]

    asyncio.run(run())
    settings = router.settings.router()
    assert settings.router_mode == host.contracts.RouterMode.ON_DEMAND
    assert settings.on_demand_sticky_turns == 5
    assert settings.on_demand_sticky_max_keep == 8
    assert settings.progressive_top_k == 4
    router.settings.save({"on_demand_sticky_turns": 0, "progressive_top_k": 2})
    assert json.loads(router.settings.path.read_text()) == {
        "on_demand_sticky_turns": 0,
        "progressive_top_k": 2,
    }
    for setting, invalid in (
        ("on_demand_sticky_turns", -1),
        ("on_demand_sticky_max_keep", 0),
        ("progressive_top_k", 0),
        ("progressive_top_k", True),
    ):
        with pytest.raises(ValueError, match=setting):
            router.settings.save({setting: invalid})


def test_chat_skips_query_and_provider_calls_even_before_indexing(host, tmp_path):
    tools = [FunctionTool("pinned_m"), FunctionTool("aaa_low")]
    engine, embedding, rerank = make_engine(host, tmp_path, tools)
    engine.settings.save(
        {
            "router_mode": "on_demand",
            "meta_tool_mode": "conditional",
            "always_keep_resources": ["pinned_m"],
        }
    )

    async def run():
        await engine.start()
        try:
            before = None
            for prompt in ("你好", "look up weather", "接着聊音乐"):
                req = request(reversed(tools), prompt)
                trace = await engine.route(AstrMessageEvent(), req)
                assert trace.degraded_stages == []
                assert trace.selected_tool_count == 2
                assert trace.query_retrieval == ""
                assert set(trace.latency_ms) == {"total"}
                assert names(req) == ["pinned_m", "search_tools"]
                current = schemas(req), req.system_prompt.encode()
                if before is not None:
                    assert current == before
                before = current
            assert engine.generation == 0
            await engine.trigger_reindex()
            req = request(tools, "lookup")
            await engine.route(AstrMessageEvent(), req)
            assert (schemas(req), req.system_prompt.encode()) == before
            embedding.get_embedding.assert_not_awaited()
            rerank.rerank.assert_not_awaited()
        finally:
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize("schema_mode", ["full", "skills_like"])
def test_hot_attachment_order_and_prompt_survive_follow_up_turns(
    router, host, schema_mode
):
    router.generation = 0
    router.settings.save(
        {"router_mode": "on_demand", "always_keep_resources": ["pinned_m"]}
    )
    file_read = FunctionTool("astrbot_file_read_tool", "read saved output")
    bili = _PermissionGuardedTool(MCPTool("bili", "lookup video", {"type": "object"}))
    aaa = FunctionTool("aaa_low", "lookup video")
    tools = [bili, file_read, FunctionTool("pinned_m"), aaa]
    s = SkillInfo("video_skill", "/video/SKILL.md", "lookup video")
    c = host.contracts
    router.current_skills.return_value = [s]
    router.enrichments = {"mcp:demo:bili": c.ManualEnrichment(depends_on=["aaa_low"])}
    router.fragments = {
        "aaa_rules": c.PromptFragment(
            "aaa_rules", "", "", "AAA rules.", ["tool:aaa_low"]
        )
    }
    initial_prompt = "固定人格\n\n" + build_skills_prompt([s])

    async def run():
        event = AstrMessageEvent()
        req = request(tools, system_prompt=initial_prompt)
        await router.route(event, req)
        router.query_builder.build.assert_not_called()
        assert names(req) == ["pinned_m", "search_tools"]
        static_prompt = req.system_prompt.encode()
        raw = req.func_tool
        runner = SimpleNamespace(req=req, tool_schema_mode=schema_mode)
        if schema_mode == "skills_like":
            runner._skill_like_raw_tool_set = raw
            runner._tool_schema_param_set = raw.get_param_only_tool_set()
            req.func_tool = raw.get_light_tool_set()
        host.runners[event.unified_msg_origin] = runner
        # AstrBot invokes the original handler from its raw tool set.
        result = await raw.tools[-1].call(
            SimpleNamespace(context=SimpleNamespace(event=event)), query="lookup video"
        )
        assert "AAA rules." in result and "/video/SKILL.md" in result
        assert req.system_prompt.encode() == static_prompt
        assert raw.tools[-1] is bili
        with pytest.raises(PermissionError):
            raw.tools[-1].invoke(False)
        expected = [
            "pinned_m",
            "search_tools",
            "aaa_low",
            "astrbot_file_read_tool",
            "bili",
        ]
        assert names(req) == [tool.name for tool in raw.tools] == expected
        if schema_mode == "skills_like":
            assert [
                tool.name for tool in runner._tool_schema_param_set.tools
            ] == expected
        attached = schemas(SimpleNamespace(func_tool=raw))

        for _ in range(2):
            following = request(reversed(tools), "参数已补齐", initial_prompt)
            await router.route(AstrMessageEvent(), following)
            assert names(following) == expected
            assert schemas(following) == attached
            assert following.system_prompt.encode() == static_prompt
        assert router.query_builder.build.call_count == 1

    asyncio.run(run())


def test_attachment_is_sticky_and_invocation_renews_only_that_tool(router):
    router.generation = 0
    router.settings.save({"router_mode": "on_demand", "on_demand_sticky_turns": 1})
    express = FunctionTool("express_query", "parcel tracking")
    tools = [FunctionTool("parcel_history", "parcel tracking"), express]

    async def run():
        first = request(tools)
        event = AstrMessageEvent()
        await router.route(event, first)
        assert "已挂载" in await search(first, event, "parcel tracking")
        second = request(tools, "运单号是 123")
        event = AstrMessageEvent()
        await router.route(event, second)
        assert names(second) == ["search_tools", "express_query", "parcel_history"]
        router.note_tool(event, express)
        third = request(tools)
        await router.route(AstrMessageEvent(), third)
        assert names(third) == ["search_tools", "express_query"]

    asyncio.run(run())


def test_renewal_does_not_reorder_and_residents_do_not_use_slots(router):
    router.generation = 0
    router.settings.save(
        {
            "router_mode": "on_demand",
            "on_demand_sticky_max_keep": 2,
            "always_keep_resources": ["pinned_m", "pinned_n"],
        }
    )
    a, b = FunctionTool("tool_a", "lookup"), FunctionTool("tool_b", "lookup")
    p, q = FunctionTool("pinned_m"), FunctionTool("pinned_n")
    tools = [b, q, p, a]

    async def run():
        req = request(tools)
        event = AstrMessageEvent()
        await router.route(event, req)
        assert "已挂载" in await search(req, event, "lookup")
        expected = ["pinned_m", "pinned_n", "search_tools", "tool_a", "tool_b"]
        assert names(req) == expected
        for _ in range(2):
            event = AstrMessageEvent()
            req = request(tools)
            await router.route(event, req)
            assert names(req) == expected
            router.note_tool(event, b)
            for resident in (p, q, p, q):
                router.note_tool(event, resident)
            assert router.sticky.ordered(
                (event.unified_msg_origin, "conversation")
            ) == ["tool_a", "tool_b"]

    asyncio.run(run())


def test_cold_history_backfill_is_chronological_and_permission_scoped(router, host):
    router.settings.save(
        {
            "router_mode": "on_demand",
            "on_demand_sticky_turns": 2,
            "on_demand_sticky_max_keep": 2,
            "always_keep_resources": ["resident"],
        }
    )
    c = host.contracts
    router.enrichments = {
        "tool:blocked": c.ManualEnrichment(policy=c.ResourcePolicy.BLACKLIST)
    }
    tools = [
        FunctionTool(n) for n in ("earlier", "alpha", "zeta", "resident", "blocked")
    ]

    def calls(*tool_names):
        return {
            "role": "assistant",
            "tool_calls": [{"function": {"name": name}} for name in tool_names],
        }

    user = {"role": "user", "content": "query"}
    req = request(
        tools,
        contexts=[
            user,
            calls("earlier"),
            user,
            calls("zeta", "resident", "unavailable"),
            user,
            calls("alpha", "zeta", "blocked"),
        ],
    )
    event = AstrMessageEvent()
    asyncio.run(router.route(event, req))
    assert names(req) == ["resident", "search_tools", "zeta", "alpha"]
    assert router.sticky.ordered((event.unified_msg_origin, "conversation")) == [
        "zeta",
        "alpha",
    ]


def test_sticky_capacity_evicts_by_activity_with_stable_sequence(host):
    sticky = host.engine.SessionStickyStore(capacity=1)
    key = ("umo", "conversation")
    first = sticky.begin(key, ttl=4, max_keep=2)
    sticky.note_many(key, first, ["zeta", "alpha", "gamma"])
    second = sticky.begin(key, ttl=4, max_keep=3)
    sticky.note(key, second, "zeta")
    sticky.note(key, first, "zeta")
    sticky.begin(key, ttl=4, max_keep=2)
    assert sticky.ordered(key) == ["zeta", "gamma"]
    assert sticky.recent(key) == ["zeta", "gamma"]
    sticky.begin(("umo", "other"), ttl=4)
    assert sticky.ordered(key) == []


def test_overview_is_stable_per_permission_pool_and_search_accepts_low_score(
    host, tmp_path
):
    secluded = _PermissionGuardedTool(MCPTool("alpha_private", "find archive"))
    public = FunctionTool("beta_public", "find stock")
    engine, embedding, rerank = make_engine(host, tmp_path, [secluded, public])
    engine.settings.save({"router_mode": "on_demand", "decision_mode": "always"})
    rerank.rerank.side_effect = lambda query, documents, top_n: [
        SimpleNamespace(index=i, relevance_score=0.05) for i in range(len(documents))
    ]

    async def no_visible_skills(_umo):
        await asyncio.sleep(0)
        return []

    engine.current_skills = no_visible_skills
    prompt = build_skills_prompt([SkillInfo("hidden", "/hidden/SKILL.md")])

    async def run():
        await engine.start()
        try:
            await engine.trigger_reindex()
            a, b = AstrMessageEvent("one"), AstrMessageEvent("two")
            req_a = request([secluded], system_prompt=prompt)
            req_b = request([public], system_prompt=prompt)
            await asyncio.gather(engine.route(a, req_a), engine.route(b, req_b))
            before = meta(req_a).description.encode()
            assert b"demo(alpha_private)" in before
            assert b"beta_public" not in before
            assert "beta_public" in meta(req_b).description
            assert "alpha_private" not in meta(req_b).description
            assert meta(req_a) is not meta(req_b)
            assert "alpha_private" in await search(req_a, a, "find archive")
            assert embedding.get_embedding.await_count == rerank.rerank.await_count == 1
            assert meta(req_a).description.encode() == before
            follow = request([secluded])
            trace = await engine.route(a, follow)
            assert meta(follow).description.encode() == before
            assert names(follow) == names(req_a)
            assert trace.selected_tool_count == 2
            assert "alpha_private" not in names(req_b)
        finally:
            await engine.close()

    asyncio.run(run())


@pytest.mark.parametrize("indexed", [False, True])
def test_lexical_fallback_loads_only_relevant_tools(host, tmp_path, indexed):
    relevant = FunctionTool("parcel", "Look up parcel status")
    other = FunctionTool("aaa_unrelated", "Display video info")
    tools = [other, relevant]
    engine, _, _ = make_engine(host, tmp_path, tools)
    engine.settings.save({"router_mode": "on_demand"})
    engine.context.provider_manager.embedding_provider_insts = []
    engine.context.provider_manager.rerank_provider_insts = []

    async def run():
        await engine.start()
        try:
            if indexed:
                await engine.trigger_reindex()
            event, req = AstrMessageEvent(), request(tools)
            await engine.route(event, req)
            assert "没有找到" in await search(req, event, "xylophone")
            assert names(req) == ["search_tools"]
            assert "已挂载能力：parcel" == await search(req, event, "PARCEL")
            assert names(req) == ["search_tools", "parcel"]
        finally:
            await engine.close()

    asyncio.run(run())


def test_search_capacity_includes_dependencies_and_previous_attachments(router):
    router.generation = 0
    router.settings.save(
        {
            "router_mode": "on_demand",
            "on_demand_sticky_max_keep": 2,
            "progressive_top_k": 6,
        }
    )
    tools = [
        FunctionTool("later", "more records"),
        MCPTool("bili", "find video"),
        FunctionTool("astrbot_file_read_tool", "read output"),
    ]
    event = AstrMessageEvent()
    req = request(tools)

    async def run():
        await router.route(event, req)
        assert "已挂载" in await search(req, event, "find video")
        assert "已挂载" not in await search(req, event, "more records")
        assert names(req) == ["search_tools", "astrbot_file_read_tool", "bili"]
        following = request(tools)
        await router.route(AstrMessageEvent(), following)
        assert names(following) == names(req)

    asyncio.run(run())


def test_permission_changes_do_not_spend_sticky_capacity(router):
    router.generation = 0
    router.settings.save({"router_mode": "on_demand", "on_demand_sticky_max_keep": 2})
    lost = FunctionTool("zeta_removed", "firstwave")
    kept = FunctionTool("alpha_kept", "firstwave")
    new = FunctionTool("middle_new", "secondwave")

    async def run():
        event, req = AstrMessageEvent(), request([kept, lost, new])
        await router.route(event, req)
        assert "已挂载" in await search(req, event, "firstwave")
        assert names(req) == ["search_tools", "alpha_kept", "zeta_removed"]
        event, req = AstrMessageEvent(), request([kept, new])
        await router.route(event, req)
        assert "已挂载" in await search(req, event, "secondwave")
        assert names(req) == ["search_tools", "alpha_kept", "middle_new"]
        follow = request([kept, new])
        await router.route(AstrMessageEvent(), follow)
        assert names(follow) == names(req)

    asyncio.run(run())


def test_nested_dependencies_do_not_appear_one_turn_at_a_time(router, host):
    router.generation = 0
    router.settings.save(
        {"router_mode": "on_demand", "always_keep_resources": ["pinned"]}
    )
    c = host.contracts
    chain = {
        "pinned": "pinned_dep1",
        "pinned_dep1": "pinned_dep2",
        "pinned_dep2": "pinned_dep3",
        "lookup": "lookup_dep1",
        "lookup_dep1": "lookup_dep2",
        "lookup_dep2": "lookup_dep3",
    }
    router.enrichments = {
        f"tool:{root}": c.ManualEnrichment(depends_on=[dependency])
        for root, dependency in chain.items()
    }
    tools = [
        FunctionTool(name, "find records" if name == "lookup" else "")
        for name in sorted(chain.keys() | set(chain.values()))
    ]

    async def run():
        first = request(tools)
        event = AstrMessageEvent()
        await router.route(event, first)
        assert names(first) == [
            "pinned",
            "pinned_dep1",
            "pinned_dep2",
            "pinned_dep3",
            "search_tools",
        ]
        assert "已挂载" in await search(first, event, "find records")
        assert names(first)[-4:] == [
            "lookup",
            "lookup_dep1",
            "lookup_dep2",
            "lookup_dep3",
        ]
        follow = request(tools)
        await router.route(AstrMessageEvent(), follow)
        assert names(follow) == names(first)

    asyncio.run(run())
