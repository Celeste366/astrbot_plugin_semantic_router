import asyncio
import logging
import sys
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FunctionTool:
    name: str
    description: str = ""
    parameters: dict = field(default_factory=dict)
    active: bool = True


@dataclass
class MCPTool(FunctionTool):
    mcp_server_name: str = "demo"
    mcp_tool: object = None


class HandoffTool(FunctionTool):
    pass


class FutureTaskTool(FunctionTool):
    pass


class _PermissionGuardedTool(FunctionTool):
    def __init__(self, tool):
        super().__init__(tool.name, tool.description, tool.parameters)
        self._wrapped = tool

    def invoke(self, admin):
        if not admin:
            raise PermissionError
        return self._wrapped.name


@dataclass
class ToolSet:
    tools: list = field(default_factory=list)

    def add_tool(self, tool):
        assert tool.name not in [item.name for item in self.tools]
        self.tools.append(tool)

    def get_light_tool_set(self):
        return ToolSet(
            [FunctionTool(tool.name, tool.description) for tool in self.tools]
        )

    def get_param_only_tool_set(self):
        return ToolSet(
            [FunctionTool(tool.name, parameters=tool.parameters) for tool in self.tools]
        )


@dataclass
class SkillInfo:
    name: str
    path: str
    description: str = "skill"
    active: bool = True
    plugin_name: str = ""
    source_label: str = "local"


def build_skills_prompt(skills):
    lines = ["## Skills", "### Available skills"]
    lines.extend(f"- **{s.name}**: {s.description}\n  File: `{s.path}`" for s in skills)
    lines.extend(["### Skill rules", "7. **Failure handling** — Follow instructions."])
    return "\n".join(lines) + "\n"


class EstimateTokenCounter:
    def _estimate_tokens(self, text):
        return len(text)


class AstrMessageEvent:
    plugins_name = None

    def __init__(self, umo="test:session:one"):
        self.unified_msg_origin = umo
        self.extras = {}

    def set_extra(self, key, value):
        self.extras[key] = value

    def get_extra(self, key):
        return self.extras.get(key)


@dataclass
class ProviderRequest:
    func_tool: ToolSet
    prompt: str = "hello"
    system_prompt: str = ""
    contexts: list = field(default_factory=list)
    image_urls: list = field(default_factory=list)
    audio_urls: list = field(default_factory=list)
    session_id: str = ""
    conversation: object = None


class ContextWrapper:
    def __class_getitem__(cls, item):
        return cls


@pytest.fixture
def host(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent))
    monkeypatch.syspath_prepend(str(ROOT))

    def install(path, **attrs):
        parent, _, child = path.rpartition(".")
        if parent and parent not in sys.modules:
            install(parent)
        module = ModuleType(path)
        module.__path__ = []
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, path, module)
        if parent:
            monkeypatch.setattr(sys.modules[parent], child, module, raising=False)

    def decorator(*args, **kwargs):
        return lambda fn: fn

    def command_group(*args):
        def register(fn):
            assert callable(fn)
            return SimpleNamespace(command=decorator)

        return register

    install(
        "astrbot.api",
        ToolSet=ToolSet,
        FunctionTool=FunctionTool,
        logger=logging.getLogger("router-test"),
        AstrBotConfig=dict,
    )
    install(
        "astrbot.api.event",
        AstrMessageEvent=AstrMessageEvent,
        filter=SimpleNamespace(
            PermissionType=SimpleNamespace(ADMIN=1),
            permission_type=decorator,
            command_group=command_group,
            on_llm_request=decorator,
            on_using_llm_tool=decorator,
            on_astrbot_loaded=decorator,
            on_plugin_loaded=decorator,
            on_plugin_unloaded=decorator,
        ),
    )
    install("astrbot.api.star", Context=object, Star=object, StarTools=object)
    install(
        "astrbot.core.agent.context.token_counter",
        EstimateTokenCounter=EstimateTokenCounter,
    )
    install("astrbot.core.agent.handoff", HandoffTool=HandoffTool)
    install("astrbot.core.agent.mcp_client", MCPTool=MCPTool)
    install("astrbot.core.agent.run_context", ContextWrapper=ContextWrapper)
    install("astrbot.core.astr_agent_context", AstrAgentContext=object)
    install(
        "astrbot.core.skills.skill_manager",
        SkillManager=Mock(),
        build_skills_prompt=build_skills_prompt,
    )
    install("astrbot.core.star.star", star_map={})
    install(
        "astrbot.core.astr_agent_runtime.tools.cron_tools",
        FutureTaskTool=FutureTaskTool,
    )
    install(
        "astrbot.core.astr_agent_runtime.tools.subagent",
        SUBAGENT_TOOL_NAMES=frozenset({"spawn_agent", "list_agents"}),
    )
    workspace_resolver = AsyncMock()
    install(
        "astrbot.core.astr_agent_runtime.main_agent.workspace",
        resolve_workspace_path=workspace_resolver,
    )
    install(
        "astrbot.core.message.components",
        File=type("File", (), {}),
        Reply=type("Reply", (), {}),
    )
    install(
        "astrbot.core.provider.entities",
        ProviderRequest=ProviderRequest,
        DecisionBooleanQuestion=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    # Use the same package name as AstrBot when loading main.py.
    package = ROOT.name
    engine = import_module(f"{package}.semantic_router.engine")
    schema = import_module(f"{package}.semantic_router.config")
    contracts = import_module(f"{package}.semantic_router.contracts")
    extractor = import_module(f"{package}.semantic_router.discovery.extractor")
    try:
        yield SimpleNamespace(
            engine=engine,
            contracts=contracts,
            schema=schema,
            extractor=extractor,
            resolve_workspace_path=workspace_resolver,
        )
    finally:
        for name in list(sys.modules):
            if name == package or name.startswith(package + "."):
                sys.modules.pop(name, None)


@pytest.fixture
def router(host, tmp_path):
    c = host.contracts
    context = SimpleNamespace(
        provider_manager=SimpleNamespace(),
        get_registered_star=lambda name: None,
        get_provider_by_id=lambda name: None,
    )
    store = Mock(spec=c.StorageProtocol)
    retriever = Mock(spec=c.RetrieverProtocol)
    reranker = Mock(spec=c.RerankerProtocol)
    recorder = Mock(spec=c.TraceRecorderProtocol)
    builder = Mock(spec=c.QueryBuilderProtocol)
    builder.build.side_effect = lambda **args: c.BuiltQuery(
        args["prompt"], "", args["prompt"], args["prompt"]
    )
    retriever.retrieve.side_effect = lambda **args: (
        [
            c.CandidateTrace(rid, rid.split(":")[-1], c.ResourceKind.TOOL)
            for rid in sorted(args["allowed_ids"])
            if rid.split(":")[-1] == args["query_text"]
        ],
        [],
    )

    async def rerank(**args):
        await asyncio.sleep(0)
        for item in args["candidates"]:
            item.rerank_score = 0.9
        ids = [c.resource_id for c in args["candidates"]]
        return host.contracts.RerankSelection(
            ids, [], False, not ids, 0.9 if ids else 0, args["candidates"]
        ), []

    reranker.rerank_and_partition.side_effect = rerank
    settings = host.schema.SettingsStore({}, tmp_path / "detail_settings.json")
    instance = host.engine.SemanticRouterEngine(
        context, settings, store, builder, retriever, reranker, recorder
    )
    instance.current_skills = AsyncMock(return_value=[])
    instance.generation = 1
    return instance


def test_main_import_with_mock_host(host):
    main = import_module(f"{ROOT.name}.main")
    assert callable(main.SemanticRouterPlugin.execute_semantic_routing)


@pytest.mark.parametrize(
    "history, expected",
    [
        ([{"role": "user", "content": "历史"}], [{"role": "user", "content": "历史"}]),
        ('[{"role": "user", "content": "历史"}]', [{"role": "user", "content": "历史"}]),
        (None, []),
        ("invalid JSON", []),
        ('{"role": "user"}', []),
    ],
)
def test_srouter_test_accepts_conversation_history_formats(host, history, expected):
    main = import_module(f"{ROOT.name}.main")
    dry_run = AsyncMock(return_value={"candidates": []})
    plugin = SimpleNamespace(
        engine=SimpleNamespace(dry_run_playground=dry_run),
        context=SimpleNamespace(
            conversation_manager=SimpleNamespace(
                get_curr_conversation_id=AsyncMock(return_value="current"),
                get_conversation=AsyncMock(return_value=SimpleNamespace(history=history)),
            )
        ),
    )
    event = SimpleNamespace(
        unified_msg_origin="test:session:one",
        message_str="/srouter test 整理 历史",
        is_admin=lambda: True,
        plain_result=lambda text: text,
    )

    async def run():
        return [item async for item in main.SemanticRouterPlugin.test_route(plugin, event)]

    assert asyncio.run(run()) == ["未命中资源。"]
    dry_run.assert_awaited_once_with(
        prompt="整理 历史", contexts=expected, umo=event.unified_msg_origin
    )


def test_current_skills_coalesces_scans_and_expires(router, host, monkeypatch):
    del router.current_skills
    now = [100.0]
    monkeypatch.setattr(host.engine, "monotonic", lambda: now[0])
    router.context.get_config = lambda umo: {}
    manager = host.engine.SkillManager.return_value
    skill = SkillInfo("alpha", "/alpha/SKILL.md")
    manager.list_skills.return_value = [skill]

    async def run():
        first, second = await asyncio.gather(
            router.current_skills("one"), router.current_skills("one")
        )
        manager.list_skills.assert_called_once_with(active_only=True, runtime="none")
        first.clear()
        assert second == [skill]
        now[0] = 129.9
        assert await router.current_skills("one") == [skill]
        assert manager.list_skills.call_count == 1
        now[0] = 130.0
        assert await router.current_skills("one") == [skill]
        assert manager.list_skills.call_count == 2

    asyncio.run(run())


def test_current_skills_cache_keys_and_reindex(router, host, monkeypatch):
    del router.current_skills
    router.context.get_config = lambda umo: {
        "provider_settings": {"computer_use_runtime": umo.split(":")[0]}
    }
    router.context.get_all_stars = list
    router.store.get_all_overrides.return_value = {}
    router.store.list_prompt_fragments.return_value = []
    monkeypatch.setattr(host.engine, "discover", lambda context: ([], []))
    host.resolve_workspace_path.side_effect = lambda umo, context: Path(
        "/workspaces", umo.split(":")[1]
    )
    manager = host.engine.SkillManager.return_value
    manager.list_skills.side_effect = lambda *, active_only, runtime: [
        SkillInfo(runtime, f"/{runtime}/SKILL.md")
    ]
    manager.list_workspace_skills.side_effect = lambda path: [
        SkillInfo(path.name, str(path / "SKILL.md"))
    ]

    async def names(umo):
        return [skill.name for skill in await router.current_skills(umo)]

    async def run():
        assert await names("local:one") == ["local", "one"]
        assert await names("local:two") == ["local", "two"]
        assert await names("sandbox:one") == ["sandbox"]
        assert await names("none:one") == ["none"]
        assert await names("sandbox:two") == ["sandbox"]
        assert await names("local:one:other") == ["local", "one"]
        assert manager.list_skills.call_count == 4
        assert manager.list_workspace_skills.call_count == 2
        assert [call.args[0] for call in host.resolve_workspace_path.await_args_list] == [
            "local:one", "local:two", "local:one:other"
        ]

        await router.trigger_reindex()
        assert await names("local:one") == ["local", "one"]
        assert manager.list_skills.call_count == 5
        assert manager.list_workspace_skills.call_count == 3

    asyncio.run(run())


def test_skill_cache_invalidation_discards_an_in_flight_scan(router, host):
    del router.current_skills
    router.context.get_config = lambda umo: {}
    manager = host.engine.SkillManager.return_value
    release_scan = Event()
    old = SkillInfo("old", "/old/SKILL.md")
    new = SkillInfo("new", "/new/SKILL.md")

    async def run():
        loop = asyncio.get_running_loop()
        scan_started = asyncio.Event()

        def scan(**kwargs):
            if manager.list_skills.call_count == 1:
                loop.call_soon_threadsafe(scan_started.set)
                assert release_scan.wait(timeout=5)
                return [old]
            return [new]

        manager.list_skills.side_effect = scan
        pending = asyncio.create_task(router.current_skills("one"))
        await asyncio.wait_for(scan_started.wait(), timeout=5)
        router.invalidate_skill_cache()
        release_scan.set()
        assert await pending == [old]
        assert await router.current_skills("one") == [new]
        assert manager.list_skills.call_count == 2

    asyncio.run(run())


def test_snapshot_reuses_only_integer_token_estimates(host, monkeypatch):
    estimate = Mock(wraps=host.extractor.estimate)
    monkeypatch.setattr(host.extractor, "estimate", estimate)
    req = ProviderRequest(
        ToolSet([FunctionTool(name) for name in ("known", "zero", "unknown", "invalid")]),
        system_prompt="persona",
    )
    event = AstrMessageEvent()
    pool = host.extractor.snapshot(
        event, req, [], "", known_tokens={"tool:known": 99, "tool:zero": 0, "tool:invalid": "5"}
    )
    assert pool.initial_estimated_tokens == len("persona{}unknown{}invalid") + 99
    assert [call.args[0] for call in estimate.call_args_list] == [
        "persona", "{}unknown", "{}invalid"
    ]

    estimate.reset_mock()
    pool = host.extractor.snapshot(event, req, [], "")
    assert pool.initial_estimated_tokens == len("persona{}known{}zero{}unknown{}invalid")
    assert estimate.call_count == 5


def test_route_reuses_indexed_token_estimates_and_counts_dynamic_meta(
    router, host, monkeypatch
):
    router.settings.save({"router_mode": "on_demand", "always_keep_resources": ["alpha"]})
    tool = FunctionTool("alpha", "a tool", {"type": "object"})
    doc = host.extractor.tool_document(tool, {}, "")
    doc.estimated_schema_tokens = 123
    router.documents = {doc.resource_id: doc}
    estimate_tool_tokens = host.extractor.estimate_tool_tokens
    count_tool = Mock(wraps=estimate_tool_tokens)
    monkeypatch.setattr(host.extractor, "estimate_tool_tokens", count_tool)
    monkeypatch.setattr(host.engine, "estimate_tool_tokens", count_tool)
    make_tool_set = Mock(wraps=ToolSet)
    monkeypatch.setattr(host.engine, "ToolSet", make_tool_set)
    req = ProviderRequest(ToolSet([tool]), system_prompt="persona")

    trace = asyncio.run(router.route(AstrMessageEvent(), req))

    assert trace.tokens_before == 123 + len("persona")
    meta = next(tool for tool in req.func_tool.tools if tool.name == "search_tools")
    count_tool.assert_called_once_with(meta)
    make_tool_set.assert_called_once_with([tool, meta])
    assert trace.tokens_after == (
        123 + len(req.system_prompt) + estimate_tool_tokens(meta)
    )


def test_route_cleans_query_without_changing_request_or_event_text(router):
    query_builder = import_module(f"{ROOT.name}.semantic_router.retrieval.query_builder")
    router.query_builder = query_builder.QueryBuilder()
    router.settings.save({"router_mode": "active"})
    event = AstrMessageEvent()
    text = "怎么开？ [MSG_ID:-1]"
    event.message_str = text
    req = ProviderRequest(
        ToolSet([]), prompt=text, contexts=[{"role": "user", "content": "前面的设置"}]
    )

    trace = asyncio.run(router.route(event, req))

    assert trace.query_primary == "怎么开？"
    assert trace.query_retrieval == "怎么开？\n上下文: 前面的设置"
    assert req.prompt == event.message_str == text


def test_discover_accepts_context_without_legacy_subagent_orchestrator(host):
    subagent = FunctionTool("spawn_agent")
    manager = SimpleNamespace(func_list=[], iter_builtin_tools=lambda: [subagent])
    context = SimpleNamespace(get_llm_tool_manager=lambda: manager)
    host.extractor.SkillManager.return_value.list_skills.return_value = []

    assert host.extractor.discover(context) == ([subagent], [])
    assert host.extractor.tool_identity(subagent) == (
        "subagent:spawn_agent", host.contracts.ResourceKind.SUBAGENT, "AstrBot"
    )


def test_mcp_resource_id_uses_raw_name_and_pool_uses_runtime_name(host):
    tool = MCPTool(
        name="mcp__srv__act", mcp_server_name="srv", mcp_tool=SimpleNamespace(name="act")
    )
    wrapped = _PermissionGuardedTool(tool)
    req = ProviderRequest(ToolSet([wrapped]))
    doc = host.extractor.tool_document(wrapped, {}, "")
    pool = host.extractor.snapshot(AstrMessageEvent(), req, [], "")

    assert doc.kind == host.contracts.ResourceKind.MCP_TOOL
    assert doc.resource_id == "mcp:srv:act"
    assert pool.tools_by_resource_id == {"mcp:srv:act": wrapped}
    assert pool.tool_name_to_resource_id == {"mcp__srv__act": "mcp:srv:act"}


def test_subagent_wakeup_protects_only_subagents_in_the_turn_pool(host):
    event = AstrMessageEvent()
    req = ProviderRequest(ToolSet([FunctionTool("spawn_agent"), FunctionTool("alpha")]))
    assert not host.extractor.snapshot(event, req, [], "").protected_resource_ids
    event.set_extra("_subagent_wakeup", {"task_id": "completed"})
    pool = host.extractor.snapshot(event, req, [], "")
    assert pool.protected_resource_ids == {"subagent:spawn_agent"}


def test_discover_handles_v430_manager_without_iter_builtin_tools(host, monkeypatch):
    plugin_tool = FunctionTool("plugin_tool")
    builtin_tool = FunctionTool("web_search_deepseek")
    manager = SimpleNamespace(func_list=[plugin_tool])
    context = SimpleNamespace(get_llm_tool_manager=lambda: manager)
    host.extractor.SkillManager.return_value.list_skills.return_value = []
    monkeypatch.setattr(
        host.extractor, "_discover_runtime_builtin_tools", lambda: [builtin_tool]
    )

    assert host.extractor.discover(context) == ([plugin_tool, builtin_tool], [])


def test_guarded_mcp_and_handoff_are_original_instances(router):
    router.settings.save({"router_mode": "active"})
    guard = _PermissionGuardedTool(MCPTool("lookup"))
    handoff = _PermissionGuardedTool(HandoffTool("research"))
    req = ProviderRequest(ToolSet([guard, handoff]), "lookup")
    event = AstrMessageEvent()
    asyncio.run(router.route(event, req))
    assert req.func_tool.tools[0] is guard
    with pytest.raises(PermissionError):
        req.func_tool.tools[0].invoke(False)
    pool = event.get_extra("_sr_turn_state").pool
    assert pool.tools_by_resource_id == {
        "mcp:demo:lookup": guard,
        "subagent:research": handoff,
    }


def test_simultaneous_turn_pools_are_isolated(router):
    router.settings.save({"router_mode": "active"})
    async def run():
        a, b = AstrMessageEvent("test:session:a"), AstrMessageEvent("test:session:b")
        req_a = ProviderRequest(
            ToolSet([FunctionTool("alpha")]), "alpha", session_id="same"
        )
        req_b = ProviderRequest(
            ToolSet([FunctionTool("beta")]), "alpha", session_id="same"
        )
        await asyncio.gather(router.route(a, req_a), router.route(b, req_b))
        assert {t.name for t in req_a.func_tool.tools} == {"alpha", "search_tools"}
        assert {t.name for t in req_b.func_tool.tools} == {"search_tools"}
        assert a.get_extra("_sr_turn_state").pool.allowed_resource_ids == {"tool:alpha"}
        assert b.get_extra("_sr_turn_state").pool.allowed_resource_ids == {"tool:beta"}
        result = await router.meta.call(
            SimpleNamespace(context=SimpleNamespace(event=b)), query="alpha"
        )
        assert "没有找到" in result

    asyncio.run(run())


def test_policy_dependencies_and_wakeup(router, host):
    c = host.contracts
    router.settings.save({"always_keep_resources": ["photo", "denied"]})
    router.enrichments = {
        "tool:denied": c.ManualEnrichment(policy=c.ResourcePolicy.BLACKLIST),
        "mcp:demo:big": c.ManualEnrichment(policy=c.ResourcePolicy.ALWAYS_KEEP),
    }
    skill = SkillInfo("photo", "/skills/photo/SKILL.md")
    router.current_skills.return_value = [skill]
    tools = [
        FunctionTool(name)
        for name in (
            "denied",
            "astrbot_execute_shell",
            "astrbot_file_read_tool",
            "astrbot_execute_python",
            "send_message_to_user",
        )
    ] + [MCPTool("big"), FutureTaskTool("future_task")]
    req = ProviderRequest(
        ToolSet(tools),
        system_prompt="awakened by a scheduled cron job\n"
        + build_skills_prompt([skill]),
    )
    trace = asyncio.run(router.route(AstrMessageEvent(), req))
    assert [tool.name for tool in req.func_tool.tools] == sorted(
        {t.name for t in tools} - {"denied"} | {"search_tools"}
    )
    assert "/skills/photo/SKILL.md" in req.system_prompt
    assert {item.resource_id: item.reason for item in trace.candidates}[
        "tool:denied"
    ] == c.SelectionReason.BLACKLISTED


@pytest.mark.parametrize("mode", ["full", "skills_like"])
def test_meta_hot_loads_original_wrappers_and_returns_prompt(router, host, mode):
    wrapped = _PermissionGuardedTool(MCPTool("lookup", "Look up", {"type": "object"}))
    event = AstrMessageEvent()
    req = ProviderRequest(
        ToolSet([wrapped]),
        system_prompt=(
            "Keep persona.\n<!-- @sr:bind resources=mcp:demo:lookup -->"
            "Lookup rules.<!-- @sr:end -->"
        ),
    )

    async def run():
        await router.route(event, req)
        initial = req.system_prompt
        raw = req.func_tool
        provider_tools = raw.get_light_tool_set() if mode == "skills_like" else raw
        # 4.30 下 pipeline 把本轮活着的 ProviderRequest 放在此 extra 里。
        event.set_extra("provider_request", req)
        wrapper = SimpleNamespace(context=SimpleNamespace(event=event))
        results = await asyncio.gather(
            router.meta.call(wrapper, query="lookup"),
            router.meta.call(wrapper, query="lookup"),
        )
        assert sum("Lookup rules." in result for result in results) == 1
        assert req.system_prompt == initial
        assert req.func_tool is raw
        assert raw.tools[-1] is wrapped
        assert ("lookup" in {tool.name for tool in provider_tools.tools}) == (mode == "full")
        await router.meta.call(wrapper, query="lookup")
        assert "次数已用完" in await router.meta.call(wrapper, query="lookup")

    asyncio.run(run())


def test_prompt_pruning_and_preserving_untagged_suffix(router):
    router.settings.save({"router_mode": "active"})
    kept = SkillInfo("keep", "/keep/SKILL.md")
    off = SkillInfo("skip", "/skip/SKILL.md")
    router.current_skills.return_value = [kept, off]
    req = ProviderRequest(
        ToolSet([]),
        "keep",
        "Safety and persona\n"
        + build_skills_prompt([kept, off])
        + "Normal appended content.\n"
        "<!-- @sr:bind resources=skill:skip -->Drop.<!----><!-- @sr:end -->"
        "<!-- @sr:bind resources=skill:keep -->Keep this.<!-- @sr:end -->",
    )
    asyncio.run(router.route(AstrMessageEvent(), req))
    assert req.system_prompt.startswith("Safety and persona")
    assert "Normal appended content." in req.system_prompt
    assert req.system_prompt.endswith("Keep this.")
    assert "/skip/" not in req.system_prompt
    assert "@sr:" not in req.system_prompt
    assert "Drop." not in req.system_prompt


@pytest.mark.parametrize(
    "strategy, expected",
    [("keep_all", {"alpha", "pinned"}), ("minimal_safe", {"pinned", "search_tools"})],
)
def test_ultimate_fallback_preserves_expected_tools(router, strategy, expected):
    router.settings.save(
        {
            "router_mode": "active",
            "ultimate_fallback_strategy": strategy,
            "always_keep_resources": ["pinned"],
        }
    )
    router.retriever.retrieve.side_effect = RuntimeError("secret")
    tools = ToolSet([FunctionTool("alpha"), FunctionTool("pinned")])
    req = ProviderRequest(tools, system_prompt="Safety")
    trace = asyncio.run(router.route(AstrMessageEvent(), req))
    assert {t.name for t in req.func_tool.tools} == expected
    assert req.system_prompt == "Safety"
    assert "internal_error" in trace.degraded_stages
    if strategy == "keep_all":
        assert req.func_tool is tools


def test_provider_timeouts_trip_breaker_then_try_backup(router):
    ev = asyncio.Event()
    primary = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="primary"),
        rerank=AsyncMock(side_effect=lambda *args, **kwargs: None),
    )

    async def slow(*args, **kwargs):
        await ev.wait()

    primary.rerank.side_effect = slow
    backup = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="backup"),
        rerank=AsyncMock(return_value=[SimpleNamespace(index=0, relevance_score=0.8)]),
    )
    router.context.provider_manager.rerank_provider_insts = [primary, backup]
    router.settings.save(
        {
            "rerank_provider_id": "primary",
            "rerank_timeout_ms": 1,
            "fallback_rerank_provider_ids": ["backup"],
        }
    )

    async def run():
        for _ in range(4):
            assert (await router.rerank.rerank("q", ["text"], 1))[0].score == 0.8

    asyncio.run(run())
    assert primary.rerank.await_count == 3
    assert backup.rerank.await_count == 4
    assert not router.rerank.breakers["primary"].available


@pytest.mark.parametrize("mode", ["bypass", "shadow"])
def test_non_mutating_modes(router, mode):
    router.settings.save({"router_mode": mode})
    original = ToolSet([FunctionTool("alpha")])
    req = ProviderRequest(original, "hello", "Safety")
    out = asyncio.run(router.route(AstrMessageEvent(), req))
    assert req.func_tool is original and req.system_prompt == "Safety"
    assert (out is None) == (mode == "bypass")


def test_sticky_isolated_by_conversation(router):
    async def run():
        event = AstrMessageEvent()
        tool = FunctionTool("alpha")
        await router.route(
            event, ProviderRequest(ToolSet([tool]), "alpha", session_id="one")
        )
        router.note_tool(event, tool)
        same = ProviderRequest(ToolSet([tool]), session_id="one")
        other = ProviderRequest(ToolSet([tool]), session_id="two")
        await router.route(event, same)
        await router.route(event, other)
        assert "alpha" in [tool.name for tool in same.func_tool.tools]
        assert "alpha" not in [tool.name for tool in other.func_tool.tools]

    asyncio.run(run())


def test_settings_advanced_fields_stay_out_of_native_config(host, tmp_path):
    import json

    native = {}
    path = tmp_path / "detail_settings.json"
    settings = host.schema.SettingsStore(native, path)
    settings.save(
        {
            "router_mode": "shadow",
            "scope_umos": ["test:session:a"],
            "embed_timeout_ms": 65,
        }
    )
    assert native == {"router_mode": "shadow"}
    assert json.loads(path.read_text()) == {
        "scope_umos": ["test:session:a"],
        "embed_timeout_ms": 65,
    }
    assert host.schema.SettingsStore(native, path).router().embed_timeout_ms == 65


def test_incremental_index_cache_is_scoped_to_provider_profile(
    router, host, monkeypatch
):
    tools = [FunctionTool("alpha", "v1"), FunctionTool("beta", "v1")]
    monkeypatch.setattr(host.engine, "discover", lambda ctx: (tools, []))
    router.context.get_all_stars = list
    router.store.get_all_overrides.return_value = {}
    router.store.list_prompt_fragments.return_value = []
    cache = {}
    router.store.load_cached_embeddings.side_effect = lambda profile: cache.get(
        profile, {}
    )

    async def save(profile, pairs):
        cache.setdefault(profile, {}).update(
            {doc.resource_id: (doc.content_hash, blob) for doc, blob in pairs}
        )

    router.store.upsert_embeddings.side_effect = save
    model = ["v1"]
    provider = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="embedding"),
        get_model=lambda: model[0],
        get_dim=lambda: 2,
        get_embeddings=AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts]),
    )
    router.context.provider_manager.embedding_provider_insts = [provider]

    async def run():
        first = await router.trigger_reindex()
        assert first["embedded"] == 2
        again = await router.trigger_reindex()
        assert again["embedded"] == 0
        tools[0].description = "v2"
        changed = await router.trigger_reindex()
        assert changed["embedded"] == 1
        model[0] = "v2"
        different = await router.trigger_reindex()
        assert different["embedded"] == 2
        assert different["embedding_profile"] == "embedding:v2:2"
        assert provider.get_embeddings.await_count == 3

    asyncio.run(run())


def test_decision_state_and_batch_limits(router, host):
    c = host.contracts
    docs = {
        f"tool:t{i}": c.ResourceDocument(
            f"tool:t{i}", c.ResourceKind.TOOL, f"t{i}", "", "", "", "", ""
        )
        for i in range(18)
    }
    candidates = [
        c.CandidateTrace(rid, doc.name, doc.kind, rerank_score=0.4)
        for rid, doc in docs.items()
    ]
    selection = c.RerankSelection([], list(docs), True, False, 0.4, candidates)
    query = c.BuiltQuery("描述" * 3000, "history " * 3000, "", "")
    backend = Mock(spec=c.DecisionBackendProtocol)
    backend.is_available = True
    backend.max_questions_per_batch = 16
    backend.judge_candidates.side_effect = lambda state, batch, threshold: {
        rid: c.DecisionVerdict(True, 0.8) for rid in batch
    }
    settings = c.RouterSettings(
        decision_mode=c.DecisionMode.ALWAYS, decision_batch_size=18
    )
    picked, flags = asyncio.run(
        router.enhancer.apply(
            selection, query, "persona " * 3000, docs, backend, settings
        )
    )
    assert not flags and set(picked) == set(docs)
    assert [len(call.args[1]) for call in backend.judge_candidates.await_args_list] == [
        16,
        2,
    ]
    assert all(
        len(call.args[0]) <= 2048 for call in backend.judge_candidates.await_args_list
    )


def test_embedding_profile_fallback_and_index_timeout_isolation(router):
    async def slow_batch(texts):
        await asyncio.sleep(0.05)
        return [[1.0, 0.0] for _ in texts]

    async def slow_query(_text):
        await asyncio.sleep(1.0)

    provider = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="openai_embedding"),
        provider_config={"embedding_model": "Qwen/Qwen3-Embedding-8B"},
        get_model=lambda: "",
        get_dim=lambda: 2,
        get_embeddings=AsyncMock(side_effect=slow_batch),
        get_embedding=AsyncMock(side_effect=slow_query),
    )
    router.context.provider_manager.embedding_provider_insts = [provider]
    router.settings.save({"embed_timeout_ms": 5, "embed_index_timeout_ms": 2000})

    async def run():
        assert router.embedding.profile_key == "openai_embedding:Qwen/Qwen3-Embedding-8B:2"
        # Trip online query breaker 3 times without blocking offline indexing.
        for _ in range(3):
            with pytest.raises(Exception):
                await router.embedding.embed_query("q")
        assert not router.embedding.breakers["openai_embedding"].available
        vectors = await router.embedding.embed_documents(["a", "b"])
        assert len(vectors) == 2

    asyncio.run(run())
