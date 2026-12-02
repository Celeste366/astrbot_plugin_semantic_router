from astrbot.api import FunctionTool, ToolSet
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_context import AstrAgentContext
from ..constants import META_NAME, TURN_KEY
from ..contracts import RouterMode

DEFAULT_DESCRIPTION = "按能力描述查找并启用本轮可用的附加工具或技能。"


def build_search_tools_description(allowed_ids, resident_ids, docs) -> str:
    groups: dict[str, set[str]] = {}
    for rid in allowed_ids - set(resident_ids):
        if (doc := docs.get(rid)) is not None:
            groups.setdefault(doc.origin or "AstrBot", set()).add(doc.name)
    if not groups:
        return DEFAULT_DESCRIPTION
    overview = "、".join(
        f"{origin}({', '.join(sorted(names)[:2])})"
        for origin, names in sorted(groups.items())
    )
    if len(overview) > 360:
        overview = overview[:359] + "…"
    return (
        f"{DEFAULT_DESCRIPTION}能力概览：{overview}。"
        "当前仅挂载常驻工具；若用户需求涉及上述或其他未挂载能力，"
        "请先调用本工具搜索启用，切勿直接回复缺少该功能。"
    )


class SearchToolsMetaTool(FunctionTool):
    def __init__(self, engine, description: str | None = None):
        super().__init__(
            name=META_NAME,
            description=DEFAULT_DESCRIPTION if description is None else description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "需要的能力或要完成的动作",
                    }
                },
                "required": ["query"],
            },
        )
        self.engine = engine

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs):
        event = context.context.event
        state = event.get_extra(TURN_KEY)
        query = kwargs.get("query")
        if (
            state is None
            or state.pool.umo != event.unified_msg_origin
            or state.settings.router_mode
            not in (RouterMode.ACTIVE, RouterMode.ON_DEMAND)
        ):
            return "当前轮次没有可用的工具发现状态。"
        if not isinstance(query, str) or not query.strip():
            return "请描述需要查找的能力。"

        def attach(tools):
            # 4.30 移除了全局 _ACTIVE_AGENT_RUNNERS。pipeline 把本轮活着的
            # ProviderRequest 放在 event extra "provider_request" 里，runner
            # 每一轮都从它读 func_tool（见 _func_tool_for_provider），且
            # ContextWrapper.tools 与它是同一对象，改这里即时生效。
            live_req = event.get_extra("provider_request") or state.request
            if live_req is not state.request:
                return False
            runner_event = getattr(getattr(context, "context", None), "event", None)
            if runner_event is not event:
                return False
            func_tool = getattr(live_req, "func_tool", None)
            if func_tool is None:
                return False
            for tool in tools:
                func_tool.add_tool(tool)
            # NOTE: skills_like 模式下 runner 会缓存 light/param 派生集，
            # 若缓存已建，新工具只进执行集、不进本轮展示给模型的 schema。
            # 该模式要完整支持，需等核心提供轮中挂载工具的官方 API。
            return True

        return await self.engine.progressive_search(state, query.strip()[:600], attach)
