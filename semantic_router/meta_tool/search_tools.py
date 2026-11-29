from astrbot.api import FunctionTool, ToolSet
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_context import AstrAgentContext
from astrbot.core.pipeline.process_stage.follow_up import _ACTIVE_AGENT_RUNNERS

from ..constants import META_NAME, TURN_KEY
from ..contracts import RouterMode


class SearchToolsMetaTool(FunctionTool):
    def __init__(self, engine):
        super().__init__(
            name=META_NAME,
            description="按能力描述查找并启用本轮可用的附加工具或技能。",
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
            or state.settings.router_mode != RouterMode.ACTIVE
        ):
            return "当前轮次没有可用的工具发现状态。"
        if not isinstance(query, str) or not query.strip():
            return "请描述需要查找的能力。"

        def attach(tools):
            runner = _ACTIVE_AGENT_RUNNERS.get(event.unified_msg_origin)
            if runner is not None:
                runner_context = getattr(
                    getattr(runner, "run_context", None), "context", None
                )
                if (
                    runner.req is not state.request
                    or getattr(runner_context, "event", event) is not event
                ):
                    return False
            raw = getattr(runner, "_skill_like_raw_tool_set", None)
            if (
                getattr(runner, "tool_schema_mode", "full") == "skills_like"
                and raw is not None
            ):
                all_forms = [
                    (
                        tool,
                        ToolSet([tool]).get_light_tool_set().tools[0],
                        ToolSet([tool]).get_param_only_tool_set().tools[0],
                    )
                    for tool in tools
                ]
                params = getattr(runner, "_tool_schema_param_set", None)
                for tool, light, param in all_forms:
                    raw.add_tool(tool)
                    runner.req.func_tool.add_tool(light)
                    if params is not None:
                        params.add_tool(param)
            else:
                for tool in tools:
                    state.request.func_tool.add_tool(tool)
            return True

        return await self.engine.progressive_search(state, query.strip()[:600], attach)
