import importlib
import inspect
import json
import re
from collections.abc import Mapping
from uuid import uuid4

from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.handoff import HandoffTool
from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.astr_agent_runtime.tools.cron_tools import FutureTaskTool
from astrbot.core.skills.skill_manager import SkillManager, build_skills_prompt
from astrbot.core.star.star import star_map

try:
    from astrbot.core.astr_agent_runtime.tools.subagent import SUBAGENT_TOOL_NAMES
except ImportError:
    SUBAGENT_TOOL_NAMES = frozenset()

from ..constants import META_NAME, WAKE_MARKERS
from ..contracts import (
    ManualEnrichment,
    ResourceDocument,
    ResourceKind,
    TurnAllowedPool,
)
from ..prompt_router.rewriter import INLINE, SKILLS_BLOCK
from .hasher import content_hash

SKILL_ENTRY = re.compile(r"^- \*\*(.+?)\*\*: .*\n  File: `([^`\n]+)`", re.M)
COUNTER = EstimateTokenCounter()


def estimate(text):
    return COUNTER._estimate_tokens(text)


def estimate_tool_tokens(tool):
    return estimate(
        json.dumps(tool.parameters or {}, ensure_ascii=False)
        + tool.name
        + (tool.description or "")
    )


def tool_identity(tool):
    raw = getattr(tool, "_wrapped", tool)
    if isinstance(raw, MCPTool):
        server = raw.mcp_server_name or "unknown"
        raw_name = getattr(getattr(raw, "mcp_tool", None), "name", None) or tool.name
        return f"mcp:{server}:{raw_name}", ResourceKind.MCP_TOOL, server
    if isinstance(raw, HandoffTool) or tool.name in SUBAGENT_TOOL_NAMES:
        return f"subagent:{tool.name}", ResourceKind.SUBAGENT, "AstrBot"
    module = getattr(raw, "handler_module_path", None)
    origin = getattr(star_map.get(module), "name", None) or module or "AstrBot"
    return f"tool:{tool.name}", ResourceKind.TOOL, origin


def tool_document(tool, enrichments, profile):
    rid, kind, origin = tool_identity(tool)
    schema = tool.parameters or {}
    params = ", ".join(
        f"{name}: {str(prop.get('description', ''))[:80]}"
        if isinstance(prop, dict)
        else name
        for name, prop in schema.get("properties", {}).items()
    )
    return document(
        rid,
        kind,
        tool.name,
        origin,
        tool.description or "",
        params,
        estimate_tool_tokens(tool),
        getattr(tool, "active", True),
        enrichments,
        profile,
    )


def skill_document(skill, enrichments, profile):
    return document(
        f"skill:{skill.name}",
        ResourceKind.SKILL,
        skill.name,
        skill.plugin_name or skill.source_label,
        skill.description or "",
        "",
        estimate(build_skills_prompt([skill])),
        skill.active,
        enrichments,
        profile,
    )


def document(
    rid, kind, name, origin, desc, params, tokens, active, enrichments, profile
):
    enrichment = enrichments.get(rid, ManualEnrichment())
    semantic_text = "\n".join(
        filter(
            None,
            (
                kind.value,
                name,
                origin,
                desc,
                enrichment.custom_desc,
                ", ".join(enrichment.aliases),
                "; ".join(enrichment.use_cases),
                params,
            ),
        )
    )
    return ResourceDocument(
        rid,
        kind,
        name,
        origin,
        desc,
        params,
        semantic_text,
        content_hash(semantic_text, profile),
        tokens,
        active,
        enrichment,
    )


_BUILTIN_TOOL_MODULES = (
    "astrbot.core.astr_agent_runtime.tools.cron_tools",
    "astrbot.core.astr_agent_runtime.tools.message_tools",
    "astrbot.core.astr_agent_runtime.tools.web_search_tools",
    "astrbot.core.astr_agent_runtime.tools.knowledge_base_tools",
    "astrbot.core.astr_agent_runtime.tools.computer_tools",
    "astrbot.core.astr_agent_runtime.tools.subagent",
)


def _discover_runtime_builtin_tools():
    try:
        from astrbot.core.agent.tool import FunctionTool
    except ImportError:
        return []
    seen = {}
    for module_name in _BUILTIN_TOOL_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                obj is not FunctionTool
                and issubclass(obj, FunctionTool)
                and not inspect.isabstract(obj)
            ):
                try:
                    inst = obj()
                except Exception:
                    continue
                name = getattr(inst, "name", "")
                if name and name not in seen:
                    seen[name] = inst
    return list(seen.values())


def discover(context):
    manager = context.get_llm_tool_manager()
    orchestrator = getattr(context, "subagent_orchestrator", None)
    handoffs = getattr(orchestrator, "handoffs", ()) or ()
    iter_builtin = getattr(manager, "iter_builtin_tools", None)
    builtins = (
        list(iter_builtin())
        if callable(iter_builtin)
        else _discover_runtime_builtin_tools()
    )
    tools = [*manager.func_list, *builtins, *handoffs]
    return [
        tool for tool in tools if tool.name != META_NAME
    ], SkillManager().list_skills(active_only=False)


def visible_skills(prompt, skills):
    section = SKILLS_BLOCK.search(INLINE.sub("", prompt))
    if not section:
        return {}
    entries = set(SKILL_ENTRY.findall(section[0]))
    result = {}
    for skill in skills:
        if skill.active and entries.intersection(
            SKILL_ENTRY.findall(build_skills_prompt([skill]))
        ):
            result[f"skill:{skill.name}"] = skill
    return result


def snapshot(
    event, req, skills, baseline, *, known_tokens: Mapping[str, int] | None = None
):
    tools = {}
    names = {}
    protected = set()
    prompt = req.system_prompt or ""
    wake = any(marker in prompt for marker in WAKE_MARKERS)
    subagent_wakeup = event.get_extra("_subagent_wakeup")
    for tool in getattr(req.func_tool, "tools", ()) or ():
        rid, kind, _ = tool_identity(tool)
        tools[rid] = tool
        names[tool.name] = rid
        if (subagent_wakeup and kind == ResourceKind.SUBAGENT) or (
            wake
            and (
                tool.name == "send_message_to_user"
                or isinstance(getattr(tool, "_wrapped", tool), FutureTaskTool)
            )
        ):
            protected.add(rid)
    initial_tokens = estimate(prompt)
    for rid, tool in tools.items():
        tokens = known_tokens.get(rid) if known_tokens is not None else None
        initial_tokens += (
            tokens if isinstance(tokens, int) else estimate_tool_tokens(tool)
        )
    shown = visible_skills(prompt, skills)
    cid = (
        getattr(getattr(req, "conversation", None), "cid", None) or req.session_id or ""
    )
    return TurnAllowedPool(
        event.unified_msg_origin,
        str(cid),
        uuid4().hex,
        set(tools) | set(shown),
        tools,
        names,
        shown,
        protected_resource_ids=protected,
        baseline_system_prompt=baseline,
        initial_estimated_tokens=initial_tokens,
    )
