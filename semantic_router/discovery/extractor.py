import json
import re
from uuid import uuid4

from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.handoff import HandoffTool
from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.skills.skill_manager import SkillManager, build_skills_prompt
from astrbot.core.star.star import star_map
from astrbot.core.astr_agent_runtime.tools.cron_tools import FutureTaskTool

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


def tool_identity(tool):
    raw = getattr(tool, "_wrapped", tool)
    if isinstance(raw, MCPTool):
        server = raw.mcp_server_name or "unknown"
        return f"mcp:{server}:{tool.name}", ResourceKind.MCP_TOOL, server
    if isinstance(raw, HandoffTool):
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
        estimate(
            json.dumps(schema, ensure_ascii=False)
            + (tool.description or "")
            + tool.name
        ),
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


def discover(context):
    manager = context.get_llm_tool_manager()
    handoffs = getattr(context.subagent_orchestrator, "handoffs", ()) or ()
    tools = [*manager.func_list, *manager.iter_builtin_tools(), *handoffs]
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


def snapshot(event, req, skills, baseline):
    tools = {}
    names = {}
    protected = set()
    prompt = req.system_prompt or ""
    wake = any(marker in prompt for marker in WAKE_MARKERS)
    for tool in getattr(req.func_tool, "tools", ()) or ():
        rid = tool_identity(tool)[0]
        tools[rid] = tool
        names[tool.name] = rid
        if wake and (
            tool.name == "send_message_to_user"
            or isinstance(getattr(tool, "_wrapped", tool), FutureTaskTool)
        ):
            protected.add(rid)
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
        initial_estimated_tokens=estimate(prompt)
        + sum(
            estimate(
                json.dumps(t.parameters or {}, ensure_ascii=False)
                + t.name
                + (t.description or "")
            )
            for t in tools.values()
        ),
    )
