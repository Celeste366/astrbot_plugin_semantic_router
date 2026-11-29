"""WebUI backend handlers, all delegated to ``RouterFacadeProtocol``.

All imports from ``astrbot.api.web`` are optional at test time: a small
request/response shim keeps this module unit-testable outside AstrBot.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from functools import wraps
from typing import Any

from ..contracts import (
    ManualEnrichment,
    PromptFragment,
    ResourcePolicy,
    RouterFacadeProtocol,
)

try:  # pragma: no cover - exercised only inside a real AstrBot host
    from astrbot.api.web import error_response, json_response, request

    _ASTRBOT_WEB_AVAILABLE = True

    def _ok(data: Any) -> Any:
        """Adapt json_response across host signature variants."""
        try:
            return json_response(data)
        except TypeError:
            return json_response(data=data)

    def _err(message: str, code: int = 400) -> Any:
        """Adapt error_response without assuming its keyword names."""
        try:
            return error_response(message, code)
        except TypeError:
            try:
                return error_response(message, status_code=code)
            except TypeError:
                return error_response(message)
except Exception:  # pragma: no cover - fallback used by offline unit tests
    _ASTRBOT_WEB_AVAILABLE = False

    class _FallbackRequest:
        """Minimal stand-in mirroring ``request.query`` / ``await request.json()``."""

        def __init__(self) -> None:
            self.query: dict[str, Any] = {}
            self._body: Any = {}

        async def json(self) -> Any:
            return self._body

    request = _FallbackRequest()  # type: ignore[assignment]

    def _ok(data: Any, status: int = 200) -> dict[str, Any]:  # type: ignore[misc]
        return {"status": "ok", "code": 0, "data": data, "http_status": status}

    def _err(message: str, status: int = 400) -> dict[str, Any]:  # type: ignore[misc]
        return {"status": "error", "code": status, "message": str(message),
                "http_status": status}


def set_fallback_request(
    *, query: Mapping[str, Any] | None = None, body: Any = None
) -> None:
    """Test helper: seed the fallback request object used by offline tests."""
    if _ASTRBOT_WEB_AVAILABLE:
        return
    request.query = dict(query or {})  # type: ignore[attr-defined]
    request._body = {} if body is None else body  # type: ignore[attr-defined]


def _to_dict(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _query_value(name: str, default: Any = None) -> Any:
    query = getattr(request, "query", {}) or {}
    if hasattr(query, "get"):
        return query.get(name, default)
    return default


def _query_int(name: str, default: int) -> int:
    try:
        return int(_query_value(name, default))
    except (TypeError, ValueError):
        return default


def _query_bool(name: str, default: bool = False) -> bool:
    value = _query_value(name, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


async def _json_body() -> dict[str, Any]:
    body = await request.json()
    return dict(body) if isinstance(body, Mapping) else {}


def _safe(handler: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(handler)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await handler(*args, **kwargs)
        except Exception as exc:  # never leak tracebacks to the browser
            return _err(str(exc), 500)

    return wrapper


def register_webui_routes(
    context: Any, plugin_name: str, facade: RouterFacadeProtocol
) -> None:
    """Register every console endpoint on the AstrBot WebAPI context."""

    @_safe
    async def overview() -> Any:
        return _ok(facade.get_overview_payload())

    @_safe
    async def list_resources() -> Any:
        resources = facade.list_indexed_resources()
        payload = [_to_dict(item) for item in resources]
        return _ok({"resources": payload, "total": len(payload)})

    @_safe
    async def override_resource() -> Any:
        body = await _json_body()
        resource_id = str(body.get("resource_id", "")).strip()
        if not resource_id:
            return _err("resource_id is required", 400)
        try:
            policy = ResourcePolicy(str(body.get("policy", "auto")))
        except ValueError:
            policy = ResourcePolicy.AUTO
        enrichment = ManualEnrichment(
            policy=policy,
            aliases=list(body.get("aliases", ()) or ()),
            use_cases=list(body.get("use_cases", ()) or ()),
            custom_desc=str(body.get("custom_desc", "") or ""),
            depends_on=list(body.get("depends_on", ()) or ()),
            bound_prompt_ids=list(body.get("bound_prompt_ids", ()) or ()),
        )
        updated = await facade.update_resource_override(resource_id, enrichment)
        if updated is None:
            return _err(f"resource not found: {resource_id}", 404)
        return _ok({"resource": _to_dict(updated)})

    @_safe
    async def reindex() -> Any:
        body = await _json_body()
        return _ok(
            await facade.trigger_reindex(force_full=bool(body.get("force_full", False)))
        )

    @_safe
    async def get_settings() -> Any:
        return _ok(facade.get_settings_dict())

    @_safe
    async def save_settings() -> Any:
        return _ok(await facade.save_settings_dict(await _json_body()))

    @_safe
    async def list_prompts() -> Any:
        prompts = await facade.list_prompts()
        return _ok({"prompts": [_to_dict(p) for p in prompts]})

    @_safe
    async def save_prompt() -> Any:
        body = await _json_body()
        fragment_id = str(body.get("fragment_id", "")).strip()
        if not fragment_id:
            return _err("fragment_id is required", 400)
        fragment = PromptFragment(
            fragment_id=fragment_id,
            source_plugin=str(body.get("source_plugin", "") or ""),
            title=str(body.get("title", "") or ""),
            content=str(body.get("content", "") or ""),
            bind_resources=list(body.get("bind_resources", ()) or ()),
            always_keep=bool(body.get("always_keep", False)),
            enabled=bool(body.get("enabled", True)),
            priority=int(body.get("priority", 0) or 0),
            updated_at=float(body.get("updated_at", 0.0) or 0.0),
        )
        return _ok({"prompt": _to_dict(await facade.save_prompt(fragment))})

    @_safe
    async def delete_prompt() -> Any:
        body = await _json_body()
        fragment_id = str(body.get("fragment_id", "")).strip()
        if not fragment_id:
            return _err("fragment_id is required", 400)
        return _ok({"deleted": await facade.remove_prompt(fragment_id)})

    @_safe
    async def playground() -> Any:
        body = await _json_body()
        contexts: Sequence[Mapping[str, Any]] = list(body.get("contexts", ()) or ())
        result = await facade.dry_run_playground(
            prompt=str(body.get("prompt", "") or ""),
            contexts=contexts,
            umo=str(body.get("umo", "playground:session") or "playground:session"),
        )
        return _ok(result)

    @_safe
    async def traces() -> Any:
        rows = await facade.query_recent_traces(
            limit=_query_int("limit", 50),
            offset=_query_int("offset", 0),
            umo=_query_value("umo"),
            degraded_only=_query_bool("degraded_only"),
        )
        return _ok({"traces": list(rows), "count": len(rows)})

    @_safe
    async def calibrate() -> Any:
        body = await request.json()
        rows = body.get("rows", ()) if isinstance(body, Mapping) else body
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            return _err("rows must be a list", 400)
        return _ok(await facade.calibrate_thresholds(rows))

    endpoints: tuple[tuple[str, Callable[..., Any], list[str], str], ...] = (
        ("overview", overview, ["GET"], "路由插件总览与 Provider 状态"),
        ("resources", list_resources, ["GET"], "列出已索引资源"),
        ("resources/override", override_resource, ["POST"], "更新资源人工覆盖策略"),
        ("reindex", reindex, ["POST"], "触发增量/全量重建索引"),
        ("settings", get_settings, ["GET"], "读取路由配置"),
        ("settings/save", save_settings, ["POST"], "保存路由配置"),
        ("prompts", list_prompts, ["GET"], "列出提示词片段"),
        ("prompts/save", save_prompt, ["POST"], "保存提示词片段"),
        ("prompts/delete", delete_prompt, ["POST"], "删除提示词片段"),
        ("playground", playground, ["POST"], "交互式路由干跑"),
        ("traces", traces, ["GET"], "查询历史决策轨迹"),
        ("calibrate", calibrate, ["POST"], "JSONL 阈值网格校准"),
    )
    for subpath, handler, methods, desc in endpoints:
        context.register_web_api(f"/{plugin_name}/{subpath}", handler, methods, desc)
