"""Agent B: every WebUI endpoint delegates to RouterFacadeProtocol."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_router.contracts import (  # noqa: E402
    ManualEnrichment,
    PromptFragment,
    ResourceDocument,
    ResourceKind,
    ResourcePolicy,
    RouterFacadeProtocol,
)
from semantic_router.webui import register_webui_routes  # noqa: E402
from semantic_router.webui import routes as routes_module  # noqa: E402

PLUGIN = "astrbot_plugin_semantic_router"


class FakeContext:
    def __init__(self) -> None:
        self.routes: dict[str, tuple[Any, list[str], str]] = {}

    def register_web_api(self, path: str, handler: Any, methods: list[str], desc: str) -> None:
        self.routes[path] = (handler, methods, desc)


class FakeFacade:
    def __init__(self) -> None:
        self.doc = ResourceDocument(
            resource_id="tool:alpha", kind=ResourceKind.TOOL, name="alpha",
            origin="demo", description="demo tool", parameters_summary="x: int",
            embedding_text="demo tool", content_hash="hash",
        )
        self.prompt = PromptFragment(
            fragment_id="frag-1", source_plugin="demo", title="标题",
            content="内容", bind_resources=["tool:alpha"],
        )
        self.calls: list[str] = []
        self.override: ManualEnrichment | None = None
        self.saved_settings: Mapping[str, Any] | None = None
        self.saved_prompt: PromptFragment | None = None
        self.deleted: str | None = None
        self.playground_kwargs: dict[str, Any] = {}
        self.trace_kwargs: dict[str, Any] = {}
        self.benchmark_rows: Sequence[Mapping[str, Any]] | None = None

    def get_overview_payload(self) -> dict[str, Any]:
        self.calls.append("overview")
        return {"router_mode": "active", "indexed_resources": 1}

    def list_indexed_resources(self) -> list[ResourceDocument]:
        self.calls.append("resources")
        return [self.doc]

    async def update_resource_override(self, resource_id: str,
                                       enrichment: ManualEnrichment):
        self.calls.append("override")
        self.override = enrichment
        if resource_id != self.doc.resource_id:
            return None
        self.doc.enrichment = enrichment
        return self.doc

    async def trigger_reindex(self, force_full: bool = False) -> dict[str, Any]:
        self.calls.append("reindex")
        return {"force_full": force_full, "queued": True}

    def get_settings_dict(self) -> dict[str, Any]:
        self.calls.append("get_settings")
        return {"final_top_k": 10, "low_threshold": 0.18}

    async def save_settings_dict(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append("save_settings")
        self.saved_settings = updates
        return {"ok": True, "updates": dict(updates)}

    async def list_prompts(self) -> list[PromptFragment]:
        self.calls.append("prompts")
        return [self.prompt]

    async def save_prompt(self, fragment: PromptFragment) -> PromptFragment:
        self.calls.append("save_prompt")
        self.saved_prompt = fragment
        return fragment

    async def remove_prompt(self, fragment_id: str) -> bool:
        self.calls.append("delete_prompt")
        self.deleted = fragment_id
        return True

    async def dry_run_playground(self, *, prompt: str,
                                 contexts: Sequence[Mapping[str, Any]] = (),
                                 umo: str = "playground:session") -> dict[str, Any]:
        self.calls.append("playground")
        self.playground_kwargs = {"prompt": prompt, "contexts": list(contexts), "umo": umo}
        return {"candidates": [], "selected": []}

    async def query_recent_traces(self, *, limit: int = 50, offset: int = 0,
                                  umo: str | None = None,
                                  degraded_only: bool = False) -> list[dict[str, Any]]:
        self.calls.append("traces")
        self.trace_kwargs = {"limit": limit, "offset": offset, "umo": umo,
                             "degraded_only": degraded_only}
        return [{"request_id": "r1"}]

    async def calibrate_thresholds(self, benchmark_rows: Sequence[Mapping[str, Any]]):
        self.calls.append("calibrate")
        self.benchmark_rows = benchmark_rows
        return {"recommended": {"low_threshold": 0.18}, "rows": len(benchmark_rows)}


def test_facade_mock_satisfies_protocol() -> None:
    assert isinstance(FakeFacade(), RouterFacadeProtocol)


def test_real_host_response_signature_variants(monkeypatch) -> None:
    """The real AstrBot error_response may accept fewer args / different kwargs."""
    import importlib.util
    import types

    def load_with_host(json_response, error_response):
        host = types.ModuleType("astrbot.api.web")
        host.request = object()
        host.json_response = json_response
        host.error_response = error_response
        for name in ("astrbot", "astrbot.api"):
            package = types.ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, name, package)
        monkeypatch.setitem(sys.modules, "astrbot.api.web", host)
        spec = importlib.util.spec_from_file_location(
            "semantic_router.webui._routes_host_probe",
            Path(routes_module.__file__),
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        assert module._ASTRBOT_WEB_AVAILABLE is True
        return module

    strict = load_with_host(
        lambda data: {"data": data},
        lambda message: {"error": message},  # single positional arg only
    )
    assert strict._ok({"a": 1}) == {"data": {"a": 1}}
    assert strict._err("boom", 500) == {"error": "boom"}

    def keyword_only_error(message, *, status_code=400):
        return {"error": message, "code": status_code}

    keyword_only = load_with_host(
        lambda data: {"data": data},
        keyword_only_error,  # forces the status_code= fallback path
    )
    assert keyword_only._err("boom", 500) == {"error": "boom", "code": 500}


def test_registered_paths_and_methods() -> None:
    context = FakeContext()
    register_webui_routes(context, PLUGIN, FakeFacade())
    expected = {
        "overview": ["GET"], "resources": ["GET"],
        "resources/override": ["POST"], "reindex": ["POST"],
        "settings": ["GET"], "settings/save": ["POST"],
        "prompts": ["GET"], "prompts/save": ["POST"],
        "prompts/delete": ["POST"], "playground": ["POST"],
        "traces": ["GET"], "calibrate": ["POST"],
    }
    assert set(context.routes) == {f"/{PLUGIN}/{p}" for p in expected}
    for subpath, methods in expected.items():
        handler, registered_methods, desc = context.routes[f"/{PLUGIN}/{subpath}"]
        assert callable(handler)
        assert registered_methods == methods
        assert desc


def call(context: FakeContext, subpath: str, *, query: dict[str, Any] | None = None,
         body: Any = None) -> dict[str, Any]:
    import json as _json
    from types import SimpleNamespace

    handler = context.routes[f"/{PLUGIN}/{subpath}"][0]
    if getattr(routes_module, "_ASTRBOT_WEB_AVAILABLE", False):
        from astrbot.api.web import bind_request_context

        async def _json_body(default: Any = None) -> Any:
            return {} if body is None else body

        req_proxy = SimpleNamespace(
            query=dict(query or {}),
            json=_json_body,
        )
        with bind_request_context(req_proxy):  # type: ignore[arg-type]
            raw_resp = asyncio.run(handler())
        if isinstance(raw_resp, dict):
            return raw_resp
        payload = _json.loads(raw_resp.body.decode("utf-8"))
        if raw_resp.status_code >= 400:
            return {"status": "error", "code": raw_resp.status_code, **payload}
        return {"status": "ok", "code": 0, "data": payload}

    routes_module.set_fallback_request(query=query, body=body)
    return asyncio.run(handler())


def test_all_endpoint_handlers() -> None:
    facade = FakeFacade()
    context = FakeContext()
    register_webui_routes(context, PLUGIN, facade)

    response = call(context, "overview")
    assert response["status"] == "ok" and response["data"]["router_mode"] == "active"

    response = call(context, "resources")
    assert response["data"]["total"] == 1
    assert response["data"]["resources"][0]["resource_id"] == "tool:alpha"

    response = call(context, "resources/override", body={
        "resource_id": "tool:alpha", "policy": "always_keep",
        "aliases": ["阿尔法"], "use_cases": ["演示"],
    })
    assert response["status"] == "ok"
    assert facade.override is not None
    assert facade.override.policy is ResourcePolicy.ALWAYS_KEEP
    assert facade.override.aliases == ["阿尔法"]
    missing = call(context, "resources/override", body={})
    assert missing["status"] == "error" and missing["code"] == 400

    response = call(context, "reindex", body={"force_full": True})
    assert response["data"] == {"force_full": True, "queued": True}

    assert call(context, "settings")["data"]["final_top_k"] == 10
    response = call(context, "settings/save", body={"final_top_k": 5})
    assert response["data"]["ok"] is True and facade.saved_settings == {"final_top_k": 5}

    response = call(context, "prompts")
    assert response["data"]["prompts"][0]["fragment_id"] == "frag-1"
    response = call(context, "prompts/save", body={
        "fragment_id": "frag-2", "title": "新片段", "content": "内容",
        "bind_resources": ["tool:alpha"], "priority": 3,
    })
    assert response["data"]["prompt"]["fragment_id"] == "frag-2"
    assert facade.saved_prompt is not None and facade.saved_prompt.priority == 3
    assert call(context, "prompts/save", body={})["code"] == 400
    assert call(context, "prompts/delete", body={"fragment_id": "frag-2"})["data"] == {"deleted": True}
    assert facade.deleted == "frag-2"

    response = call(context, "playground", body={
        "prompt": "继续", "contexts": [{"role": "user", "content": "刚才那个视频"}],
    })
    assert response["data"]["candidates"] == []
    assert facade.playground_kwargs["prompt"] == "继续"
    assert facade.playground_kwargs["contexts"][0]["content"] == "刚才那个视频"

    response = call(context, "traces", query={
        "limit": "2", "offset": "1", "degraded_only": "true", "umo": "u1",
    })
    assert response["data"]["count"] == 1
    assert facade.trace_kwargs == {
        "limit": 2, "offset": 1, "umo": "u1", "degraded_only": True,
    }

    response = call(context, "calibrate", body={
        "rows": [{"is_chat_only": True, "expected_ids": [], "candidate_scores": []}]
    })
    assert response["data"]["rows"] == 1
    assert facade.benchmark_rows is not None
    assert call(context, "calibrate", body={"rows": "bad"})["code"] == 400
