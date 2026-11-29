# AGENT.md — `astrbot_plugin_semantic_router` Deployment & Operations Guide

This document is written specifically for AI coding and deployment agents responsible for installing, upgrading, configuring, verifying, or troubleshooting **`astrbot_plugin_semantic_router`** on an **AstrBot (`>=4.29.4,<5`)** host.

> **Security Rule**: Never hardcode or commit API keys, SSH passwords, dashboard JWT secrets, or private host IPs/tokens into this repository or plugin config files. Always read runtime credentials dynamically from the target AstrBot environment or user-supplied secure inputs, and delete temporary staging files after deployment.

---

## 1. Plugin Overview & Architecture

- **Plugin ID**: `astrbot_plugin_semantic_router` (`Display Name`: `Semantic Router`, `Version`: `v0.1.0`)
- **Repository**: `https://github.com/Celeste366/astrbot_plugin_semantic_router`
- **Target Host**: AstrBot `>=4.29.4,<5` (zero extra `pip` dependencies; reuses libraries bundled with AstrBot v4.29.4 such as `numpy`, `aiosqlite`, `httpx`, `pytest`).
- **Core Pipeline**:
  1. **Resource Discovery (`semantic_router/discovery/`)**: Automatically indexes registered LLM `tool`, `mcp_tool`, `skill`, and `subagent` resources.
  2. **Hybrid Recall (`semantic_router/retrieval/`)**: Dense vector search (`SQLite` BLOB float32 + `NumPy`) fused with BM25 lexical retrieval via weighted Reciprocal Rank Fusion (`wRRF`).
  3. **Semantic Rerank (`semantic_router/rerank/`)**: Cross-encoder scoring via AstrBot native `rerank` providers, with three-zone selection (`low_threshold`, `gray_keep_threshold`, `high_threshold`, `dropoff_ratio`).
  4. **Optional Decision Refinement (`semantic_router/decision/`)**: Invokes AstrBot native `decision` provider in `gray_zone` or `always` mode (`off` by default).
  5. **Policy, Sticky Session & Meta-Tool (`semantic_router/policy/`, `semantic_router/meta_tool/`)**: Applies `always_keep`, blacklist/whitelist overrides, dependency completion (`astrbot_file_read_tool` etc.), per-conversation sticky tools, and progressive discovery via `search_tools`. In default `on_demand` mode, layer-1 tools stay static (`always_keep` / protected + `search_tools`) with an ordered sticky tail (`(seq, last_turn)`), keeping tool order and `system_prompt` prefix cache-friendly across turns.
  6. **Prompt Routing (`semantic_router/prompt_router/`)**: Preserves core persona baseline captured at `on_llm_request(priority=999)` and dynamically prunes/injects plugin-bound prompt fragments at `priority=-999` (skipped in `on_demand` mode to keep `system_prompt` static for KV Cache).
  7. **Observability & WebUI (`semantic_router/observability/`, `semantic_router/webui/`, `views/console/`)**: Async batched SQLite trace recording, grid-search threshold calibrator, and AstrBot Dashboard Console page (`pages: ["console"]`).

---

## 2. Repository Structure

```text
astrbot_plugin_semantic_router/
├── main.py                        # Star subclass SemanticRouterPlugin, hooks, /srouter commands
├── metadata.yaml                  # Plugin metadata (name, version, astrbot_version, repo)
├── _conf_schema.json              # Native AstrBot plugin config schema (20 UI-exposed keys)
├── requirements.txt               # Empty/comment-only (uses AstrBot v4.29.4 bundled packages)
├── DESIGN_SPEC.md                 # Full technical architecture and design specification
├── agent.md                       # This AI deployment & verification manual
├── views/console/                 # WebUI console static assets (index.html, style.css, app.js)
├── semantic_router/
│   ├── api.py                     # Inter-plugin API (register_prompt_fragment / enrichment)
│   ├── config.py                  # DEFAULTS, validation, SettingsStore (native + detail_settings.json)
│   ├── constants.py               # PLUGIN_NAME, META_NAME ("search_tools"), hook state keys
│   ├── contracts.py               # Dataclasses, enums, RouterFacadeProtocol
│   ├── engine.py                  # SemanticRouterEngine orchestration & dry_run_playground
│   ├── discovery/                 # Resource collector & dependency extractor
│   ├── retrieval/                 # Tokenizer, QueryBuilder, HybridRetriever (dense + BM25 + wRRF)
│   ├── rerank/                    # SemanticReranker & 3-zone cutoff policy
│   ├── decision/                  # Optional DecisionRefiner (batching + context budget)
│   ├── policy/                    # Selector, overrides, per-conversation SessionSticky
│   ├── meta_tool/                 # `search_tools` progressive discovery wrapper
│   ├── prompt_router/             # Tagged prompt fragment injection & pruning
│   ├── providers/                 # NativeBackend adapters + per-provider CircuitBreaker
│   ├── storage/                   # Persistent WAL SQLiteStore (`router.db`) & vector cache
│   ├── observability/             # TraceRecorder async batch worker & threshold Calibrator
│   └── webui/                     # AstrBot WebAPI route handlers (`/api/plug/astrbot_plugin_semantic_router/*`)
└── tests/                         # 59 unit + integration + on_demand cache + frontend contract tests
```

---

## 3. Prerequisites & Compatibility Checks

Before deploying, inspect the target AstrBot environment:

1. **AstrBot Version**: Confirm host is `>=4.29.4,<5`.
2. **Native AstrBot Providers**:
   - **Embedding** (Required for semantic recall; falls back to BM25 if unavailable): Configure at least one `embedding` provider in AstrBot (for example `openai_embedding` with `Qwen/Qwen3-Embedding-8B`, dimension `4096`).
     - Vector cache keys are scoped by `embedding_profile` (`<provider_id>:<model>:<dim>`), so switching models or dimensions (e.g. `1024` → `4096`) automatically triggers clean re-embedding without dimension collisions.
   - **Rerank** (Recommended; falls back to `wRRF` if unavailable): Configure at least one `rerank` provider (for example `vllm_rerank` with `Qwen/Qwen3-VL-Reranker-8B`).
   - **Decision** (Optional; only used if `decision_mode` is `gray_zone` or `always`): Uses `decision_provider_id` or host `curr_decision_provider_inst`.
3. **Avoid Conflict with `astrbot_plugin_decision` (CRITICAL)**:
   - If `astrbot_plugin_decision` is installed and enabled on the target AstrBot instance, **disable its `tools_subagents_decision_enabled` option** (`false`) via AstrBot's plugin config API (`/api/v1/plugins/astrbot_plugin_decision/config` or Dashboard UI) and reload it.
   - Leaving both plugins filtering tools causes double-filtering and triggers `decision_conflict: true` in Semantic Router's `/overview` payload.

---

## 4. Deployment Procedures

### Option A: Package & Upload via AstrBot Dashboard API (Recommended for Live Instances)

Use this method when AstrBot is already running (handles extraction, old module unloading, dependency check, hook re-registration, and WebUI registration without restarting the container).

1. **Build a clean zip archive**:
   - Archive root MUST contain a single top-level directory named `astrbot_plugin_semantic_router/`.
   - **Exclude**: `.git/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.DS_Store`, `*.pyc`, and `tests/` (optional to exclude tests from runtime zip).
2. **Authenticate to AstrBot Dashboard**:
   - Obtain a Dashboard JWT either via `POST /api/auth/login` or, inside trusted container execution, mint HS256 using `dashboard.jwt_secret` from `<ASTRBOT_DATA_DIR>/cmd_config.json`.
   - **Gotcha**: `cmd_config.json` may contain a UTF-8 BOM (`\ufeff`); always open with `encoding="utf-8-sig"` in Python.
3. **Upload & Install**:
   - `POST /api/plugin/install-upload` with `multipart/form-data` field `file=@astrbot_plugin_semantic_router.zip` and `Authorization: Bearer <JWT>`.
   - Expect HTTP `200` and `{"status": "ok", ...}`.
4. **Delete temporary staging files** (`.zip` / helper scripts) from local `/tmp`, host `/tmp`, and container `/tmp`.

### Option B: Direct Placement / Git Clone + Reload

1. Clone or copy into `<ASTRBOT_DATA_DIR>/plugins/astrbot_plugin_semantic_router`:
   ```bash
   git clone https://github.com/Celeste366/astrbot_plugin_semantic_router.git \
     <ASTRBOT_DATA_DIR>/plugins/astrbot_plugin_semantic_router
   ```
   (Use HTTPS with an ephemeral token or SSH deploy key if pulling a private repository; do not leave credentials persisted in `.git/config` unless intended.)
2. Reload via Dashboard API `POST /api/plugin/reload` with `{"name": "astrbot_plugin_semantic_router"}` (or restart AstrBot).

### Persistent Runtime Data Location

Runtime state is stored outside the plugin code directory under `<ASTRBOT_DATA_DIR>/plugin_data/astrbot_plugin_semantic_router/`:
- `router.db`: SQLite database (WAL mode) containing indexed resources, `embedding_profile`-scoped float32 vectors, manual overrides, prompt fragments, and routing traces (capped at `max_traces=2000`).
- `detail_settings.json`: Advanced router parameters not exposed in `_conf_schema.json`.

Upgrading plugin code via Option A or `git pull` + reload preserves `plugin_data/astrbot_plugin_semantic_router/`.

---

## 5. Configuration Reference

### A. Native Schema (`_conf_schema.json`, stored in AstrBot plugin config)

| Key | Default | Valid Values / Notes |
|---|---|---|
| `router_mode` | `"on_demand"` | `"on_demand"` \| `"active"` \| `"shadow"` \| `"bypass"` (`on_demand` keeps pinned tools + `search_tools` + ordered sticky tail; `shadow` logs traces without mutating LLM tools) |
| `embedding_provider_id` | `""` | Empty = auto-select first available native embedding provider |
| `fallback_embedding_provider_ids` | `[]` | List of backup native embedding provider IDs |
| `rerank_provider_id` | `""` | Empty = auto-select first available native rerank provider |
| `fallback_rerank_provider_ids` | `[]` | List of backup native rerank provider IDs |
| `decision_mode` | `"off"` | `"off"` \| `"gray_zone"` \| `"always"` |
| `decision_provider_id` | `""` | Empty = use AstrBot `curr_decision_provider_inst` |
| `meta_tool_mode` | `"always"` | `"always"` \| `"conditional"` \| `"disabled"` (`search_tools` progressive discovery) |
| `always_keep_resources` | `[]` | List of resource names or IDs (e.g. `"tool:foo"` or `"foo"`) pinned in every turn |
| `vector_top_k` | `30` | Dense vector recall limit |
| `bm25_top_k` | `20` | BM25 keyword recall limit |
| `rerank_max_candidates` | `30` | Max fused candidates sent to reranker |
| `final_top_k` | `10` | Max selected business tools per turn (excluding `search_tools` / pinned) |
| `low_threshold` | `0.06` | Must satisfy `low_threshold <= gray_keep_threshold <= high_threshold` |
| `gray_keep_threshold` | `0.08` | Recall cutoff inside the gray zone (calibrated for `Qwen/Qwen3-VL-Reranker-8B`) |
| `high_threshold` | `0.20` | High-confidence cutoff |
| `dropoff_ratio` | `0.35` | Relative score cutoff against top candidate (`0.0`–`1.0`) |
| `decision_context_tokens` | `2048` | Max context tokens sent to Decision model |
| `decision_batch_size` | `16` | Batch size for Decision model |
| `ultimate_fallback_strategy` | `"keep_all"` | `"keep_all"` \| `"minimal_safe"` |

### B. Advanced Settings (`semantic_router/config.py` → `detail_settings.json`)

Manageable via `GET/POST /api/plug/astrbot_plugin_semantic_router/settings`:
- `embed_timeout_ms`: `2500` (online single-query embedding timeout; guarded by `CircuitBreaker`)
- `rerank_timeout_ms`: `2500` (online rerank timeout; guarded by `CircuitBreaker`)
- `decision_timeout_ms`: `1800` (see `RouterSettings` in `semantic_router/contracts.py`)
- `embed_index_timeout_ms`: `20000` (per-batch timeout for offline document indexing; **does not trip online `CircuitBreaker`**)
- `embed_index_batch_size`: `8` (batch size for `embed_documents`)
- `context_user_turns`: `2`
- `on_demand_sticky_turns`: `5` (`on_demand` sticky tool TTL in turns)
- `on_demand_sticky_max_keep`: `8` (max sticky tools appended in ordered tail in `on_demand` mode)
- `progressive_top_k`: `4` (max tools returned per `search_tools` invocation)

---

## 6. Post-Deployment Verification Checklist (Mandatory)

After deploying or updating the plugin, an AI agent MUST verify all 5 checks below before reporting success:

### Check 1 — Unit & Integration Test Suite (Staging / Container)
Run inside the AstrBot Python environment (temporary copy if excluding `tests/` from production plugin directory):
```bash
PYTHONPATH=/AstrBot pytest -v
```
All **59 tests** across `tests/test_agent_*.py`, `tests/test_integration_e2e.py`, and `tests/test_on_demand_cache.py` must pass (`59 passed, 0 failed` with `node` available on `PATH`). Remove any temporary test directory after execution.

### Check 2 — Plugin Registration & WebUI Console
Query `GET /api/v1/plugins` with `Authorization: Bearer <JWT>` and assert the `astrbot_plugin_semantic_router` entry has:
- `"activated": true`
- `"pages": ["console"]`

### Check 3 — Runtime Overview & Provider Health
Wait ~2–5 seconds after load for background indexing (note: hot reload fires `on_plugin_loaded`, which schedules debounced indexing with a 2s delay). Query:
- `GET /api/plug/astrbot_plugin_semantic_router/overview`

If `resource_count == 0` right after hot reload, trigger `POST /api/plug/astrbot_plugin_semantic_router/reindex` with `{}` and re-check `/overview`. Assert:
- `router_mode == "on_demand"` (or configured mode)
- `resource_count > 0`
- `embedding_profile` matches `<provider_id>:<model>:<dim>` (non-empty)
- `decision_conflict == false`
- Active `embedding` / `rerank` providers have `available == true` and `failures == 0`.

### Check 4 — Playground Dry-Run Smoke Tests
Query `POST /api/plug/astrbot_plugin_semantic_router/playground` with **JSON key `"prompt"`** (do NOT send `"query"` or `"message"`):

1. **Single-tool intent** (e.g., `{"prompt": "帮我查一下今天北京的天气"}`):
   - Assert relevant weather tool selected, `tokens_after << tokens_before`, `degraded_stages == []`.
2. **Multi-tool / MCP / dependency intent** (e.g., `{"prompt": "帮我看看这个B站视频讲了什么"}`):
   - Assert relevant Bilibili tools/MCP tools + dependencies selected, `degraded_stages == []`.
3. **Pure chitchat** (e.g., `{"prompt": "早安喵，今天好累啊"}`):
   - Assert zero business tools selected; only `tool:search_tools` remains if `meta_tool_mode == "always"`.

Re-check `/overview` after Playground tests to confirm provider `failures == 0`.

### Check 5 — Logs & Cleanliness
Inspect recent AstrBot logs (`docker logs --tail 50 astrbot` or host log file):
- Confirm `Plugin astrbot_plugin_semantic_router (v0.1.0) by yuanxia` loaded cleanly with no `ERROR` or unhandled tracebacks from `astrbot_plugin_semantic_router`.
- Confirm zero temporary staging files remain on host/container `/tmp`.

---

## 7. Interfaces for Automation & Other Plugins

### Admin Chat Commands (`main.py`)
- `/srouter status` — prints `/overview` JSON
- `/srouter test <sentence>` — dry-runs routing with current conversation history
- `/srouter reindex [force]` — runs incremental reindex (`force` resets vector cache for current profile)
- `/srouter mode <on_demand|active|shadow|bypass>` — switches `router_mode` live

### WebUI Backend Routes (`semantic_router/webui/routes.py`)
All routes are registered under `/api/plug/astrbot_plugin_semantic_router/`:
- `GET  /overview`
- `GET  /resources`
- `POST /resources/override`
- `POST /reindex`
- `GET  /settings`
- `POST /settings/save`
- `GET  /prompts`
- `POST /prompts/save`
- `POST /prompts/delete`
- `POST /playground` (expects `{"prompt": str, "contexts"?: list, "umo"?: str}`)
- `GET  /traces` (`limit`, `offset`, `umo`, `degraded_only`)
- `POST /calibrate` (expects `{"rows": [...]}` or JSON list of labeled benchmark samples)

### Inter-Plugin Python Hooks (`semantic_router/api.py`)
Other AstrBot plugins can register prompt fragments or resource enrichments without touching core router code:
- `register_prompt_fragment(fragment: PromptFragment) -> None`
- `register_resource_enrichment(resource_id: str, enrichment: ManualEnrichment) -> None`

---

## 8. Common Gotchas for AI Agents

1. **Empty `prompt` in `/playground`**: Sending `{"query": "..."}` or `{"message": "..."}` leaves `prompt=""`, which can cause upstream rerank APIs to error 3 times and trip the in-memory `CircuitBreaker` for 60s. Always use `{"prompt": "..."}`.
2. **UTF-8 BOM in `cmd_config.json`**: Python `json.load()` fails with `Unexpected UTF-8 BOM` unless opened with `encoding="utf-8-sig"`.
3. **Cloud Embedding/Rerank Latency Spikes**: Public cloud APIs (e.g., `Qwen3-Embedding-8B` / `Qwen3-VL-Reranker-8B`) occasionally exceed 1.0–1.5s; keep `embed_timeout_ms` / `rerank_timeout_ms` >= `2500` in `detail_settings.json` (and `embed_index_timeout_ms` >= `20000` for batch indexing).
4. **`astrbot_plugin_decision` Overlap**: Always check `decision_conflict` in `/overview`. Never leave `tools_subagents_decision_enabled: true` in `astrbot_plugin_decision` while Semantic Router is in `on_demand` or `active` mode.
5. **Re-calibration After Changing Reranker**: Threshold defaults (`0.06 / 0.08 / 0.20 / 0.35`) are calibrated for `Qwen/Qwen3-VL-Reranker-8B`. If you switch to another reranker model, run labeled evaluation data through `POST /calibrate` and apply the recommended thresholds.
6. **Host Context Compression & KV Cache Prefix Stability**: Even with `on_demand` mode keeping tools and `system_prompt` stable, AstrBot's `ContextManager.process()` (`ContextTruncator.truncate_by_turns()`) enforces `agent_runner.config.compression.max_turns` before token compression. With a finite `max_turns` (e.g. `25`) and `trim_turns = 1`, once conversation length exceeds `max_turns * 2` non-system messages (including `_no_save` persona `begin_dialogs` and tool messages), AstrBot drops the oldest message pair from index `[1..2]` on every single turn, breaking KV Cache prefix matching (0 cached tokens). For long-conversation prompt caching, set `agent_runner.config.compression.max_turns = -1` (rely on token-based `llm_compress` via `max_context_tokens` / `fallback_max_tokens`), or use a larger `trim_turns` batch hysteresis, and review unnecessary persona `begin_dialogs`.
