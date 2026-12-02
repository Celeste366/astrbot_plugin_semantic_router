# Semantic Router (`astrbot_plugin_semantic_router`)

面向 **AstrBot (`>=4.30.0,<5`)** 的原生按需语义路由插件。
通过 **Embedding 向量召回 + BM25 关键词检索 + Rerank 语义重排 + 可选 Decision 模型增强**，在每轮对话中动态筛选实际需要的 Tool、MCP Tool、Skill、SubAgent 与功能性系统提示词，在保障工具召回率的前提下显著降低主模型上下文 Token 消耗。

> **AI Agent 自动部署说明**：如果你正在通过 AI Agent 部署或维护本插件，请优先阅读仓库根目录的 [agent.md](./agent.md)。  
> **技术设计文档**：完整模块设计与接口契约请参阅 [DESIGN_SPEC.md](./DESIGN_SPEC.md)。

---

## 核心特性

- **默认 `on_demand` 缓存友好按需路由与低开销执行**
  - **前缀零抖动**：默认工作模式为 `on_demand`。首轮仅暴露静态 Layer 1 常驻工具（`always_keep_resources`、系统受保护工具）与 `search_tools`，并保持 `system_prompt` 与 `search_tools` 描述静态一致；通过 `search_tools` 按需热挂载的新工具按 `(seq, last_turn)` 稳定追加到末尾并在若干轮内粘性保持（`on_demand_sticky_turns` / `on_demand_sticky_max_keep`），最大化保持 LLM KV Cache 前缀命中率。
  - **低本地延迟**：按 `(runtime, workspace_path)` 对磁盘 Skill 列表做 30 秒 TTL 缓存（并发单飞、重建索引自动失效），请求快照与路由统计复用已索引工具的 `estimated_schema_tokens` 并使用轻量只读快照，避免每轮重复磁盘扫描与整池 Schema 校验。
  - **传统全动态 `active` 模式可选**：仍保留原有每轮全自动语义过滤 + Prompt 片段动态裁剪的 `active` 模式，以及仅观测不改写的 `shadow` 模式。
- **零额外依赖，原生集成 AstrBot v4.30**
  - 直接复用 AstrBot 原生 `embedding` / `rerank` / `decision` Provider 体系与内置依赖（`numpy`、`aiosqlite`、`httpx`），无需额外安装第三方 Python 包。
  - 完整适配 AstrBot v4.30 运行时：支持 `astr_agent_runtime` 新模块路径、原生子代理工具（`SUBAGENT_TOOL_NAMES`）与 `_subagent_wakeup` 唤醒保护、MCP 工具名 `mcp__<server>__<tool>` 的资源 ID 归一化（`mcp:<server>:<raw_name>`）及事件溯源历史兼容。
- **多阶段混合检索、降噪与三区筛选**
  - **查询降噪**：自动清洗 OneBot 等适配器注入的 `[MSG_ID:...]` 及引用内嵌 `MSG_ID` 噪声（不改写主模型看到的原始消息文本），减少消息管理工具误召回并修复短句指代扩展。
  - **混合召回**：`SQLite (float32 BLOB) + NumPy` 向量检索与 BM25 词法检索通过 `wRRF` 融合。
  - **语义重排**：支持三区阈值（`low_threshold` / `gray_keep_threshold` / `high_threshold`）与相对峰值截断（`dropoff_ratio`），普通纯闲聊场景可自动筛除业务工具。
  - **可选 Decision 增强**：默认关闭（`off`），支持 `gray_zone` 或 `always` 模式分批裁决复杂意图。
- **高可用与维度自适应**
  - **多级降级**：Embedding 超时/不可用时自动降级至 BM25 扩大召回；Rerank 不可用时降级保留 `wRRF` 排序；极端异常时按 `ultimate_fallback_strategy`（`keep_all` / `minimal_safe`）兜底。
  - **索引与在线隔离**：离线批量建索引（默认每批 8 条、单批超时 20s）与在线单次查询熔断器完全解耦；向量缓存按 `<provider_id>:<model>:<dim>`（如 `4096` 维）独立隔离存储，切换模型或维度自动安全重建索引。
- **渐进式发现与会话粘性**
  - 提供常驻/按需元工具 `search_tools`（默认 `meta_tool_mode="always"`），主模型在首轮工具不足时可主动检索并热加载更多原生工具实例。
  - 按 `unified_msg_origin` + `conversation_id` 隔离会话内最近使用的工具（Sticky Session），并自动补全 `depends_on` 依赖工具，不修改宿主全局工具池。
  - 支持将常用工具加入 `always_keep_resources`（始终保留），或通过策略覆写设为 `always_keep` / `blacklist`。
- **功能性系统提示词按需路由**
  - 在 `on_llm_request(priority=999)` 保存核心人格基线，在 `priority=-999` 保留基线并对绑定的带标签功能片段按选中资源按需注入/裁剪（`on_demand` 模式下默认保持系统提示词静态不变以保护前缀缓存）。
- **内置 WebUI 控制台与网格校准**
  - 注册独立管理页面（`pages: ["console"]`），支持总览监控、资源清单与人工策略覆盖、增量/全量索引重建、配置编辑、提示词片段管理、Playground 干跑调试、历史轨迹检索及阈值网格校准（`/calibrate`）。

---

## 安装与部署

### 1. 环境前置条件

- **AstrBot 版本**：`>=4.30.0,<5`
- **Provider 配置**（在 AstrBot 控制台配置即可，插件默认自动选择第一个可用实例，也可手动指定 ID）：
  - **Embedding Provider**（建议，如 `Qwen/Qwen3-Embedding-8B`）
  - **Rerank Provider**（建议，如 `Qwen/Qwen3-VL-Reranker-8B`）
  - **Decision Provider**（可选，仅在开启 `decision_mode` 时使用）
- **避免与 `astrbot_plugin_decision` 冲突**：
  - 若环境中同时启用了 `astrbot_plugin_decision`，请关闭其 `tools_subagents_decision_enabled`（设为 `false`），仅由本插件负责工具与子代理筛选。本插件会在 `/overview` 的 `decision_conflict` 中自动检测并提示冲突。
- **长对话 KV Cache 命中建议（AstrBot 宿主压缩配置）**：
  - 即便 `on_demand` 已保证工具列表与 `system_prompt` 前缀完全一致，若宿主 **Agent 上下文压缩**开启了有限的 `max_turns`（如 `25`）且 `trim_turns = 1`，一旦历史消息（含工具调用/结果及人格 `begin_dialogs`）超过 `max_turns * 2`，AstrBot 核心 `ContextTruncator.truncate_by_turns()` 会在**每一轮从历史开头删掉最老的一问一答（2 条）**，导致前缀哈希每轮断在最前面、KV Cache 读取退化为 `0`。
  - **推荐线上配置**：将 `agent_runner.config.compression.max_turns` 设为 **`-1`**（停用按轮硬滑窗），配合 `overflow_strategy = "llm_compress"` 与明确的模型 `max_context_tokens` / `fallback_max_tokens`，在达到压缩阈值前历史只做尾部追加；或在使用有限 `max_turns` 时把 `trim_turns` 调大为批淘汰窗口（例如 `max_turns = 35`、`trim_turns = 10`），并检查是否需要精简人格 `begin_dialogs`。

### 2. 安装方式

#### 方式一：通过 Git 克隆到 AstrBot 插件目录
```bash
cd <ASTRBOT_DATA_DIR>/plugins
git clone https://github.com/Celeste366/astrbot_plugin_semantic_router.git
```
随后在 AstrBot 管理面板重载或重启 AstrBot 即可。

#### 方式二：通过 AstrBot 管理面板上传 Zip 安装
将仓库打包为顶层包含 `astrbot_plugin_semantic_router/` 目录的 `.zip` 压缩包（建议排除 `.git`、`__pycache__`、`.pytest_cache`、`tests`），在 AstrBot 插件管理页选择上传安装。

---

## 核心配置说明

插件基础配置位于 AstrBot 插件设置页（对应 [`_conf_schema.json`](./_conf_schema.json)），高级超时配置存储在 `<plugin_data>/detail_settings.json` 并可通过 WebUI 控制台调整：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `router_mode` | `on_demand` | 工作模式：`on_demand`（默认，常驻工具 + 静态提示词 + `search_tools` 有序尾追保缓存）、`active`（每轮全自动筛选）、`shadow`（只记录不改写请求）、`bypass`（旁路） |
| `meta_tool_mode` | `always` | `search_tools` 元工具模式：`always`（始终提供）、`conditional`（低置信时唤醒）、`disabled` |
| `always_keep_resources` | `[]` | 始终开启的资源名称或 ID 列表 |
| `decision_mode` | `off` | 决策增强模式：`off`、`gray_zone`、`always` |
| `vector_top_k` / `bm25_top_k` | `30` / `20` | 向量召回与关键词召回候选数 |
| `rerank_max_candidates` | `30` | 送入 Reranker 的最大候选数量 |
| `final_top_k` | `10` | 每轮保留的业务资源上限（不含常驻与元工具） |
| `low_threshold` | `0.06` | 最低相关性阈值（须满足 `low <= gray_keep <= high`） |
| `gray_keep_threshold` | `0.08` | 灰区召回保留阈值（已针对 `Qwen/Qwen3-VL-Reranker-8B` 校准） |
| `high_threshold` | `0.20` | 高置信阈值 |
| `dropoff_ratio` | `0.35` | 相对最高分保留比例 |
| `embed_timeout_ms` / `rerank_timeout_ms` | `2500` / `2500` | 在线单次查询 Embedding / Rerank 超时（毫秒） |
| `embed_index_timeout_ms` / `embed_index_batch_size` | `20000` / `8` | 离线批量建索引单批超时（毫秒）与批大小 |
| `ultimate_fallback_strategy` | `keep_all` | 全部路由阶段异常时的兜底策略：`keep_all` \| `minimal_safe` |

---

## 管理员指令

在会话中由管理员发送以下指令：

- `/srouter status` — 查看当前路由模式、已索引资源数、Provider 健康状态与决策冲突检测结果
- `/srouter test <模拟句子>` — 基于当前会话上下文试运行路由并展示命中资源、重排分与入选原因
- `/srouter reindex [force]` — 触发增量索引（附加 `force` 参数可强制重建当前向量配置下的全量索引）
- `/srouter mode <on_demand|active|shadow|bypass>` — 在线热切换路由工作模式

---

## 其他插件接入 API

其他 AstrBot 插件可通过 [`semantic_router/api.py`](./semantic_router/api.py) 注册绑定的功能性提示词或补充工具元数据：

```python
from data.plugins.astrbot_plugin_semantic_router.semantic_router.api import (
    register_prompt_fragment,
    register_resource_enrichment,
)
from data.plugins.astrbot_plugin_semantic_router.semantic_router.contracts import (
    ManualEnrichment,
    PromptFragment,
    ResourcePolicy,
)

register_prompt_fragment(
    PromptFragment(
        fragment_id="my_plugin:guide",
        source_plugin="my_plugin",
        title="使用规范",
        content="调用 my_tool 前先确认用户意图。",
        bind_resources=["tool:my_tool"],
    )
)

register_resource_enrichment(
    "tool:my_tool",
    ManualEnrichment(
        policy=ResourcePolicy.AUTO,
        aliases=["我的工具"],
        use_cases=["当用户询问特定业务数据时调用"],
    ),
)
```

---

## 测试验证

在 AstrBot 运行时环境中执行全量单元测试与集成测试：

```bash
PYTHONPATH=/AstrBot pytest -v
```

当前测试套件包含 84 个测试用例（覆盖 `on_demand` 缓存保前缀与有序粘性尾、Skill TTL 缓存与 Token 估算复用、`MSG_ID` 降噪、AstrBot v4.30 MCP/子代理与无 `iter_builtin_tools` 兼容、`search_tools` 热加载、核心引擎、策略与粘性会话、Prompt 路由、检索与重排、SQLite WAL 存储、观测与校准、WebUI API 及前端契约）。
