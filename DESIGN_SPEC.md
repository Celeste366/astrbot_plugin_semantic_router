# AstrBot Semantic Router (`astrbot_plugin_semantic_router`) 技术设计定稿书

> **目标读者**：负责实现本插件的工程师或 AI Coding Agent  
> **目标宿主版本**：`AstrBot == v4.29.4`（`astrbot_version: ">=4.29.4,<5"`，Python `>=3.12`）  
> **核心定位**：通过 **Embedding + BM25 混合召回 → Reranker 精排 → 可选 Decision 增强 → `search_tools` 渐进式发现 + 系统提示词按需路由**，在保证召回率与零越权的前提下，将重度插件环境（~190 插件、~175 工具、单轮 ~70K Token）的工具与功能提示词上下文开销降低 80%+。

---

## 一、已锁定的核心架构决策（架构红线，实现时不得偏离）

1. **与 `astrbot_plugin_decision` 的协同边界**：
   - 同机部署时，工具/MCP/Skill/SubAgent 的筛选职责完全由本插件（`astrbot_plugin_semantic_router`）接管；`astrbot_plugin_decision` 侧应关闭 `tools_subagents_decision_enabled`（仅保留其主动对话、虚拟生活、输出增强等能力）。
   - 本插件在启动、重载及 WebUI 概览页需自动检测 `context.get_registered_star("astrbot_plugin_decision")`：若对方处于激活状态且 `config.get("tools_subagents_decision_enabled", True)` 为真，必须在日志（`WARNING` 级）和 WebUI 顶部显著提示管理员关闭对方的工具决策开关，避免对方在 `priority=120` 提前对全量工具发起多批请求。
2. **模型提供商（Provider）策略——AstrBot 原生优先**：
   - Embedding、Reranker、Decision 三类模型**统一优先复用 AstrBot 原生配置的 Provider ID**（支持主 Provider ID + 回退 Provider ID 列表）。
   - 在插件侧外包独立的**毫秒级超时控制（`asyncio.wait_for`）**与**连续失败自动熔断器（Circuit Breaker）**，绝不直接裸用知识库默认的 20s 长超时阻塞聊天主链路。
   - 由于 AstrBot v4.29.4 的 `_conf_schema.json` 原生 `_special` 尚未内置 Embedding / Rerank / Decision 下拉选择器，必须在插件内存初始化及 `provider_manager.register_provider_change_hook` 回调中动态刷新 `self.config.schema` 对应字段的 `options` / `labels`（仅修改内存 schema，不向配置文件写入凭据）。
3. **`search_tools` 元工具与“始终开启”自由度**：
   - **`search_tools` 元工具模式（`meta_tool_mode`）**：支持用户三档选择：
     - `"always"`（**默认推荐**）：即便重排判定为纯闲聊（0 个业务工具），仍常驻保留 `search_tools`（仅约 115 Token），彻底消除隐晦口语指令漏召回；
     - `"conditional"`：仅当最高检索/重排分高于极低唤醒底线（`meta_wake_floor`）时挂载 `search_tools`，纯寒暄彻底归零 `tools` 字段；
     - `"disabled"`：完全关闭元工具。
   - **单资源“始终开启”策略（`policy = "always_keep"`）**：用户可在配置或 WebUI 中将任意高频/核心 Tool、MCP、Skill、SubAgent 标记为 `always_keep`（始终开启/常驻注入，不受检索阈值和 Top-K 淘汰影响），亦可标记为 `blacklist`（始终屏蔽）或 `auto`（默认按需路由）。
   - **Decision 增强触发模式（`decision_mode`）**：支持 `"off"`（默认关闭）、`"gray_zone"`（仅在重排灰区或复合多意图时按需触发）、`"always"`（只要存在重排候选即一直开启单批 Decision 增强）。
4. **零额外第三方编译依赖**：
   - 宿主 AstrBot v4.29.4 已内置预装：`aiosqlite>=0.21.0`、`numpy`（随 `faiss-cpu`/`pandas` 预装）、`rank-bm25>=0.2.2`、`jieba>=0.42.1`、`pydantic>=2.12.5`、`httpx[socks]>=0.28.1`、`aiohttp>=3.11.18`、`tenacity>=9.1.2`、`ormsgpack>=1.9.1`、`pyyaml`。
   - 插件 `requirements.txt` 保持为空（或仅注释说明依赖宿主内置库），确保在群晖 NAS Docker 容器等受限环境中 100% 免编译秒级安装。

---

## 二、AstrBot v4.29.4 源码级契约速查表（防幻觉必读）

> **重要提示**：以下所有导入路径、类名、属性名均核对自 AstrBot `v4.29.4` 源码，实现时必须严格遵守，严禁臆造旧版或不存在的 API。

### 2.1 精确导入路径与核心对象签名

```python
# 1. 插件基类、配置与日志
from astrbot.api import AstrBotConfig, FunctionTool, ToolSet, logger, sp
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star
from astrbot.api.web import error_response, json_response, request  # WebUI 处理器专用

# 2. 四类资源与工具管理底层类型
from astrbot.core.agent.handoff import HandoffTool
from astrbot.core.agent.mcp_client import MCPTool
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_context import AstrAgentContext
from astrbot.core.provider.entities import (
    DecisionBooleanAnswer,
    DecisionBooleanQuestion,
    DecisionError,
    ProviderRequest,
    ProviderType,
    RerankResult,
)
from astrbot.core.provider.func_tool_manager import _PermissionGuardedTool
from astrbot.core.provider.provider import (
    DecisionProvider,
    EmbeddingProvider,
    Provider,
    RerankProvider,
)
from astrbot.core.skills.skill_manager import SkillInfo, SkillManager, build_skills_prompt
from astrbot.core.star.star import star_map, star_registry

# 3. 获取当前会话正在运行的 AgentRunner（供 search_tools 元工具同步 skills_like 状态）
from astrbot.core.pipeline.process_stage.follow_up import _ACTIVE_AGENT_RUNNERS
```

### 2.2 必须遵守的 6 条 v4.29.4 运行时铁律

1. **铁律 1：解包 `_PermissionGuardedTool` 识别类型，保留外层实例维护权限**
   - 在 `build_main_agent()` 中，`req.func_tool` 内的非内置工具全部是 `_PermissionGuardedTool` 实例，其 `self.handler` 恒为 `None`，真实工具保存在 `tool._wrapped` 中，且外层**没有**复制 `mcp_server_name`。
   - 因此判断是否为 MCP 工具或提取 `mcp_server_name`、判断是否 `HandoffTool` 时，**必须先执行 `raw_tool = getattr(tool, "_wrapped", tool)`**！
   - 但将筛选出的工具放入新的 `ToolSet()` 写回 `req.func_tool` 时，**必须放回原本的 `tool`（即带 `_PermissionGuardedTool` 包装的对象）**，绝不能放 `raw_tool`，否则会绕过 AstrBot 面板配置的管理员/成员工具权限校验！
2. **铁律 2：以本轮入口 `req.func_tool` 作为严格权限天花板（`TurnAllowedPool`）**
   - `EventType.OnLLMRequestEvent` 触发时，`build_main_agent(..., apply_reset=False)` 已执行完毕（而 `await reset_coro` 尚未执行）。
   - 此时 `req.func_tool` 已完成 Persona 工具范围过滤、`tool.active` 过滤、会话 `event.plugins_name` 插件白名单过滤，并已按需挂载内置工具（`web_search_*`、`astrbot_execute_shell`、`astrbot_file_read_tool`、`FutureTaskTool`、`send_message_to_user` 等——注意内置工具在 `llm_tools.iter_builtin_tools()` 中，**不在** `llm_tools.func_list` 中！）和 `context.subagent_orchestrator.handoffs`。
   - **禁止**把不在本轮入口 `req.func_tool` 中的工具强行塞给 `req.func_tool`（唯一例外是本插件自身的 `search_tools` 元工具，前提是本插件自身在当前会话启用）。同时每次必须创建**全新的 `ToolSet()`** 赋值给 `req.func_tool`，严禁修改全局 `llm_tools.func_list` 或修改 `tool.active` 属性。
3. **铁律 3：`search_tools` 元工具必须兼容 `full` 与 `skills_like` 两种 Schema 模式**
   - 当宿主配置 `tool_schema_mode == "skills_like"` 时，`ToolLoopAgentRunner.reset()` 会把 `req.func_tool` 替换为无参数的轻量 `light_set`，并把原始工具集存在 `runner._skill_like_raw_tool_set`，参数工具集存在 `runner._tool_schema_param_set`。
   - 当 `SearchToolsMetaTool.call(self, context: ContextWrapper[AstrAgentContext], **kwargs)` 在循环中动态加载新工具 `t` 时：
     - 获取 `runner = _ACTIVE_AGENT_RUNNERS.get(event.unified_msg_origin)`；
     - 若 `runner` 存在且 `getattr(runner, "tool_schema_mode", "full") == "skills_like"` 且 `runner._skill_like_raw_tool_set is not None`：
       1. `runner._skill_like_raw_tool_set.add_tool(t)`
       2. 取 `SingleSet = ToolSet([t])`，将 `SingleSet.get_light_tool_set().tools[0]` 加入 `runner.req.func_tool`
       3. 若 `runner._tool_schema_param_set is not None`，将 `SingleSet.get_param_only_tool_set().tools[0]` 加入 `runner._tool_schema_param_set`
     - 否则（`full` 模式）：直接 `req.func_tool.add_tool(t)`。
4. **铁律 4：`reset()` 之后 `req.system_prompt` 已冻结进 `messages[0]`**
   - 在 `OnLLMRequestEvent` 钩子内修改 `req.system_prompt` **完全生效**（因为 `await reset_coro` 在 `OnLLMRequestEvent` 之后才运行）。
   - 但在 Agent 工具循环开始后（即 `search_tools` 执行期间），`req.system_prompt` 已不再被读取，且强行篡改 `run_context.messages[0]` 会击穿云端模型的 **Prompt Cache（前缀缓存）**。因此 `search_tools` 解锁的工具所关联的功能提示词或 `SKILL.md` 指引，**一律直接拼入 `search_tools` 返回给模型的字符串结果中**。
5. **铁律 5：内置隐式依赖与特殊事件短路**
   - 若已命中命令（`bool(event.get_extra("handlers_parsed_params"))`），`on_llm_request` 直接跳过不处理。
   - 若入口 `req.func_tool` 含 `send_message_to_user` 且 `req.system_prompt` 含 `"awakened by a scheduled cron job"` 或 `"awakened by the completion of a background task"`（主动唤醒轮），强制保留 `send_message_to_user` 与 `FutureTaskTool`（若在池内）。
   - 若本轮保留了任意 `Skill`，自动从 `TurnAllowedPool` 补全存在的 `astrbot_file_read_tool`、`astrbot_execute_shell`、`astrbot_execute_python`（否则模型无法按 AstrBot Skill 规则读取 `SKILL.md`）。
   - 若本轮保留了任意 MCP / WebSearch / Shell 工具且 `astrbot_file_read_tool` 在 `TurnAllowedPool` 中，自动补全 `astrbot_file_read_tool`（因 `build_main_agent` 已启用超 27.5K Token 工具输出落盘并引导调用 `astrbot_file_read_tool`）。
6. **铁律 6：原生 Provider 获取接口与插件 WebUI 路由前缀约定**
   - **Provider 实例获取**：
     - 指定 ID：`prov = self.context.get_provider_by_id(provider_id)`（同步方法，从 `provider_manager.inst_map` 查找）
     - 枚举列表：
       - Embedding: `self.context.provider_manager.embedding_provider_insts`（`list[EmbeddingProvider]`，方法 `await prov.get_embedding(text)`、`await prov.get_embeddings(texts)`、`prov.get_dim()`）
       - Rerank: `self.context.provider_manager.rerank_provider_insts`（`list[RerankProvider]`，方法 `await prov.rerank(query, documents, top_n=...) -> list[RerankResult]`，字段 `r.index`, `r.relevance_score`）
       - Decision: `self.context.provider_manager.decision_provider_insts` 或默认 `self.context.provider_manager.curr_decision_provider_inst`，亦可直接调 `await self.context.decision.ask(questions, state, provider_id=...)`（`questions: Mapping[str, DecisionBooleanQuestion]`，返回 `Mapping[str, DecisionBooleanAnswer]`，字段 `ans.probability: float`）。
   - **WebUI 视图与前后端通信契约**：
     - 静态前端置于 `views/console/index.html`（AstrBot 自动发现并注入 `/api/plugin/page/bridge-sdk.js`）。
     - 后端通过 `self.context.register_web_api(f"/{PLUGIN_NAME}/{subpath}", handler, methods, desc)` 注册路由，在 `handler()`（无参异步函数，或仅含路径参数）内部通过 `from astrbot.api.web import request, json_response, error_response` 读取 `request.query` / `await request.json()`。
     - **关键**：前端 JS 调用 `await window.AstrBotPluginView.apiGet("overview", params)` 或 `apiPost("settings/save", body)` 时，**`endpoint` 参数不要带 `/{PLUGIN_NAME}/` 前缀**（宿主桥接层会自动拼接插件名）！

---

## 三、多阶段核心架构与算法规约

### Stage 0：双锚点 Hook 与请求准入（Request Gate & Snapshot）

在 `main.py`（注意：AstrBot 按装饰器所在模块绑定插件 Handler，所有 `@filter.*` 装饰器方法必须直接定义在 `main.py` 的 `Star` 子类上）注册两个优先级锚点：

1. `@filter.on_llm_request(priority=999)` —— `capture_pre_hook_baseline(event, req)`：
   - 记录 `event.set_extra("_sr_baseline_prompt", req.system_prompt or "")` 与入口时间戳，用于识别后续 `priority=0` 普通插件在 `on_llm_request` 中动态追加的提示词增量。
2. `@filter.on_llm_request(priority=-999)` —— `execute_semantic_routing(event, req)`：
   - 在所有常规插件完成上下文/工具/提示词挂载后执行统一路由。
   - **准入检查**：若插件总开关为 `bypass_keep_all`、或命中指令、或不在作用域会话（支持会话黑白名单 `scope_umos`），直接跳过。
   - **构建 `TurnAllowedPool`**：快照当前 `req.func_tool.tools`（保留外层包装引用，同时解包识别 `tool` / `mcp_tool` / `subagent`）以及当前请求已注入 `req.system_prompt` `## Skills` 段落中的活跃 `SkillInfo` 列表。

### Stage 1：自动化增量资源索引（Resource Indexer）

1. **全量资源发现**：
   - 扫描：① `llm_tools.func_list`（插件工具与 MCP 工具）；② `llm_tools.iter_builtin_tools()`（AstrBot 内置工具）；③ `context.subagent_orchestrator.handoffs`（SubAgent 移交工具）；④ `SkillManager().list_skills(active_only=False)`；⑤ 各已安装插件根目录下的可选声明文件 `semantic_router.yaml`。
   - 监听 `@filter.on_astrbot_loaded`、`@filter.on_plugin_loaded`、`@filter.on_plugin_unloaded` 自动触发后台增量同步任务（防抖 2 秒，不阻塞事件循环）。
2. **结构化文档与增量哈希**：
   - 为每个资源生成统一的 `ResourceDocument`：
     - `resource_id`: `"tool:{name}"` | `"mcp:{server}:{name}"` | `"skill:{name}"` | `"subagent:{name}"`
     - `embedding_text`: 聚合类型标签、名称、归属插件/服务、原始描述、人工补充描述、别名（`aliases`）、典型正例场景（`use_cases`）及精简参数签名（仅取参数名与简短说明，单参数截断至 80 字，防超大 JSON Schema 稀释语义）。
     - `content_hash = sha256(canonical_json({embedding_text, embedding_profile}))`，其中 `embedding_profile = f"{provider_id}:{model}:{dim}"`。
   - 与 SQLite `resource_embeddings` 表比对 `(resource_id, embedding_profile)` 的 `content_hash`：**仅对新增或哈希变更的资源批量请求 Embedding API**（默认 `batch_size=16`），其余直接从 SQLite `BLOB` 零网络开销加载为内存 `float32` 向量。
   - **Copy-on-Write 内存索引热切换**：后台构建好新的 L2 归一化 `np.ndarray`（形状 `(N, D)`，`<f4`）与 `BM25Okapi` 实例后，单引用原子替换内存快照对象 `IndexSnapshot`，检索读路径全程无锁。

### Stage 2：去噪意图查询构造（Query Builder）

避免将大段历史 Assistant 角色扮演文本拼入查询导致检索漂移：

1. **`q_primary`（主查询）**：移除唤醒前缀与无意义空白后的当前用户纯文本 `req.prompt`；若包含附件或引用，追加简短模态语义锚点（如 `[附带图片]`、`[附带音频]`、`[附带文件: {ext}]`、`[引用消息: {前120字}]`）。
2. **`q_context`（轻量近期上下文，上限 400 字）**：从 `req.contexts` 倒序提取最近 `context_user_turns = 2` 条用户消息纯文本 + 最近 `sticky_turns = 3` 轮内实际发生过调用的工具名标签。
3. **自适应查询扩展**：
   - 当 `len(q_primary) < 18` 或包含指代/延续词（`这|那|它|他|她|刚才|继续|再来|顺便|上面|同一个|评论|详情|重试`）时，`retrieval_query = f"{q_primary}\n上下文: {q_context}"`；
   - 否则 `retrieval_query = q_primary`（保持最高信噪比），而 `rerank_query` 始终携带紧凑上下文 `f"{q_primary}\n[Recent Context]: {q_context}"`（总长截断至 600 字）。

### Stage 3：混合召回与加权 RRF 融合（Hybrid Retriever）

仅在当前请求的 `TurnAllowedPool` 候选子集（且排除 `policy == "blacklist"`）上计算：

1. **Dense 向量召回（Top-30）**：
   - 将 `retrieval_query` 向量化并 L2 归一化为 `q_vec`，利用布尔掩码一次矩阵点积 `scores = matrix[mask] @ q_vec` 取 `vector_top_k = 30`。
   - 内置短期 LRU 查询向量缓存（容量 128，TTL 300s，相同归一化文本免重复请求 API）。
2. **BM25 关键词召回（Top-20）**：
   - 分词器融合 `jieba.lcut_for_search`（中文）与正则表达式切分 `snake_case` / `camelCase` / 字母数字词元（英文工具名与缩写），并保留完整工具名作为精确词元。
   - 字段词频加权：`name & aliases` 重复权重 `3x`，`use_cases` 权重 `2x`，`description` 权重 `1x`，`param_names` 权重 `0.5x`，取 `bm25_top_k = 20`。
3. **加权倒排秩融合（WRRF）**：
   $$\text{Score}_{\text{WRRF}}(r) = \frac{0.65}{60 + \text{rank}_{\text{vec}}(r)} + \frac{0.35}{60 + \text{rank}_{\text{bm25}}(r)}$$
   合并去重后截取前 `rerank_max_candidates = 30` 进入 Stage 4。

### Stage 4：语义重排与三温区断崖截断（Semantic Reranker）

调用配置的原生 `RerankProvider.rerank(query=rerank_query, documents=candidate_texts, top_n=len(candidates))` 获取相关性得分 $s_1 \ge s_2 \ge \dots \ge s_m$，执行三温区动态筛选（参数支持按 Reranker 模型校准）：

1. **冷区（零业务工具判定）**：若 $s_1 < \tau_{\text{low}}$（默认 `0.18`），判定为普通闲聊，**检索命中的业务资源集合为空 `[]`**。
2. **热区（高置信直通）**：满足 $s_i \ge \tau_{\text{high}}$（默认 `0.52`）且相对断崖比 $s_i \ge \alpha \cdot s_1$（默认 $\alpha = 0.45$）的资源直接入选（上限 `final_top_k = 10`）。
3. **灰区（$[\tau_{\text{low}}, \tau_{\text{high}})$）**：
   - 当 `decision_mode == "off"` 时：按召回优先原则，在剩余配额内保留满足 $s_i \ge \tau_{\text{gray\_keep}}$（默认 `0.28`）且 $s_i \ge \alpha \cdot s_1$ 的前 `gray_max_keep = 4` 个候选。
   - 当 `decision_mode in ("gray_zone", "always")` 时：若命中触发条件（`always`，或存在灰区候选，或前排分差平坦 $s_1 - s_5 < 0.08$ 且含多意图连接词），将候选移交 Stage 5。

### Stage 5：可选 Decision 增强（Decision Enhancer）

- **严格单批控制**：从重排前排（优先灰区与边缘候选）最多选取 `decision_batch_size = 16` 个资源（适配阿里云/SystemOne 单批上限 16；若用户调大候选且超过 `decision_batch_size`，按 `decision_batch_size` 自动分批并发，但默认只测 Top-16 以保证单批低延迟）。
- **2048 Token 紧凑状态**：构造 `state_text`（角色简述 + 最近对话摘要 + 当前用户请求，按 `EstimateTokenCounter` 严格裁剪至 `decision_context_tokens = 2048` 以内）。
- **并行二元判定**：每个候选构造 `DecisionBooleanQuestion(instructions=f"在当前对话状态下，主模型回复用户是否可能需要使用能力 `{res.name}` ({res.short_desc})？")`，调用 `DecisionService.ask()`，保留 `probability >= decision_threshold`（默认 `0.45`）的资源。

### Stage 6：策略合流、依赖闭包与动态注入（Policy & Injector）

1. **多源保留合流（全部受限于 `TurnAllowedPool` 权限天花板，黑名单除外）**：
   $$\text{Selected} = \big(\text{AlwaysKeep} \cup \text{SpecialEventProtected} \cup \text{SessionSticky} \cup \text{RoutedHits}\big) \setminus \text{Blacklist}$$
   - **会话粘性（`SessionSticky`）**：扫描 `req.contexts` 最近 `sticky_turns = 3` 轮 Assistant `tool_calls` + 内存 `SessionStickyStore[(umo, cid)]`（TTL 3 轮，LRU 上限 500 会话），保留当前任务正在使用的工具（独立配额上限 4 个，不挤占新意图 Top-K）。
2. **依赖闭包自动补全（BFS，`max_depth = 2`）**：
   - 展开用户/插件声明的 `depends_on` 关联工具；
   - 自动应用内置隐式依赖（选中任一 `Skill` 补全 `astrbot_file_read_tool` / `astrbot_execute_shell` / `astrbot_execute_python`；选中重输出工具补全 `astrbot_file_read_tool`）。
3. **挂载 `search_tools` 元工具**：
   - 根据 `meta_tool_mode`（默认 `"always"`）将 `SearchToolsMetaTool` 加入最终工具集（当 `TurnAllowedPool` 中仍有未挂载的可选资源时）。
4. **构造新 `ToolSet` 与重排 System Prompt（保护 KV Cache）**：
   - 创建全新 `new_tool_set = ToolSet()`，按 `tool.name` 字母序稳定插入选中工具，赋值给 `req.func_tool`（若最终无任何工具包括无元工具，设为空 `ToolSet()`）。
   - **System Prompt 路由**：
     1. 保持原 `req.system_prompt` 中核心安全说明与 Persona 主体在最前部不变；
     2. 定位并重写 `## Skills` 段落：若 `selected_skills` 非空，调用 AstrBot 原生 `build_skills_prompt(selected_skills)` 替换原 `## Skills` 块；若为空，整块移除原 `## Skills` 及其规则模板；
     3. 解析并处理 `<!-- @sr:bind resources=tool:a,skill:b -->...<!-- @sr:end -->` 内联绑定块及已注册的 `PromptFragment`：仅当绑定的任一资源在 `Selected` 中（或标记了 `always_keep=True`）时保留/追加在末尾，否则剥离。

---

## 四、项目目录、数据结构与配置 Schema

### 4.1 标准插件目录结构

```text
astrbot_plugin_semantic_router/
├── main.py                          # Star 插件主类：生命周期、双锚点钩子、工具使用追踪钩子、管理命令
├── metadata.yaml                    # 插件元数据（name, display_name, version, astrbot_version: ">=4.29.4,<5"）
├── _conf_schema.json                # AstrBot 原生配置 Schema（核心开关、原生 Provider 选择、回退策略）
├── requirements.txt                 # 空文件或仅注释（全部复用 AstrBot v4.29.4 预装依赖）
├── semantic_router/
│   ├── __init__.py
│   ├── constants.py                 # 默认参数常量、内置依赖映射表、指代词表
│   ├── config.py                    # 合并 _conf_schema 与 detail_settings.json 的强类型配置读取器
│   ├── models.py                    # Dataclasses: ResourceDocument, TurnAllowedPool, CandidateTrace, RoutingTrace
│   ├── api.py                       # 跨插件标准接口（register_prompt_fragment, register_resource_metadata）
│   ├── discovery/
│   │   ├── extractor.py             # 解包 _PermissionGuardedTool，统一采集 Tool/MCP/Skill/SubAgent
│   │   ├── hasher.py                # 规范化 JSON SHA-256 指纹计算
│   │   └── sidecar.py               # 解析其他插件目录下的 semantic_router.yaml
│   ├── providers/
│   │   ├── base.py                  # EmbeddingAdapter / RerankAdapter / DecisionAdapter 抽象接口
│   │   ├── native_adapters.py       # 封装 AstrBot 原生 Provider + 主备 Provider 切换
│   │   └── circuit_breaker.py       # asyncio.wait_for 超时控制 + 连续失败自动熔断恢复器
│   ├── storage/
│   │   ├── db.py                    # aiosqlite WAL 存储（向量缓存、人工覆盖、Prompt 片段、历史 Trace）
│   │   └── index_snapshot.py        # L2-Normalized FP32 NumPy 矩阵 + BM25 内存双缓冲快照
│   ├── retrieval/
│   │   ├── query_builder.py         # 去噪查询与指代消解上下文组装
│   │   ├── tokenizer.py             # Jieba + snake_case/camelCase 混合分词与字段加权
│   │   └── hybrid.py                # Dense + BM25 并行召回与 WRRF 融合
│   ├── rerank/
│   │   └── reranker.py              # Rerank 调用与三温区 + 相对断崖比截断器
│   ├── decision/
│   │   └── enhancer.py              # 2048 Token 状态压缩与单批 <=16 DecisionService 增强
│   ├── policy/
│   │   ├── dependency.py            # 有向图 BFS 依赖补全（防环 + 内置规则）
│   │   ├── session_sticky.py        # 按 (umo, cid) 隔离的会话粘性工具 LRU+TTL 追踪器
│   │   └── selector.py              # 汇总常驻、粘性、黑名单、重排/决策结果与异常回退策略
│   ├── prompt_router/
│   │   └── rewriter.py              # ## Skills 块重写、内联标记解析、关联 Prompt 片段尾部注入
│   ├── meta_tool/
│   │   └── search_tools.py          # SearchToolsMetaTool(FunctionTool)，支持 full 与 skills_like 热挂载
│   ├── observability/
│   │   ├── recorder.py              # 异步非阻塞 Trace 队列写入与滚动清理
│   │   └── calibrator.py            # 基于 JSONL 测试集的 F2 阈值网格搜索校准器
│   └── webui/
│       └── routes.py                # WebUI 后端 API 处理器（基于 astrbot.api.web）
├── views/
│   └── console/
│       ├── index.html               # 插件管理界面（自适应明暗主题，对接 window.AstrBotPluginView）
│       ├── app.js                   # 概览看板、资源标注与常驻开关、Prompt 路由、在线调试台、历史 Trace
│       └── style.css
└── tests/
    ├── conftest.py                  # Mock AstrBot v4.29.4 核心对象（_PermissionGuardedTool, MCPTool 等）
    ├── test_extractor_permissions.py
    ├── test_hybrid_and_rerank.py
    ├── test_dependency_and_sticky.py
    ├── test_meta_tool_modes.py
    ├── test_prompt_router.py
    ├── test_fallback_breaker.py
    └── fixtures/
        └── sample_benchmark.jsonl   # 阈值校准与回归测试样例集
```

### 4.2 SQLite 数据库表结构（`data/plugin_data/astrbot_plugin_semantic_router/router.db`）

连接建立时统一执行 `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`：

1. **`resource_embeddings`**：
   - `resource_id TEXT`, `embedding_profile TEXT`, `kind TEXT`, `name TEXT`, `origin TEXT`, `content_hash TEXT`, `schema_tokens INTEGER`, `embedding_blob BLOB` (`np.float32` 小端字节流), `updated_at REAL`
   - `PRIMARY KEY (resource_id, embedding_profile)`
2. **`resource_overrides`**（持久化用户手动补充与“一直开启”配置）：
   - `resource_id TEXT PRIMARY KEY`, `policy TEXT NOT NULL DEFAULT 'auto'` (`'auto' | 'always_keep' | 'blacklist'`), `aliases_json TEXT`, `use_cases_json TEXT`, `custom_desc TEXT`, `depends_on_json TEXT`, `bound_prompts_json TEXT`, `updated_at REAL`
3. **`prompt_fragments`**：
   - `fragment_id TEXT PRIMARY KEY`, `source_plugin TEXT`, `title TEXT`, `content TEXT`, `bind_resources_json TEXT`, `always_keep INTEGER DEFAULT 0`, `enabled INTEGER DEFAULT 1`, `priority INTEGER DEFAULT 0`, `updated_at REAL`
4. **`routing_traces`**（默认保留最近 2000 条，定时异步淘汰）：
   - `request_id TEXT PRIMARY KEY`, `created_at REAL`, `umo TEXT`, `conversation_id TEXT`, `query_preview TEXT`, `initial_tool_count INTEGER`, `selected_tool_count INTEGER`, `tokens_before INTEGER`, `tokens_after INTEGER`, `total_latency_ms REAL`, `degraded_json TEXT`, `detail_json TEXT`

### 4.3 `_conf_schema.json` 原生配置项设计（精简清晰，高级细项放插件 WebUI）

| 配置键 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `router_mode` | `string` (`options`) | `"active"` | `"active"`（启用按需路由）/ `"shadow"`（影子观测模式：仅计算打分与记录 Trace，不实际裁剪工具，便于上线前灰度对比）/ `"bypass"`（直通保留全部） |
| `embedding_provider_id` | `string` (`options`) | `""` | 选择 AstrBot 已配置的 Embedding Provider（留空自动取首个可用 Embedding Provider；内存动态填充下拉列表） |
| `fallback_embedding_provider_ids` | `list[string]` | `[]` | Embedding 回退提供商列表 |
| `rerank_provider_id` | `string` (`options`) | `""` | 选择 AstrBot 已配置的 Rerank Provider（留空自动取首个可用 Rerank Provider；内存动态填充下拉列表） |
| `fallback_rerank_provider_ids` | `list[string]` | `[]` | Rerank 回退提供商列表 |
| `decision_mode` | `string` (`options`) | `"off"` | `"off"`（默认关闭）/ `"gray_zone"`（仅低置信灰区或复杂意图开启）/ `"always"`（一直开启增强判断） |
| `decision_provider_id` | `string` (`options`) | `""` | 选择 AstrBot 已配置的 Decision Provider（留空使用宿主默认 Decision Provider） |
| `meta_tool_mode` | `string` (`options`) | `"always"` | `search_tools` 元工具策略：`"always"`（一直开启，推荐）/ `"conditional"`（高于唤醒底线时开启）/ `"disabled"`（关闭） |
| `always_keep_resources` | `list[string]` | `[]` | 始终开启（常驻保留）的工具/Skill 名称列表（与 WebUI 资源页 `always_keep` 双向同步） |
| `vector_top_k` | `int` | `30` | 向量检索召回数量 |
| `bm25_top_k` | `int` | `20` | BM25 关键词召回数量 |
| `rerank_max_candidates` | `int` | `30` | 送入 Reranker 的候选上限 |
| `final_top_k` | `int` | `10` | 动态保留业务工具上限（不含 `always_keep` 与 `search_tools`） |
| `low_threshold` | `float` | `0.18` | 硬底线阈值 $\tau_{\text{low}}$（最高分低于此值时业务工具返回 0 个） |
| `high_threshold` | `float` | `0.52` | 高置信直通阈值 $\tau_{\text{high}}$ |
| `dropoff_ratio` | `float` | `0.45` | 相对最高分断崖保留比 $\alpha$ |
| `decision_context_tokens` | `int` | `2048` | Decision 阶段状态最大上下文 Token |
| `decision_batch_size` | `int` | `16` | Decision 单批最大问题数（适配阿里云单批上限 16） |
| `ultimate_fallback_strategy` | `string` (`options`) | `"keep_all"` | 全链路异常最终兜底策略：`"keep_all"`（回退保留本轮全部允许工具）/ `"minimal_safe"`（仅保留常驻 + 会话粘性 + `search_tools`） |

---

## 五、异常处理、可观测性与管理员指令

### 5.1 级联降级链（任何单点故障绝不中断用户正常聊天）

1. **Embedding 超时（默认 1200ms）或报错** $\to$ 熔断器计数，自动降级为纯 BM25 召回（临时将 `bm25_top_k` 提升至 `rerank_max_candidates=30`）继续进入 Reranker。
2. **Reranker 超时（默认 1500ms）或报错** $\to$ 熔断器计数，自动采用 Stage 3 的 WRRF 排序结果截取前 `min(8, final_top_k)`。
3. **Decision 超时（默认 1800ms）或报错** $\to$ 自动回退采用 Stage 4 重排灰区召回结果。
4. **任何未预期内部异常** $\to$ 捕获异常并输出脱敏日志（隐藏 API Key/URL 凭据），按 `ultimate_fallback_strategy` 恢复原 `req.func_tool` 与 `req.system_prompt`。

### 5.2 WebUI 管理后台核心模块（`views/console`）

1. **总览与冲突诊断页（Overview）**：展示四类资源索引统计、各 Provider 连接状态与熔断状态、近 24h 请求数、平均/P95 路由耗时、平均节省 Token 比例、以及 `astrbot_plugin_decision` 冲突自检横幅。
2. **资源中心（Resources）**：按类型（Tool / MCP / Skill / SubAgent）与归属插件分组检索；展示每个资源的预估 Schema Token、哈希状态；支持一键切换 **`一直开启 (Always Keep)` / `按需自动 (Auto)` / `屏蔽 (Blacklist)`**；支持在线弹窗编辑别名、典型场景、依赖工具并立即重算单条向量。
3. **提示词路由（Prompt Router）**：管理已注册/手动创建的 `PromptFragment` 与资源绑定关系，支持切换某段提示词“一直开启”或“随绑定资源按需加载”。
4. **交互式路由调试台（Playground）**：输入测试消息与可选模拟历史对话，实时可视化展示 `QueryBuilder -> Dense/BM25 -> WRRF -> Rerank -> Decision -> 最终注入` 每一步的候选分数条形图、保留/淘汰原因标签（`Reason Badge`）以及路由前后 Token 对比。
5. **历史轨迹与阈值校准（Traces & Calibrator）**：流式翻阅真实会话决策记录（含 `search_tools` 二次检索命中明细）；支持上传 JSONL 评测集运行 $F_2$ 网格搜索并一键应用推荐阈值。

### 5.3 聊天端管理员诊断指令

注册 `@filter.command_group("srouter")`（仅管理员可用）：
- `/srouter status`：输出索引数量、Provider 状态、当前模式（active/shadow/bypass）、平均耗时与累计节省 Token。
- `/srouter test <模拟句子>`：在当前会话上下文下执行一次干跑（Dry-run），直接返回命中的 Top 资源、重排分数与保留原因。
- `/srouter reindex [force]`：触发增量或强制全量重建索引。
- `/srouter mode <active|shadow|bypass>`：快速切换工作模式。

---

## 六、四阶段实施路线与测试验收标准

- **Phase 1（MVP 核心闭环）**：完成工程脚手架、原生 Provider 适配与熔断器、SQLite+NumPy 增量索引、Tool 自动提取（含 `_PermissionGuardedTool` 解包）、Dense+BM25+WRRF 混合检索、Reranker 三温区动态截断、`always_keep` 常驻策略及 `shadow/active/bypass` 模式，通过全部离线单元测试。
- **Phase 2（全资源覆盖与渐进发现）**：扩展支持 MCP、Skill（含 `build_skills_prompt` 重写与执行器工具隐式补全）、SubAgent（`HandoffTool`）；实现 `search_tools` 元工具（完整兼容 `full` 与 `skills_like` 双模式及 `always/conditional/disabled` 三档配置）。
- **Phase 3（提示词路由、粘性状态与 Decision 增强）**：实现双锚点提示词路由（`semantic_router.yaml` + Python API + Persona 内联注释标记）、会话粘性工具保留（`(umo, cid)` LRU+TTL）、有向依赖图 BFS 闭包、以及可选单批（$\le 16$）Decision 增强与 `astrbot_plugin_decision` 冲突检测。
- **Phase 4（WebUI 控制台与阈值校准体系）**：完成 `views/console` 嵌入式管理页面与全部后端 Web API、历史 Trace 审计看板、JSONL 离线阈值校准器及完整回归压测（覆盖率 $\ge 85\%$）。
