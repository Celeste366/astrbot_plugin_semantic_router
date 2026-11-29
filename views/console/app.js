/* Semantic Router console. IMPORTANT: endpoint arguments NEVER contain the
   plugin-name prefix — the host bridge prepends it automatically. */
(function () {
  "use strict";

  var view = window.AstrBotPluginView || null;
  var state = {
    resources: [],
    prompts: [],
    overview: null,
    settings: null,
    editingResource: null,
    editingPromptId: null,
    current: "overview"
  };
  var GLASS_KEY = "sr_console_liquid_glass";

  function $(id) { return document.getElementById(id); }
  function on(id, evt, fn) {
    var el = $(id);
    if (el && typeof el.addEventListener === "function") el.addEventListener(evt, fn);
  }
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function splitList(value) {
    return String(value || "").split(/[,，\r\n]/).map(function (s) { return s.trim(); }).filter(Boolean);
  }
  function apiGet(endpoint, params) {
    return view ? view.apiGet(endpoint, params || {}) : Promise.reject(new Error("宿主桥未就绪"));
  }
  function apiPost(endpoint, body) {
    return view ? view.apiPost(endpoint, body || {}) : Promise.reject(new Error("宿主桥未就绪"));
  }
  function unwrap(response) {
    if (!response) return null;
    if (Object.prototype.hasOwnProperty.call(response, "data")) return response.data;
    return response;
  }
  function toast(message) {
    var banner = $("sr-toast");
    if (!banner) return;
    banner.textContent = message;
    banner.classList.remove("hidden");
    setTimeout(function () { banner.classList.add("hidden"); }, 3500);
  }
  function badge(reason) {
    var kept = /confidence|recall|keep|retained|approved|pinned|protected|sticky|loaded|completed|meta_tool/i.test(reason || "");
    return '<span class="badge ' + (kept ? "badge-ok" : "badge-filtered") + '">' + esc(reason) + "</span>";
  }
  function fmtNum(n) {
    if (n == null || n === "") return "—";
    var num = Number(n);
    if (!Number.isFinite(num)) return String(n);
    return Number.isInteger(num) ? num.toLocaleString() : num.toFixed(1);
  }

  /* ---------- liquid glass preference ---------- */
  function readGlassPref() {
    try { return window.localStorage && window.localStorage.getItem(GLASS_KEY) === "1"; }
    catch (e) { return false; }
  }
  function applyGlass(enabled) {
    var flag = !!enabled;
    if (document.documentElement && typeof document.documentElement.setAttribute === "function") {
      if (flag) document.documentElement.setAttribute("data-glass", "true");
      else if (typeof document.documentElement.removeAttribute === "function") {
        document.documentElement.removeAttribute("data-glass");
      }
    }
    var toggle = $("sr-glass-toggle");
    if (toggle) toggle.checked = flag;
    try {
      if (window.localStorage) window.localStorage.setItem(GLASS_KEY, flag ? "1" : "0");
    } catch (e) { /* sandbox without localStorage */ }
  }

  /* ---------- theme + bootstrap ---------- */
  function applyTheme(ctx) {
    var theme = "";
    if (ctx && typeof ctx === "object") {
      theme = ctx.theme || ctx.dataTheme || "";
      if (!theme && ctx.config && typeof ctx.config === "object") {
        theme = ctx.config.theme || "";
      }
    } else if (typeof ctx === "string") {
      theme = ctx;
    }
    theme = String(theme).toLowerCase();
    if (theme === "dark" || theme === "light") {
      document.documentElement.setAttribute("data-theme", theme);
      return;
    }
    var existing = (document.documentElement.getAttribute("data-theme") || "").toLowerCase();
    if (existing === "dark" || existing === "light") return;
    var prefersDark = window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", prefersDark ? "dark" : "light");
  }
  function boot() {
    if (!view) return;
    applyGlass(readGlassPref());
    if (typeof view.ready === "function") {
      try {
        var result = view.ready(function (ctx) { applyTheme(ctx); });
        if (result && typeof result.then === "function") {
          result.then(applyTheme).catch(function () { applyTheme(); });
        } else if (result !== undefined) {
          applyTheme(result);
        }
      } catch (e) {
        applyTheme();
      }
    }
    if (typeof view.onContext === "function") {
      try { view.onContext(applyTheme); } catch (e) { /* host bridge variant */ }
    }
    applyTheme();
    loadOverview();
  }
  if (view && typeof view.ready === "function") boot();
  else window.addEventListener("load", boot);

  /* ---------- navigation ---------- */
  on("sr-glass-toggle", "change", function () {
    applyGlass($("sr-glass-toggle").checked);
  });
  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (tab) {
    tab.addEventListener("click", function () {
      state.current = tab.dataset.page;
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
        var selected = t === tab;
        t.classList.toggle("active", selected);
        t.classList.toggle("selected", selected);
        t.setAttribute("aria-selected", selected ? "true" : "false");
      });
      Array.prototype.forEach.call(document.querySelectorAll(".page"), function (p) {
        p.classList.toggle("active", p.id === "page-" + state.current);
      });
      if (state.current === "overview") loadOverview();
      if (state.current === "resources") loadResources();
      if (state.current === "settings") loadSettings();
      if (state.current === "prompts") loadPrompts();
      if (state.current === "traces") loadTraces();
    });
  });
  on("sr-refresh", "click", function () {
    loadOverview();
    if (state.current === "resources") loadResources();
    if (state.current === "settings") loadSettings();
    if (state.current === "prompts") loadPrompts();
    if (state.current === "traces") loadTraces();
  });

  /* ---------- hero pills & overview ---------- */
  function setDot(id, cls) {
    var dot = $(id);
    if (!dot) return;
    dot.className = "status-dot" + (cls ? " " + cls : "");
  }
  function updateHeroPills(data, settings) {
    var mode = String(data.router_mode || data.mode || "unknown");
    $("sr-mode").textContent = mode;
    var enabled = mode === "active" || mode === "on_demand";
    setDot("sr-dot-mode", enabled ? "" : (mode === "shadow" ? "warn" : "off"));

    var providers = data.providers || {};
    var embed = providers.embedding || {};
    var rerank = providers.rerank || {};
    var decision = providers.decision || {};
    var embedLabel = data.embedding_profile || (embed.providers && embed.providers[0] && embed.providers[0].id) || "未配置向量模型";
    $("sr-pill-embed").textContent = "向量 " + embedLabel;
    setDot("sr-dot-embed", embed.available ? "" : "off");

    var rerankId = (rerank.providers && rerank.providers[0] && rerank.providers[0].id) || "未配置";
    $("sr-pill-rerank").textContent = "重排 " + rerankId + (rerank.available ? "" : "（不可用）");
    setDot("sr-dot-rerank", rerank.available ? "" : "off");

    var decMode = (settings && settings.decision_mode) || "off";
    if (decMode && decMode.value) decMode = decMode.value;
    $("sr-pill-decision").textContent = "决策 " + decMode;
    setDot("sr-dot-decision", decMode === "off" ? "off" : (decision.available ? "" : "warn"));

    var counts = data.resource_counts || {};
    var total = data.indexed_resources != null ? data.indexed_resources : (data.resource_count || 0);
    $("sr-pill-resources").textContent = total + " 个能力 (T " + (counts.tool || 0) + " / M " + (counts.mcp_tool || 0) + " / S " + (counts.skill || 0) + ")";

    var conflict = !!(data.decision_conflict || data.conflict);
    var cPill = $("sr-pill-conflict");
    if (cPill) {
      cPill.innerHTML = '<i class="status-dot ' + (conflict ? "warn" : "") + '"></i><span>' +
        (conflict ? "存在决策冲突" : "无决策冲突") + "</span>";
    }
    var cBanner = $("sr-conflict");
    if (cBanner) {
      if (conflict) {
        cBanner.textContent = (data.conflict_warnings && data.conflict_warnings[0]) ||
          "检测到 astrbot_plugin_decision 仍开启工具决策，请关闭 tools_subagents_decision_enabled 以避免重复筛选。";
        cBanner.classList.remove("hidden");
      } else {
        cBanner.classList.add("hidden");
      }
    }
  }

  function renderOverviewDetail(data, settings) {
    var providers = data.providers || {};
    var pItems = [
      ["Embedding", providers.embedding],
      ["Rerank", providers.rerank],
      ["Decision", providers.decision]
    ];
    if ($("sr-provider-cards")) {
      $("sr-provider-cards").innerHTML = pItems.map(function (entry) {
        var title = entry[0];
        var info = entry[1] || {};
        var list = Array.isArray(info.providers) ? info.providers : [];
        var listHtml = list.length ? list.map(function (p) {
          var ok = p.available !== false;
          var label = p.model ? (p.id + " · " + p.model + (p.dim ? " (" + p.dim + "d)" : "")) : p.id;
          var stateTag = p.active ? "当前启用" : "可用备选";
          return '<span class="status-pill"><i class="status-dot ' + (ok ? (p.active ? "" : "warn") : "off") + '"></i><b>' +
            esc(label) + "</b> · " + stateTag + " · 失败 " + esc(p.failures || 0) + "</span>";
        }).join("") : '<span class="muted small">宿主中未发现可用实例</span>';
        return '<div class="provider-card"><div class="provider-head"><b>' + esc(title) +
          '</b><span class="badge ' + (info.available ? "badge-ok" : "badge-muted") + '">' +
          (info.available ? "就绪" : "未就绪 / 降级") + '</span></div>' +
          '<div class="provider-inst-list">' + listHtml + "</div></div>";
      }).join("");
    }

    var s = settings || {};
    var low = Number(s.low_threshold != null ? s.low_threshold : 0.06);
    var gray = Number(s.gray_keep_threshold != null ? s.gray_keep_threshold : 0.08);
    var high = Number(s.high_threshold != null ? s.high_threshold : 0.20);
    var dropoff = Number(s.dropoff_ratio != null ? s.dropoff_ratio : 0.35);
    var pDrop = Math.max(5, Math.min(80, low * 100));
    var pGray = Math.max(5, Math.min(85, Math.max(0.05, high - low) * 100));
    var pHigh = Math.max(10, 100 - pDrop - pGray);

    $("sr-overview-detail").innerHTML =
      '<div class="notice">当前模式：<b>' + esc(data.router_mode || "—") +
      "</b> · 元工具：<b>" + esc(s.meta_tool_mode || "always") +
      "</b> · 向量配置：<code>" + esc(data.embedding_profile || "未索引") + "</code></div>" +
      '<div class="zone-bar" aria-label="三区阈值示意图">' +
      '<div class="zone-drop" style="width:' + pDrop + '%"></div>' +
      '<div class="zone-gray" style="width:' + pGray + '%"></div>' +
      '<div class="zone-high" style="width:' + pHigh + '%"></div></div>' +
      '<div class="zone-legend">' +
      "<span>低分淘汰 &lt; " + esc(low) + "</span>" +
      "<span>灰区保留 ≥ " + esc(gray) + "</span>" +
      "<span>高置信 ≥ " + esc(high) + "</span>" +
      "<span>相对峰值比 ≥ " + esc(dropoff) + "</span></div>" +
      '<details><summary>查看完整 Overview 诊断 JSON</summary><pre class="code-block">' +
      esc(JSON.stringify(data, null, 2)) + "</pre></details>";
  }

  function loadOverview() {
    apiGet("overview").then(function (response) {
      var data = unwrap(response) || {};
      state.overview = data;
      var totalReq = Number(data.total_requests || 0);
      var zeroRate = Number(data.zero_tool_rate || 0);
      var cards = [
        ["已索引资源", fmtNum(data.indexed_resources != null ? data.indexed_resources : data.resource_count),
         "Tool / MCP / Skill / SubAgent"],
        ["累计节省 Token", fmtNum(data.tokens_saved),
         "总路由请求 " + fmtNum(totalReq) + " 次"],
        ["平均路由耗时 (ms)", fmtNum(data.avg_latency_ms),
         "P95 延迟 " + fmtNum(data.p95_latency_ms) + " ms"],
        ["闲聊零工具率", (zeroRate * 100).toFixed(1) + "%",
         "零业务工具轮次 " + fmtNum(data.zero_tool_count || 0)]
      ];
      $("sr-overview-cards").innerHTML = cards.map(function (item) {
        return '<div class="stat-card"><div class="stat-value">' + esc(item[1]) +
          '</div><div class="stat-label">' + esc(item[0]) +
          '</div><div class="stat-sub">' + esc(item[2]) + "</div></div>";
      }).join("");
      updateHeroPills(data, state.settings);
      renderOverviewDetail(data, state.settings);
      apiGet("settings").then(function (sRes) {
        state.settings = unwrap(sRes) || state.settings;
        updateHeroPills(state.overview, state.settings);
        renderOverviewDetail(state.overview, state.settings);
      }).catch(function () { /* optional sync */ });
    }).catch(function (err) {
      $("sr-overview-detail").textContent = "读取失败：" + err.message;
    });
  }

  /* ---------- 2. resources ---------- */
  function loadResources() {
    apiGet("resources").then(function (response) {
      var data = unwrap(response) || {};
      state.resources = Array.isArray(data.resources) ? data.resources : [];
      renderResources();
    }).catch(function (err) { toast("资源加载失败：" + err.message); });
  }
  function renderResources() {
    var counts = { total: state.resources.length, tool: 0, mcp_tool: 0, skill: 0, subagent: 0, always: 0, blocked: 0 };
    state.resources.forEach(function (r) {
      var k = (r.kind && r.kind.value) || r.kind || "";
      if (Object.prototype.hasOwnProperty.call(counts, k)) counts[k] += 1;
      var pol = (r.enrichment && r.enrichment.policy) || "auto";
      if (pol && pol.value) pol = pol.value;
      if (pol === "always_keep") counts.always += 1;
      if (pol === "blacklist") counts.blocked += 1;
    });
    if ($("sr-resource-summary")) {
      $("sr-resource-summary").innerHTML =
        "<span>全部 " + counts.total + "</span>" +
        "<span>Tool " + counts.tool + "</span>" +
        "<span>MCP " + counts.mcp_tool + "</span>" +
        "<span>Skill " + counts.skill + "</span>" +
        "<span>SubAgent " + counts.subagent + "</span>" +
        "<span>一直开启 " + counts.always + "</span>" +
        "<span>已屏蔽 " + counts.blocked + "</span>";
    }

    var term = ($("sr-resource-search").value || "").toLowerCase();
    var kind = $("sr-resource-kind").value;
    var policyFilter = $("sr-resource-policy") ? $("sr-resource-policy").value : "";
    var rows = state.resources.filter(function (r) {
      var k = (r.kind && r.kind.value) || r.kind || "";
      var pol = (r.enrichment && r.enrichment.policy) || "auto";
      if (pol && pol.value) pol = pol.value;
      var haystack = [r.resource_id, r.name, r.origin, r.description, k].join(" ").toLowerCase();
      return (!term || haystack.indexOf(term) >= 0) &&
        (!kind || k === kind) &&
        (!policyFilter || pol === policyFilter);
    });

    $("sr-resource-rows").innerHTML = rows.length ? rows.map(function (r) {
      var idx = state.resources.indexOf(r);
      var policy = (r.enrichment && r.enrichment.policy) || "auto";
      if (policy && policy.value) policy = policy.value;
      var k = (r.kind && r.kind.value) || r.kind || "";
      var origin = r.origin || "builtin";
      var isBuiltin = origin === "builtin" || origin === "astrbot";
      var buttons = ["auto", "always_keep", "blacklist"].map(function (p) {
        var label = p === "auto" ? "自动" : (p === "always_keep" ? "一直开启" : "屏蔽");
        return '<button type="button" class="button btn-mini ' + (policy === p ? "primary" : "ghost") +
          '" data-policy="' + p + '" data-index="' + idx + '">' + label + "</button>";
      }).join("");
      var desc = r.description || (r.enrichment && r.enrichment.custom_desc) || "";
      return '<div class="tool-row"><div>' +
        '<div class="tool-name"><span>' + esc(r.name) + "</span>" +
        '<span class="badge badge-muted">' + esc(k) + "</span>" +
        '<span class="origin' + (isBuiltin ? " builtin" : "") + '">' + esc(origin) + "</span>" +
        '<span class="badge badge-muted">~' + esc(r.estimated_schema_tokens || 0) + " tok</span></div>" +
        '<div class="tool-meta-line"><code>' + esc(r.resource_id) + "</code>" +
        (desc ? " · " + esc(desc.slice(0, 120)) : "") + "</div></div>" +
        '<div class="tool-actions">' + buttons +
        '<button type="button" class="button btn-mini secondary" data-edit="' + idx + '">编辑</button></div></div>';
    }).join("") : '<div class="muted" style="padding:18px;">无匹配资源</div>';

    Array.prototype.forEach.call(document.querySelectorAll("[data-policy]"), function (btn) {
      btn.addEventListener("click", function () {
        var r = state.resources[Number(btn.dataset.index)];
        var enrichment = r.enrichment || {};
        apiPost("resources/override", {
          resource_id: r.resource_id,
          policy: btn.dataset.policy,
          aliases: enrichment.aliases || [],
          use_cases: enrichment.use_cases || [],
          custom_desc: enrichment.custom_desc || "",
          depends_on: enrichment.depends_on || [],
          bound_prompt_ids: enrichment.bound_prompt_ids || []
        }).then(function () {
          toast("已更新策略：" + r.name);
          loadResources();
        }).catch(function (e) { toast("策略更新失败：" + e.message); });
      });
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-edit]"), function (btn) {
      btn.addEventListener("click", function () { openEdit(state.resources[Number(btn.dataset.edit)]); });
    });
  }
  on("sr-resource-search", "input", renderResources);
  on("sr-resource-kind", "change", renderResources);
  on("sr-resource-policy", "change", renderResources);
  on("sr-reindex", "click", function () {
    apiPost("reindex", { force_full: false }).then(function (d) {
      toast("增量重建完成：" + JSON.stringify(unwrap(d)));
      loadResources();
      loadOverview();
    }).catch(function (e) { toast("重建失败：" + e.message); });
  });
  on("sr-reindex-force", "click", function () {
    apiPost("reindex", { force_full: true }).then(function (d) {
      toast("全量重建完成：" + JSON.stringify(unwrap(d)));
      loadResources();
      loadOverview();
    }).catch(function (e) { toast("重建失败：" + e.message); });
  });

  function openEdit(resource) {
    state.editingResource = resource;
    var e = resource.enrichment || {};
    $("sr-modal-title").textContent = "编辑资源：" + resource.name;
    $("sr-edit-aliases").value = (e.aliases || []).join(", ");
    $("sr-edit-usecases").value = (e.use_cases || []).join(", ");
    $("sr-edit-desc").value = e.custom_desc || "";
    $("sr-edit-depends").value = (e.depends_on || []).join(", ");
    $("sr-modal").classList.remove("hidden");
  }
  on("sr-modal-cancel", "click", function () { $("sr-modal").classList.add("hidden"); });
  on("sr-modal-save", "click", function () {
    var r = state.editingResource;
    if (!r) return;
    var e = r.enrichment || {};
    apiPost("resources/override", {
      resource_id: r.resource_id,
      policy: (e.policy && e.policy.value) || e.policy || "auto",
      aliases: splitList($("sr-edit-aliases").value),
      use_cases: splitList($("sr-edit-usecases").value),
      custom_desc: $("sr-edit-desc").value,
      depends_on: splitList($("sr-edit-depends").value),
      bound_prompt_ids: e.bound_prompt_ids || []
    }).then(function () {
      $("sr-modal").classList.add("hidden");
      toast("已保存资源元数据");
      loadResources();
    }).catch(function (err) { toast("保存失败：" + err.message); });
  });

  /* ---------- 3. settings ---------- */
  function fillProviderSelect(selectId, list, currentValue, defaultLabel) {
    var el = $(selectId);
    if (!el) return;
    var cur = String(currentValue || "");
    var seen = {};
    var opts = '<option value="">' + esc(defaultLabel) + "</option>";
    (list || []).forEach(function (p) {
      seen[p.id] = true;
      var text = p.model ? (p.id + " · " + p.model + (p.dim ? " (" + p.dim + "d)" : "")) : p.id;
      opts += '<option value="' + esc(p.id) + '">' + esc(text) +
        (p.available === false ? "（当前不可用）" : "") + "</option>";
    });
    if (cur && !seen[cur]) {
      opts += '<option value="' + esc(cur) + '">' + esc(cur) + "（已配置 / 未在线）</option>";
    }
    el.innerHTML = opts;
    el.value = cur;
  }
  function enumVal(v, fallback) {
    if (v && typeof v === "object" && v.value) return v.value;
    return v != null ? String(v) : fallback;
  }
  function loadSettings() {
    Promise.all([apiGet("settings"), apiGet("overview").then(unwrap)])
      .then(function (pair) {
        var s = unwrap(pair[0]) || {};
        var ov = pair[1] || {};
        state.settings = s;
        state.overview = ov;
        var providers = ov.providers || {};

        $("sr-set-router-mode").value = enumVal(s.router_mode, "on_demand");
        $("sr-set-meta-mode").value = enumVal(s.meta_tool_mode, "always");
        $("sr-set-decision-mode").value = enumVal(s.decision_mode, "off");
        $("sr-set-fallback").value = enumVal(s.ultimate_fallback_strategy, "keep_all");

        fillProviderSelect("sr-set-embed-id", (providers.embedding || {}).providers, s.embedding_provider_id, "自动选择首个可用 Embedding Provider");
        fillProviderSelect("sr-set-rerank-id", (providers.rerank || {}).providers, s.rerank_provider_id, "自动选择首个可用 Rerank Provider");
        fillProviderSelect("sr-set-decision-id", (providers.decision || {}).providers, s.decision_provider_id, "使用 AstrBot 默认 Decision Provider");

        $("sr-set-always-keep").value = (s.always_keep_resources || []).join("\n");
        $("sr-set-vector-k").value = s.vector_top_k != null ? s.vector_top_k : 30;
        $("sr-set-bm25-k").value = s.bm25_top_k != null ? s.bm25_top_k : 20;
        $("sr-set-rerank-max").value = s.rerank_max_candidates != null ? s.rerank_max_candidates : 30;
        $("sr-set-final-k").value = s.final_top_k != null ? s.final_top_k : 10;
        $("sr-set-low").value = s.low_threshold != null ? s.low_threshold : 0.06;
        $("sr-set-gray").value = s.gray_keep_threshold != null ? s.gray_keep_threshold : 0.08;
        $("sr-set-high").value = s.high_threshold != null ? s.high_threshold : 0.20;
        $("sr-set-dropoff").value = s.dropoff_ratio != null ? s.dropoff_ratio : 0.35;
        $("sr-set-embed-ms").value = s.embed_timeout_ms != null ? s.embed_timeout_ms : 2500;
        $("sr-set-rerank-ms").value = s.rerank_timeout_ms != null ? s.rerank_timeout_ms : 2500;
        $("sr-set-idx-ms").value = s.embed_index_timeout_ms != null ? s.embed_index_timeout_ms : 20000;
        $("sr-set-idx-batch").value = s.embed_index_batch_size != null ? s.embed_index_batch_size : 8;
      }).catch(function (err) { toast("配置读取失败：" + err.message); });
  }
  on("sr-settings-reload", "click", loadSettings);
  on("sr-settings-save", "click", function () {
    var payload = {
      router_mode: $("sr-set-router-mode").value,
      meta_tool_mode: $("sr-set-meta-mode").value,
      decision_mode: $("sr-set-decision-mode").value,
      ultimate_fallback_strategy: $("sr-set-fallback").value,
      embedding_provider_id: $("sr-set-embed-id").value,
      rerank_provider_id: $("sr-set-rerank-id").value,
      decision_provider_id: $("sr-set-decision-id").value,
      always_keep_resources: splitList($("sr-set-always-keep").value),
      vector_top_k: parseInt($("sr-set-vector-k").value, 10),
      bm25_top_k: parseInt($("sr-set-bm25-k").value, 10),
      rerank_max_candidates: parseInt($("sr-set-rerank-max").value, 10),
      final_top_k: parseInt($("sr-set-final-k").value, 10),
      low_threshold: parseFloat($("sr-set-low").value),
      gray_keep_threshold: parseFloat($("sr-set-gray").value),
      high_threshold: parseFloat($("sr-set-high").value),
      dropoff_ratio: parseFloat($("sr-set-dropoff").value),
      embed_timeout_ms: parseInt($("sr-set-embed-ms").value, 10),
      rerank_timeout_ms: parseInt($("sr-set-rerank-ms").value, 10),
      embed_index_timeout_ms: parseInt($("sr-set-idx-ms").value, 10),
      embed_index_batch_size: parseInt($("sr-set-idx-batch").value, 10)
    };
    apiPost("settings/save", payload).then(function (res) {
      state.settings = unwrap(res) || payload;
      toast("设置已保存并生效");
      loadOverview();
    }).catch(function (err) { toast("保存失败：" + err.message); });
  });

  /* ---------- 4. prompt router ---------- */
  function openPromptModal(fragment) {
    var p = fragment || {};
    state.editingPromptId = p.fragment_id || null;
    $("sr-prompt-modal-title").textContent = state.editingPromptId ? "编辑提示词片段" : "新建提示词片段";
    $("sr-pf-id").value = p.fragment_id || "";
    $("sr-pf-id").disabled = !!state.editingPromptId;
    $("sr-pf-title").value = p.title || "";
    $("sr-pf-plugin").value = p.source_plugin || "";
    $("sr-pf-priority").value = p.priority != null ? p.priority : 0;
    $("sr-pf-bind").value = (p.bind_resources || []).join(", ");
    $("sr-pf-always").checked = !!p.always_keep;
    $("sr-pf-enabled").checked = p.enabled !== false;
    $("sr-pf-content").value = p.content || "";
    $("sr-prompt-modal").classList.remove("hidden");
  }
  function loadPrompts() {
    apiGet("prompts").then(function (response) {
      var data = unwrap(response) || {};
      state.prompts = Array.isArray(data.prompts) ? data.prompts : [];
      $("sr-prompt-list").innerHTML = state.prompts.length ? state.prompts.map(function (p, i) {
        return '<div class="prompt-item"><div class="prompt-head"><div><b>' + esc(p.title || p.fragment_id) +
          '</b> <code class="small muted">' + esc(p.fragment_id) + '</code></div>' +
          '<div class="native-actions"><span class="badge ' + (p.always_keep ? "badge-ok" : "badge-muted") + '">' +
          (p.always_keep ? "一直开启" : "按需加载") + "</span>" +
          (p.enabled === false ? '<span class="badge badge-filtered">已停用</span>' : "") + "</div></div>" +
          '<pre class="code-block">' + esc(p.content) + "</pre>" +
          '<div class="muted small" style="margin:6px 0 8px;">绑定资源：' +
          esc((p.bind_resources || []).join(", ") || "无") +
          (p.source_plugin ? " · 来源：" + esc(p.source_plugin) : "") + "</div>" +
          '<div class="native-actions"><button type="button" class="button btn-mini secondary" data-prompt-edit="' + i + '">编辑</button>' +
          '<button type="button" class="button btn-mini ghost" data-prompt-del="' + i + '">删除</button></div></div>';
      }).join("") : '<div class="muted">暂无提示词片段，点击右上角「新建提示词片段」创建。</div>';
      Array.prototype.forEach.call(document.querySelectorAll("[data-prompt-edit]"), function (btn) {
        btn.addEventListener("click", function () {
          openPromptModal(state.prompts[Number(btn.dataset.promptEdit)]);
        });
      });
      Array.prototype.forEach.call(document.querySelectorAll("[data-prompt-del]"), function (btn) {
        btn.addEventListener("click", function () {
          var p = state.prompts[Number(btn.dataset.promptDel)];
          apiPost("prompts/delete", { fragment_id: p.fragment_id })
            .then(function () { toast("已删除片段：" + p.fragment_id); loadPrompts(); })
            .catch(function (e) { toast("删除失败：" + e.message); });
        });
      });
    }).catch(function (e) { toast("提示词加载失败：" + e.message); });
  }
  on("sr-prompt-add", "click", function () { openPromptModal(null); });
  on("sr-prompt-modal-cancel", "click", function () { $("sr-prompt-modal").classList.add("hidden"); });
  on("sr-prompt-modal-save", "click", function () {
    var fid = ($("sr-pf-id").value || "").trim();
    if (!fid) { toast("请填写片段 ID"); return; }
    apiPost("prompts/save", {
      fragment_id: fid,
      title: $("sr-pf-title").value || fid,
      source_plugin: $("sr-pf-plugin").value || "",
      priority: parseInt($("sr-pf-priority").value || "0", 10) || 0,
      bind_resources: splitList($("sr-pf-bind").value),
      always_keep: !!$("sr-pf-always").checked,
      enabled: !!$("sr-pf-enabled").checked,
      content: $("sr-pf-content").value || ""
    }).then(function () {
      $("sr-prompt-modal").classList.add("hidden");
      toast("提示词片段已保存");
      loadPrompts();
    }).catch(function (e) { toast("保存失败：" + e.message); });
  });

  /* ---------- 5. playground ---------- */
  Array.prototype.forEach.call(document.querySelectorAll("[data-sample]"), function (btn) {
    btn.addEventListener("click", function () {
      var input = $("sr-play-prompt");
      if (input) input.value = btn.dataset.sample || "";
    });
  });
  on("sr-play-run", "click", function () {
    var contexts = [];
    try { contexts = JSON.parse($("sr-play-context").value || "[]"); } catch (e) {
      toast("历史对话 JSON 解析失败"); return;
    }
    var prompt = $("sr-play-prompt").value || "";
    if ($("sr-play-coref").checked && !contexts.length) {
      contexts = [{ role: "user", content: "刚才那个视频" }];
    }
    $("sr-play-result").innerHTML = '<div class="muted">路由计算中…</div>';
    apiPost("playground", { prompt: prompt, contexts: contexts, umo: "playground:session" })
      .then(function (response) {
        var d = unwrap(response) || {};
        var candidates = d.candidates || d.stages || [];
        var lat = d.latency_ms || {};
        var degraded = d.degraded_stages || [];
        var html = '<div class="card-heading"><div><div class="section-kicker">Routing Diagnostics</div>' +
          "<h2>路由诊断结果</h2></div>" +
          '<span class="badge ' + (degraded.length ? "badge-warn" : "badge-ok") + '">' +
          (degraded.length ? "降级：" + esc(degraded.join(", ")) : "全链路正常") + "</span></div>";
        html += '<div class="hero-meta" style="margin-top:0;margin-bottom:12px;">' +
          '<span class="status-pill">Token <b>' + esc(d.tokens_before) + " → " + esc(d.tokens_after) + "</b></span>" +
          '<span class="status-pill">保留工具 <b>' + esc(d.selected_tool_count) + " / " + esc(d.initial_tool_count) + "</b></span>" +
          '<span class="status-pill">Embedding ' + fmtNum(lat.embedding) + " ms</span>" +
          '<span class="status-pill">Rerank ' + fmtNum(lat.rerank) + " ms</span>" +
          '<span class="status-pill">Decision ' + fmtNum(lat.decision) + " ms</span></div>";
        if (d.query_retrieval) {
          html += '<div class="notice" style="margin-bottom:12px;">检索文本：' + esc(d.query_retrieval) + "</div>";
        }
        if (Array.isArray(candidates)) {
          html += candidates.map(function (c) {
            var score = Number(c.rerank_score != null ? c.rerank_score : (c.wrrf_score || 0));
            var width = Math.max(0, Math.min(100, score * 100));
            return '<div class="candidate"><div class="candidate-head"><b>' + esc(c.name || c.resource_id) +
              "</b>" + badge(c.reason) + "</div>" +
              '<div class="score-track"><div class="score-fill" style="width:' + width + '%"></div></div>' +
              '<div class="muted small">Rerank ' + esc(c.rerank_score) + " · WRRF " + esc(c.wrrf_score) +
              " · Dense " + esc(c.dense_score) + " · BM25 " + esc(c.bm25_score) + "</div></div>";
          }).join("");
        } else {
          html += '<pre class="code-block">' + esc(JSON.stringify(candidates, null, 2)) + "</pre>";
        }
        html += '<details><summary>完整阶段数据</summary><pre class="code-block">' +
          esc(JSON.stringify(d, null, 2)) + "</pre></details>";
        $("sr-play-result").innerHTML = html;
      }).catch(function (e) { $("sr-play-result").textContent = "干跑失败：" + e.message; });
  });

  /* ---------- 6. traces + calibration ---------- */
  function loadTraces() {
    var degraded = $("sr-trace-degraded").checked ? "true" : "false";
    var limit = $("sr-trace-limit").value || 50;
    apiGet("traces", { degraded_only: degraded, limit: limit })
      .then(function (response) {
        var d = unwrap(response) || {};
        var traces = Array.isArray(d.traces) ? d.traces : [];
        $("sr-trace-list").innerHTML = traces.length ? traces.map(function (t) {
          var degradedList = t.degraded_stages || [];
          return '<div class="trace-item"><div class="trace-head"><b>' + esc(t.query_preview || "(空查询)") +
            '</b><span class="muted small">' + esc(new Date(t.created_at * 1000).toLocaleString()) + "</span></div>" +
            '<div class="muted small">' + esc(t.umo) + " · 工具 " + esc(t.initial_tool_count) +
            " → " + esc(t.selected_tool_count) + " · Token " + esc(t.tokens_before) + " → " + esc(t.tokens_after) +
            " · 降级：" + esc(degradedList.join(", ") || "无") + "</div></div>";
        }).join("") : '<div class="muted">暂无符合条件的决策轨迹</div>';
      }).catch(function (e) { $("sr-trace-list").textContent = "读取失败：" + e.message; });
  }
  on("sr-trace-refresh", "click", loadTraces);
  on("sr-trace-degraded", "change", loadTraces);
  on("sr-cal-run", "click", function () {
    var file = $("sr-cal-file").files && $("sr-cal-file").files[0];
    if (!file) { toast("请先选择 JSONL 文件"); return; }
    var reader = new FileReader();
    reader.onload = function () {
      var rows = String(reader.result || "").split(/\r?\n/).filter(Boolean).map(function (line) {
        try { return JSON.parse(line); } catch (e) { return null; }
      }).filter(Boolean);
      $("sr-cal-result").textContent = "校准中…";
      apiPost("calibrate", { rows: rows }).then(function (response) {
        var d = unwrap(response) || {};
        $("sr-cal-result").textContent =
          "推荐阈值：" + JSON.stringify(d.recommended || {}, null, 2) +
          "\n指标：" + JSON.stringify(d.metrics || {}, null, 2);
      }).catch(function (e) { $("sr-cal-result").textContent = "校准失败：" + e.message; });
    };
    reader.readAsText(file);
  });
})();
