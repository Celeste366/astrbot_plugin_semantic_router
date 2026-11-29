/* Semantic Router console. IMPORTANT: endpoint arguments NEVER contain the
   plugin-name prefix — the host bridge prepends it automatically. */
(function () {
  "use strict";

  var view = window.AstrBotPluginView || null;
  var state = { resources: [], prompts: [], editingResource: null, current: "overview" };

  function $(id) { return document.getElementById(id); }
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function splitList(value) {
    return String(value || "").split(/[,，]/).map(function (s) { return s.trim(); }).filter(Boolean);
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
    banner.textContent = message;
    banner.classList.remove("hidden");
    setTimeout(function () { banner.classList.add("hidden"); }, 3500);
  }
  function badge(reason) {
    var kept = /confidence|recall|keep|retained|approved|pinned|protected|sticky|loaded|completed|meta_tool/i.test(reason || "");
    return '<span class="badge ' + (kept ? "badge-ok" : "badge-filtered") + '">' + esc(reason) + "</span>";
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
    // No explicit theme from the host: keep whatever the host already injected
    // (e.g. data-theme="dark" on <html>); only fall back to OS preference.
    var existing = (document.documentElement.getAttribute("data-theme") || "").toLowerCase();
    if (existing === "dark" || existing === "light") return;
    var prefersDark = window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.setAttribute("data-theme", prefersDark ? "dark" : "light");
  }
  function boot() {
    if (!view) return;
    // bridge-sdk variants: ready() may resolve a Promise, return a context,
    // take a callback, or return undefined. Never let one variant break boot().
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
  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (tab) {
    tab.addEventListener("click", function () {
      state.current = tab.dataset.page;
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
        t.classList.toggle("active", t === tab);
      });
      Array.prototype.forEach.call(document.querySelectorAll(".page"), function (p) {
        p.classList.toggle("active", p.id === "page-" + state.current);
      });
      if (state.current === "resources") loadResources();
      if (state.current === "prompts") loadPrompts();
      if (state.current === "traces") loadTraces();
    });
  });
  $("sr-refresh").addEventListener("click", function () { loadOverview(); });

  /* ---------- 1. overview ---------- */
  function loadOverview() {
    apiGet("overview").then(function (response) {
      var data = unwrap(response) || {};
      var cards = [
        ["索引资源", data.indexed_resources != null ? data.indexed_resources : data.resource_count],
        ["近 24 小时节省 Token", data.tokens_saved],
        ["平均延迟 (ms)", data.avg_latency_ms],
        ["P95 延迟 (ms)", data.p95_latency_ms]
      ];
      $("sr-overview-cards").innerHTML = cards.map(function (item) {
        return '<div class="stat-card"><div class="stat-value">' + esc(item[1] == null ? "—" : item[1]) +
          '</div><div class="stat-label">' + esc(item[0]) + "</div></div>";
      }).join("");
      $("sr-overview-detail").innerHTML =
        "<p>工作模式：<b>" + esc(data.router_mode || data.mode || "—") + "</b></p>" +
        "<pre class='code-block'>" + esc(JSON.stringify(data, null, 2)) + "</pre>";
      $("sr-mode").textContent = String(data.router_mode || data.mode || "unknown");
      if (data.decision_conflict || data.conflict) {
        $("sr-conflict").textContent = "检测到 astrbot_plugin_decision 仍开启工具决策，请关闭 tools_subagents_decision_enabled 以避免冲突。";
        $("sr-conflict").classList.remove("hidden");
      }
    }).catch(function (err) { $("sr-overview-detail").textContent = "读取失败：" + err.message; });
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
    var term = ($("sr-resource-search").value || "").toLowerCase();
    var kind = $("sr-resource-kind").value;
    var rows = state.resources.filter(function (r) {
      var haystack = [r.resource_id, r.name, r.origin, (r.kind && r.kind.value) || r.kind].join(" ").toLowerCase();
      var k = (r.kind && r.kind.value) || r.kind || "";
      return (!term || haystack.indexOf(term) >= 0) && (!kind || k === kind);
    });
    $("sr-resource-rows").innerHTML = rows.length ? rows.map(function (r, i) {
      var policy = (r.enrichment && r.enrichment.policy) || "auto";
      if (policy && policy.value) policy = policy.value;
      var k = (r.kind && r.kind.value) || r.kind || "";
      var buttons = ["auto", "always_keep", "blacklist"].map(function (p) {
        var label = p === "auto" ? "自动" : (p === "always_keep" ? "一直开启" : "屏蔽");
        return '<button class="btn btn-mini ' + (policy === p ? "btn-primary" : "btn-ghost") +
          '" data-policy="' + p + '" data-index="' + state.resources.indexOf(r) + '">' + label + "</button>";
      }).join("");
      return "<tr><td><b>" + esc(r.name) + "</b><br><code>" + esc(r.resource_id) + "</code></td>" +
        "<td>" + esc(k) + "</td><td>" + esc(r.origin) + "</td><td>" + esc(r.estimated_schema_tokens) + "</td>" +
        "<td>" + buttons + "</td><td><button class='btn btn-mini btn-ghost' data-edit='" +
        state.resources.indexOf(r) + "'>编辑</button></td></tr>";
    }).join("") : '<tr><td colspan="6" class="muted">无匹配资源</td></tr>';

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
        }).then(function () { loadResources(); }).catch(function (e) { toast("策略更新失败：" + e.message); });
      });
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-edit]"), function (btn) {
      btn.addEventListener("click", function () { openEdit(state.resources[Number(btn.dataset.edit)]); });
    });
  }
  $("sr-resource-search").addEventListener("input", renderResources);
  $("sr-resource-kind").addEventListener("change", renderResources);
  $("sr-reindex").addEventListener("click", function () {
    apiPost("reindex", { force_full: false }).then(function (d) { toast("重建完成：" + JSON.stringify(unwrap(d))); })
      .catch(function (e) { toast("重建失败：" + e.message); });
  });

  function openEdit(resource) {
    state.editingResource = resource;
    var e = resource.enrichment || {};
    $("sr-modal-title").textContent = "编辑：" + resource.name;
    $("sr-edit-aliases").value = (e.aliases || []).join(", ");
    $("sr-edit-usecases").value = (e.use_cases || []).join(", ");
    $("sr-edit-desc").value = e.custom_desc || "";
    $("sr-edit-depends").value = (e.depends_on || []).join(", ");
    $("sr-modal").classList.remove("hidden");
  }
  $("sr-modal-cancel").addEventListener("click", function () { $("sr-modal").classList.add("hidden"); });
  $("sr-modal-save").addEventListener("click", function () {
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
    }).then(function () { $("sr-modal").classList.add("hidden"); loadResources(); })
      .catch(function (err) { toast("保存失败：" + err.message); });
  });

  /* ---------- 3. prompt router ---------- */
  function loadPrompts() {
    apiGet("prompts").then(function (response) {
      var data = unwrap(response) || {};
      state.prompts = Array.isArray(data.prompts) ? data.prompts : [];
      $("sr-prompt-list").innerHTML = state.prompts.length ? state.prompts.map(function (p, i) {
        return '<div class="prompt-item"><div class="prompt-head"><b>' + esc(p.title || p.fragment_id) +
          '</b><span class="badge ' + (p.always_keep ? "badge-ok" : "badge-muted") + '">' +
          (p.always_keep ? "一直开启" : "按需加载") + "</span></div>" +
          '<pre class="code-block">' + esc(p.content) + "</pre>" +
          '<div class="muted">绑定资源：' + esc((p.bind_resources || []).join(", ") || "无") + "</div>" +
          '<button class="btn btn-mini btn-ghost" data-prompt-edit="' + i + '">编辑</button>' +
          '<button class="btn btn-mini btn-ghost" data-prompt-del="' + i + '">删除</button></div>';
      }).join("") : '<div class="panel muted">暂无提示词片段</div>';
      Array.prototype.forEach.call(document.querySelectorAll("[data-prompt-edit]"), function (btn) {
        btn.addEventListener("click", function () {
          var p = state.prompts[Number(btn.dataset.promptEdit)];
          var title = window.prompt("标题", p.title || "");
          if (title == null) return;
          var content = window.prompt("内容", p.content || "");
          if (content == null) return;
          apiPost("prompts/save", {
            fragment_id: p.fragment_id, title: title, content: content,
            source_plugin: p.source_plugin || "", bind_resources: p.bind_resources || [],
            always_keep: !!p.always_keep, enabled: p.enabled !== false, priority: p.priority || 0
          }).then(loadPrompts).catch(function (e) { toast("保存失败：" + e.message); });
        });
      });
      Array.prototype.forEach.call(document.querySelectorAll("[data-prompt-del]"), function (btn) {
        btn.addEventListener("click", function () {
          var p = state.prompts[Number(btn.dataset.promptDel)];
          apiPost("prompts/delete", { fragment_id: p.fragment_id })
            .then(loadPrompts).catch(function (e) { toast("删除失败：" + e.message); });
        });
      });
    }).catch(function (e) { toast("提示词加载失败：" + e.message); });
  }
  $("sr-prompt-add").addEventListener("click", function () {
    var id = window.prompt("片段 ID（英文/下划线）");
    if (!id) return;
    var title = window.prompt("标题", id) || id;
    var content = window.prompt("内容") || "";
    apiPost("prompts/save", { fragment_id: id, title: title, content: content, bind_resources: [] })
      .then(loadPrompts).catch(function (e) { toast("新建失败：" + e.message); });
  });

  /* ---------- 4. playground ---------- */
  $("sr-play-run").addEventListener("click", function () {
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
        var html = "<h2>路由结果</h2>";
        if (d.query_retrieval) {
          html += '<div class="muted">检索文本：' + esc(d.query_retrieval) + "</div>";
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

  /* ---------- 5. traces + calibration ---------- */
  function loadTraces() {
    var degraded = $("sr-trace-degraded").checked ? "true" : "false";
    var limit = $("sr-trace-limit").value || 50;
    apiGet("traces", { degraded_only: degraded, limit: limit })
      .then(function (response) {
        var d = unwrap(response) || {};
        var traces = Array.isArray(d.traces) ? d.traces : [];
        $("sr-trace-list").innerHTML = traces.length ? traces.map(function (t) {
          return '<div class="trace-item"><div class="trace-head"><b>' + esc(t.query_preview) +
            '</b><span class="muted">' + esc(new Date(t.created_at * 1000).toLocaleString()) + "</span></div>" +
            '<div class="muted small">' + esc(t.umo) + " · 工具 " + esc(t.initial_tool_count) +
            " → " + esc(t.selected_tool_count) + " · 降级 " +
            esc((t.degraded_stages || []).join(", ") || "无") + "</div></div>";
        }).join("") : '<div class="muted">暂无轨迹</div>';
      }).catch(function (e) { $("sr-trace-list").textContent = "读取失败：" + e.message; });
  }
  $("sr-trace-refresh").addEventListener("click", loadTraces);
  $("sr-trace-degraded").addEventListener("change", loadTraces);
  $("sr-cal-run").addEventListener("click", function () {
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
