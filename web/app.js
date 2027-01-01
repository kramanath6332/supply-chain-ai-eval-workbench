(() => {
  const INVALID_TOKEN = "expired.invalid.token";

  const state = {
    v1SessionId: null,
    userToken: null,
    userRole: "designer",
    adminToken: null,
    conversation: [],
    mode: "user",
    adminTab: "benchmarks",
    health: null,
    benchmarks: null,
    benchView: "evals",
    allocNet: "northeast_apparel",
    traces: [],
    selectedTraceId: null,
    selectedSpanId: null,
    busy: false,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(v) {
    return String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");
  }

  function renderMarkdown(rawText) {
    const lines = String(rawText ?? "").replace(/\r\n/g, "\n").split("\n");
    const blocks = [];
    let para = [];
    let listTag = null;
    let listItems = [];

    const flushPara = () => {
      if (para.length) {
        blocks.push(`<p>${para.join("<br />")}</p>`);
        para = [];
      }
    };
    const flushList = () => {
      if (listTag && listItems.length) {
        blocks.push(`<${listTag}>${listItems.map((it) => `<li>${it}</li>`).join("")}</${listTag}>`);
        listTag = null;
        listItems = [];
      }
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        flushPara();
        flushList();
        continue;
      }
      const olMatch = rawLine.match(/^\s*\d+\.\s+(.*)$/);
      const ulMatch = rawLine.match(/^\s*[-*]\s+(.*)$/);
      const hMatch = rawLine.match(/^\s*#{1,4}\s+(.*)$/);
      if (olMatch) {
        flushPara();
        if (listTag && listTag !== "ol") flushList();
        listTag = "ol";
        listItems.push(renderInlineMarkdown(esc(olMatch[1])));
      } else if (ulMatch) {
        flushPara();
        if (listTag && listTag !== "ul") flushList();
        listTag = "ul";
        listItems.push(renderInlineMarkdown(esc(ulMatch[1])));
      } else if (hMatch) {
        flushPara();
        flushList();
        blocks.push(`<h4 class="md-heading">${renderInlineMarkdown(esc(hMatch[1]))}</h4>`);
      } else {
        flushList();
        para.push(renderInlineMarkdown(esc(rawLine)));
      }
    }
    flushPara();
    flushList();
    return blocks.join("");
  }

  function fmtSec(ms) {
    const n = Number(ms || 0);
    return `${(n / 1000).toFixed(n >= 10000 ? 1 : 2)}s`;
  }

  function fmtTagLabel(type) {
    const map = {
      security: "Access",
      planning: "Working",
      thought: "Note",
      tool_call: "Analysis",
      observation: "Result",
      critic: "Verified",
      error: "Error",
      step: "Step",
    };
    return map[type] || "Step";
  }

  function roleLabel(role) {
    const map = {
      designer: "Designer",
      inventory_planner: "Inventory Planner",
      sourcing_engineer: "Sourcing Engineer",
      read_only_viewer: "Read-Only Viewer",
      admin: "Admin",
      unauthorized: "Unauthorized",
    };
    return map[role] || String(role || "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function regionLabel(code) {
    const map = {
      tier1_asia: "Asia (Tier 1)",
      tier2_asia: "South / SE Asia",
      near_shore_latam: "Latin America",
      domestic_us: "Made in USA",
    };
    return map[code] || code || "—";
  }

  function statusPillFromDto(dto) {
    const st = dto.status || "";
    const text = dto.status_label || "Verified";
    if (st === "approved_for_human_review") return { cls: "ok", text };
    if (st.includes("denied")) return { cls: "bad", text };
    if (st.includes("rejected")) return { cls: "warn", text };
    return { cls: "warn", text };
  }

  function authHeaders(token) {
    return { Authorization: `Bearer ${token || INVALID_TOKEN}` };
  }

  function tokenIsValidToggle() {
    const el = $("#setting-token-valid");
    return el ? el.checked : true;
  }

  async function mintDemoToken(role) {
    const res = await fetch("/api/v1/auth/demo-token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role }),
    });
    if (!res.ok) throw new Error(`Token mint rejected (${res.status})`);
    const data = await res.json();
    return data.access_token;
  }

  async function ensureUserSession(roleOverride = null, forceNew = false) {
    const role = roleOverride || $("#setting-role")?.value || state.userRole || "designer";
    if (roleOverride && $("#setting-role")) $("#setting-role").value = roleOverride;
    $("#active-role-chip").textContent = role;

    if (!tokenIsValidToggle() || role === "unauthorized") {
      state.userRole = role;
      state.userToken = INVALID_TOKEN;
      if (forceNew) state.v1SessionId = null;
      return { token: INVALID_TOKEN, sessionId: state.v1SessionId || "unauthenticated", valid: false };
    }

    const needMint = forceNew || !state.userToken || state.userToken === INVALID_TOKEN || state.userRole !== role;
    if (needMint) {
      state.userToken = await mintDemoToken(role);
      state.userRole = role;
      state.v1SessionId = null;
    }

    if (!state.v1SessionId) {
      const res = await fetch("/api/v1/sessions", {
        method: "POST",
        headers: authHeaders(state.userToken),
      });
      if (!res.ok) throw new Error(`Session create failed (${res.status})`);
      const sess = await res.json();
      state.v1SessionId = sess.session_id;
    }
    return { token: state.userToken, sessionId: state.v1SessionId, valid: true };
  }

  async function ensureAdminToken() {
    if (!state.adminToken) state.adminToken = await mintDemoToken("admin");
    return state.adminToken;
  }

  async function downloadTemplateFile(filename) {
    try {
      const sess = await ensureUserSession();
      const token = sess.valid ? sess.token : await ensureAdminToken();
      const res = await fetch(`/api/v1/templates/${encodeURIComponent(filename)}`, {
        headers: authHeaders(token),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      alert(`Unable to download template: ${err.message}`);
    }
  }

  // ---- Navigation (User = Pure Agentic A2UI; Admin = Evals, Templates, Traces, Audit & DV2.0) ----
  function switchMode(mode) {
    state.mode = mode === "admin" ? "admin" : "user";
    $$(".tab").forEach((b) => {
      const on = b.dataset.mode === state.mode;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    $("#view-agent").classList.toggle("active", state.mode === "user");
    $("#view-admin").classList.toggle("active", state.mode === "admin");
    if (state.mode === "admin") switchAdminTab(state.adminTab);
  }

  function switchAdminTab(tab) {
    state.adminTab = tab;
    $$("[data-atab]").forEach((b) => b.classList.toggle("active", b.dataset.atab === tab));
    $$(".admin-pane").forEach((p) => p.classList.toggle("active", p.id === `admin-${tab}`));
    if (tab === "benchmarks") loadBenchmarks();
    if (tab === "traces") loadTraces();
    if (tab === "audit") loadAuditLog();
    if (tab === "vault") loadDataVaultSummary();
  }

  $$(".tab").forEach((btn) => btn.addEventListener("click", () => switchMode(btn.dataset.mode)));
  $$("[data-atab]").forEach((btn) => btn.addEventListener("click", () => switchAdminTab(btn.dataset.atab)));
  $$("[data-template]").forEach((btn) =>
    btn.addEventListener("click", () => downloadTemplateFile(btn.dataset.template))
  );

  // ---- Settings Panel ----
  const settingsDrawer = $("#settings-drawer");
  $("#settings-toggle").addEventListener("click", () => settingsDrawer.classList.toggle("hidden"));
  $("#settings-close").addEventListener("click", () => settingsDrawer.classList.add("hidden"));
  $("#setting-role").addEventListener("change", async (e) => {
    const newRole = e.target.value;
    state.v1SessionId = null;
    state.userToken = null;
    state.userRole = newRole;
    $("#active-role-chip").textContent = newRole;
    try {
      await ensureUserSession(newRole, true);
    } catch {
      // handled gracefully on next request
    }
  });

  async function initHealth() {
    try {
      const res = await fetch("/api/v1/health");
      const h = await res.json();
      state.health = h;

      const roleSel = $("#setting-role");
      const roles = Array.from(new Set([...(h.roles || []), "unauthorized"]));
      roleSel.innerHTML = roles
        .map((r) => `<option value="${esc(r)}">${esc(roleLabel(r))}</option>`)
        .join("");
      roleSel.value = "designer";
      $("#active-role-chip").textContent = "designer";

      const dotWrap = $("#ollama-status");
      const infoEl = $("#server-backend-info");
      const backupCount = Math.max(0, (h.fallback_chain || []).length - 1);
      const backupSuffix = backupCount > 0 ? ` · ${backupCount} backup${backupCount > 1 ? "s" : ""} ready` : "";
      if (h.provider === "gemini" && h.gemini_configured) {
        const label = `Gemini live · ${h.model || "flash"}`;
        dotWrap.innerHTML = `<span class="dot live"></span><span class="status-text">${esc(label)}</span>`;
        if (infoEl) infoEl.textContent = `Gemini (${h.model || "flash"})${backupSuffix}`;
      } else if (h.ollama_connected) {
        const label = `Ollama live · ${h.model || "local"}`;
        dotWrap.innerHTML = `<span class="dot live"></span><span class="status-text">${esc(label)}</span>`;
        if (infoEl) infoEl.textContent = `Local Ollama (${h.model || "local"})`;
      } else {
        dotWrap.innerHTML = `<span class="dot offline"></span><span class="status-text">Backend offline</span>`;
        if (infoEl) infoEl.textContent = `${h.provider || "unknown"} (offline)`;
      }

      await ensureUserSession("designer", true);
    } catch {
      $("#ollama-status").innerHTML = `<span class="dot offline"></span><span class="status-text">Offline</span>`;
      const infoEl = $("#server-backend-info");
      if (infoEl) infoEl.textContent = "Unavailable";
    }
  }

  // ---- Bidirectional A2UI v1.0 Handlers ----
  function formatBatchRowsForA2ui(rows) {
    return (rows || []).map((x) => [
      String(x.style_id || ""),
      regionLabel(x.region),
      x.landed_usd != null ? `$${Number(x.landed_usd).toFixed(2)}` : "—",
      x.p10_usd != null ? `$${Number(x.p10_usd).toFixed(2)}–$${Number(x.p90_usd).toFixed(2)}` : "—",
      x.tariff_pct != null ? `${x.tariff_pct}%` : "—",
      x.usa_usd != null ? `$${Number(x.usa_usd).toFixed(2)}` : "—",
    ]);
  }

  const a2uiHandlers = {
    onAction: async (userAction, surfaceApi) => {
      if (userAction.name === "download_bom_template") {
        await downloadTemplateFile("garment_bom_template.csv");
        return;
      }
      try {
        const sess = await ensureUserSession();
        const res = await fetch("/api/v1/a2ui/action", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders(sess.token) },
          body: JSON.stringify({
            version: "1.0",
            userAction,
          }),
        });
        if (!res.ok) {
          let detail = `Action rejected (${res.status})`;
          try {
            const errJson = await res.json();
            if (errJson.detail) detail = errJson.detail;
          } catch {
            // keep fallback detail
          }
          surfaceApi.setStatus(detail, "bad");
          return;
        }
        const data = await res.json();
        if (Array.isArray(data.a2ui_messages) && data.a2ui_messages.length) {
          surfaceApi.applyMessages(data.a2ui_messages);
        }
      } catch (err) {
        surfaceApi.setStatus(err.message || "Action failed", "bad");
      }
    },
    onUpload: async ({ surfaceId, file }, surfaceApi) => {
      try {
        const sess = await ensureUserSession();
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch("/api/v1/costing/batch", {
          method: "POST",
          headers: authHeaders(sess.token),
          body: fd,
        });
        if (!res.ok) {
          let detail = `Upload rejected (${res.status})`;
          try {
            const errJson = await res.json();
            if (errJson.detail) detail = errJson.detail;
          } catch {
            // keep fallback detail
          }
          surfaceApi.setStatus(detail, "bad");
          return;
        }
        const data = await res.json();
        const tableRows = formatBatchRowsForA2ui(data.rows || []);
        surfaceApi.applyMessages([
          {
            version: "1.0",
            updateDataModel: {
              surfaceId,
              path: "/batch",
              value: {
                headers: ["Style", "Region", "Landed / Unit", "80% Range", "Eff. Duty", "Made in USA"],
                rows: tableRows,
                statusNote: `Scored ${tableRows.length} uploaded style(s) from ${file.name} and persisted to Data Vault 2.0.`,
              },
            },
          },
        ]);
      } catch (err) {
        surfaceApi.setStatus(err.message || "Upload failed", "bad");
      }
    },
  };

  // ---- Chat & Live Thinking Process ----
  function appendThinkingStep(stepsEl, entry) {
    const type = entry.type || "step";
    const row = document.createElement("div");
    row.className = "t-step";
    row.innerHTML = `
      <span class="t-time">${fmtSec(entry.elapsed_ms)}</span>
      <span class="t-tag ${esc(type)}">${esc(fmtTagLabel(type))}</span>
      <span class="t-msg">${esc(entry.message || "")}</span>
    `;
    stepsEl.appendChild(row);
  }

  function updateExportButtons() {
    const hasTurns = state.conversation.length > 0;
    const copyBtn = $("#copy-chat-btn");
    const pdfBtn = $("#export-pdf-btn");
    if (copyBtn) copyBtn.disabled = !hasTurns;
    if (pdfBtn) pdfBtn.disabled = !hasTurns;
  }

  function renderSourcesFromDto(dto) {
    const sources = dto.sources || [];
    if (!sources.length) return "";
    const links = sources
      .filter((s) => s.url && /^https?:\/\//i.test(s.url))
      .map((s) => `<a class="source-chip" href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.label || s.url)}</a>`)
      .join("");
    if (!links) return "";
    return `<div class="source-links"><span class="source-label">Sources:</span>${links}</div>`;
  }

  function buildConversationMarkdown() {
    const lines = [
      "# Supply-Chain AI Workbench — Verified Decision Report",
      "",
      `- **Session:** \`${state.v1SessionId || "session"}\``,
      `- **Generated:** ${new Date().toISOString()}`,
      `- **Data Provenance:** U.S. Census MRTS, BLS PPI/OEWS, USITC HTS Ch. 61/62, UCI #597 (MIT, non-proprietary)`,
      "",
      "---",
      "",
    ];
    state.conversation.forEach((t, idx) => {
      lines.push(`## Turn ${idx + 1} — ${t.role} · ${t.status_label}`);
      lines.push(`*${t.timestamp}*`);
      lines.push("");
      lines.push(`**Question:** ${t.prompt}`);
      lines.push("");
      lines.push("**Verified Response:**");
      lines.push(t.answer);
      lines.push("");
      if (t.table_headers?.length && t.table_rows?.length) {
        lines.push(`| ${t.table_headers.join(" | ")} |`);
        lines.push(`| ${t.table_headers.map(() => "---").join(" | ")} |`);
        for (const r of t.table_rows) lines.push(`| ${r.join(" | ")} |`);
        lines.push("");
      }
      if (t.sources?.length) {
        lines.push("**Cited Sources:**");
        for (const s of t.sources) lines.push(`- [${s.label}](${s.url})`);
        lines.push("");
      }
      lines.push("---");
      lines.push("");
    });
    return lines.join("\n");
  }

  async function sendPrompt(promptText, roleOverride = null) {
    const clean = (promptText || "").trim();
    if (!clean || state.busy) return;
    state.busy = true;
    $("#send-btn").disabled = true;

    const empty = $("#empty-state");
    if (empty) empty.remove();

    const thread = $("#chat-thread");
    const userMsg = document.createElement("div");
    userMsg.className = "msg user";
    userMsg.innerHTML = `<div class="msg-user-bubble">${esc(clean)}</div>`;
    thread.appendChild(userMsg);

    const aMsg = document.createElement("div");
    aMsg.className = "msg assistant";
    aMsg.innerHTML = `
      <div class="msg-assistant-card">
        <details class="thinking-box" open>
          <summary>
            <span class="thinking-summary-left"><span class="pulse"></span><span class="thinking-label">Thinking process...</span></span>
            <span class="mono thinking-timer">0.0s</span>
          </summary>
          <div class="thinking-steps"></div>
        </details>
        <div class="assistant-body"></div>
      </div>
    `;
    thread.appendChild(aMsg);
    aMsg.scrollIntoView({ behavior: "smooth", block: "end" });

    const detailsEl = $(".thinking-box", aMsg);
    const labelEl = $(".thinking-label", aMsg);
    const timerEl = $(".thinking-timer", aMsg);
    const stepsEl = $(".thinking-steps", aMsg);
    const bodyEl = $(".assistant-body", aMsg);
    const pulseEl = $(".pulse", aMsg);

    const startedAt = performance.now();
    const timerHandle = setInterval(() => {
      timerEl.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
    }, 100);

    try {
      const sess = await ensureUserSession(roleOverride);
      const webSearchEnabled = $("#setting-web-search") ? $("#setting-web-search").checked : true;
      const resp = await fetch(`/api/v1/sessions/${encodeURIComponent(sess.sessionId)}/turns`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders(sess.token),
        },
        body: JSON.stringify({
          prompt: clean,
          web_search_enabled: webSearchEnabled,
        }),
      });

      if (resp.status === 401 || resp.status === 403) {
        if (pulseEl) pulseEl.remove();
        labelEl.textContent = "Access blocked";
        timerEl.textContent = "";
        detailsEl.removeAttribute("open");
        const reason =
          resp.status === 401
            ? "Your session token is missing, invalid, or expired. Re-enable a valid session token in Settings or choose an authorized role."
            : "Your current role does not have permission to access this session.";
        bodyEl.innerHTML = `
          <div style="display:flex;flex-direction:column;gap:10px;">
            <span class="pill bad">Blocked · Access restricted</span>
            <div class="answer-text">${esc(reason)}</div>
            <div class="msg-footer"><span>HTTP ${resp.status} · Role: ${esc(roleLabel(state.userRole))}</span></div>
          </div>`;
        return;
      }

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const chunks = buf.split("\n\n");
        buf = chunks.pop() || "";

        for (const chunk of chunks) {
          const evMatch = chunk.match(/^event:\s*(.+)$/m);
          const dataMatch = chunk.match(/^data:\s*(.+)$/m);
          if (!dataMatch) continue;
          const ev = evMatch ? evMatch[1].trim() : "message";
          const data = JSON.parse(dataMatch[1]);

          if (ev === "step") {
            appendThinkingStep(stepsEl, data);
          } else if (ev === "error") {
            if (pulseEl) pulseEl.remove();
            labelEl.textContent = data.error_code === "RATE_LIMITED" ? "Busy · Retry shortly" : "Run failed";
            bodyEl.innerHTML = `<div class="error-box">${esc(data.message || `${data.error_code || "Error"} · Request ${data.request_id || ""}`)}</div>`;
          } else if (ev === "result") {
            const dto = data;
            const pill = statusPillFromDto(dto);
            const sec = (Number(dto.latency_ms || 0) / 1000).toFixed(1);
            if (pulseEl) pulseEl.remove();
            labelEl.textContent = `Worked for ${sec}s · ${dto.status === "approved_for_human_review" ? "Verified" : "Flagged"}`;
            timerEl.textContent = "";
            detailsEl.removeAttribute("open");

            const hasA2ui = Array.isArray(dto.a2ui_messages) && dto.a2ui_messages.length > 0;
            const engineBadgeHtml = dto.engine_badge
              ? `<span class="engine-badge">${esc(dto.engine_badge)}</span>`
              : "";

            bodyEl.innerHTML = `
              <div style="display:flex;flex-direction:column;gap:12px;">
                <div class="badge-strip">
                  <span class="pill ${pill.cls}">${esc(pill.text)}</span>
                  ${engineBadgeHtml}
                </div>
                <div class="answer-text">${renderMarkdown(dto.answer || "")}</div>
                ${renderSourcesFromDto(dto)}
                ${hasA2ui ? `<div class="a2ui-mount"></div>` : ""}
                <div class="msg-footer">
                  <span>Role: ${esc(dto.role_label || roleLabel(state.userRole))}</span>
                </div>
              </div>
            `;
            if (hasA2ui && window.A2UIRenderer) {
              const mountEl = $(".a2ui-mount", bodyEl);
              window.A2UIRenderer.renderSurface(mountEl, dto.a2ui_messages, a2uiHandlers);
            }
            const vd = dto.visual_data || {};
            state.conversation.push({
              timestamp: new Date().toLocaleString(),
              role: dto.role_label || roleLabel(state.userRole),
              status_label: pill.text,
              prompt: clean,
              answer: dto.answer || "",
              table_headers: vd.headers || [],
              table_rows: vd.rows || [],
              sources: dto.sources || [],
            });
            updateExportButtons();
          }
        }
      }
    } catch (err) {
      if (pulseEl) pulseEl.remove();
      labelEl.textContent = "Run failed";
      bodyEl.innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
    } finally {
      clearInterval(timerHandle);
      state.busy = false;
      $("#send-btn").disabled = false;
      aMsg.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }

  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("#prompt-input");
    const val = inp.value;
    inp.value = "";
    inp.style.height = "auto";
    sendPrompt(val);
  });

  $("#prompt-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#composer").requestSubmit();
    }
  });

  $("#prompt-input").addEventListener("input", (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
  });

  function bindStarterCards() {
    $$(".starter-card").forEach((card) => {
      card.addEventListener("click", () => sendPrompt(card.dataset.prompt, card.dataset.role));
    });
  }
  bindStarterCards();

  $("#clear-chat-btn").addEventListener("click", async () => {
    state.v1SessionId = null;
    state.conversation = [];
    updateExportButtons();
    try {
      await ensureUserSession(null, true);
    } catch {
      // handled gracefully on next turn
    }
    const thread = $("#chat-thread");
    thread.innerHTML = `
      <div id="empty-state" class="empty-state">
        <h1>Supply-chain decisions, streamed as live A2UI.</h1>
        <p class="subtitle">Ask the agent for sourcing comparisons, port-delay optimizations, forecast graphs, or batch BOM scoring — interactive controls, charts, and tables materialize directly inside the conversation.</p>
        <div class="starter-grid">
          <button class="starter-card" type="button" data-role="designer" data-prompt="Compare sourcing 10,000 fleece hoodies across Asia, Latin America, and Made in USA using baseline U.S. duties — which is cheapest?"><div class="starter-title">Compare Sourcing Regions</div><div class="starter-desc">Asia vs. Latin America vs. Made in USA with Lead Time &amp; ML analogs</div></button>
          <button class="starter-card" type="button" data-role="inventory_planner" data-prompt="A port delay just cut our Northeast warehouse supply by 25%. How should we reallocate store sizes to protect profit?"><div class="starter-title">Handle a 25% Port Delay</div><div class="starter-desc">Interactive shortage slider, HiGHS LP table &amp; 56-week forecast chart</div></button>
          <button class="starter-card" type="button" data-role="inventory_planner" data-prompt="Show me the Northeast Apparel demand forecast as a time series graph, and show the actual holdout values too."><div class="starter-title">Plot ML Demand Forecast</div><div class="starter-desc">56-week POS history, holdout forecast &amp; live actuals overlay toggle</div></button>
          <button class="starter-card" type="button" data-role="designer" data-prompt="Open the batch BOM CSV scorer so I can upload styles or score the sample template."><div class="starter-title">Batch-Score a BOM CSV</div><div class="starter-desc">Stream an interactive CSV uploader &amp; private ML scorer into chat</div></button>
        </div>
      </div>`;
    bindStarterCards();
  });

  const copyChatBtn = $("#copy-chat-btn");
  if (copyChatBtn) {
    copyChatBtn.addEventListener("click", async () => {
      if (!state.conversation.length) return;
      const md = buildConversationMarkdown();
      try {
        await navigator.clipboard.writeText(md);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = md;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      const prev = copyChatBtn.textContent;
      copyChatBtn.textContent = "Copied!";
      setTimeout(() => {
        copyChatBtn.textContent = prev;
      }, 1800);
    });
  }

  const exportPdfBtn = $("#export-pdf-btn");
  if (exportPdfBtn) {
    exportPdfBtn.addEventListener("click", async () => {
      if (!state.conversation.length || !state.v1SessionId) return;
      const prev = exportPdfBtn.textContent;
      exportPdfBtn.textContent = "Exporting...";
      exportPdfBtn.disabled = true;
      try {
        const sess = await ensureUserSession();
        const res = await fetch(`/api/v1/sessions/${encodeURIComponent(sess.sessionId)}/export.pdf`, {
          method: "GET",
          headers: authHeaders(sess.token),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "supply-chain-session-report.pdf";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        exportPdfBtn.textContent = "Exported!";
      } catch {
        exportPdfBtn.textContent = "Export failed";
      } finally {
        setTimeout(() => {
          exportPdfBtn.textContent = prev;
          updateExportButtons();
        }, 1800);
      }
    });
  }

  // ---- Admin View: Benchmarks, Templates, Traces, Audit Log & Data Vault 2.0 ----
  $$("[data-bview]").forEach((b) =>
    b.addEventListener("click", () => {
      state.benchView = b.dataset.bview;
      $$("[data-bview]").forEach((x) => x.classList.toggle("active", x === b));
      renderBenchmarks();
    })
  );

  const batchCsvInput = $("#batch-csv-input");
  if (batchCsvInput) {
    batchCsvInput.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      const token = await ensureAdminToken();
      const r = await fetch("/api/v1/costing/batch", {
        method: "POST",
        headers: authHeaders(token),
        body: fd,
      });
      const d = await r.json();
      const rows = (d.rows || [])
        .map(
          (x) => `<tr><td class="mono">${esc(x.style_id)}</td><td>${esc(regionLabel(x.region))}</td><td class="mono">${esc(x.status)}</td><td class="mono">${x.landed_usd != null ? "$" + Number(x.landed_usd).toFixed(2) : "—"}</td><td class="mono">${x.p10_usd != null ? "$" + Number(x.p10_usd).toFixed(2) + "–$" + Number(x.p90_usd).toFixed(2) : "—"}</td><td>${x.tariff_pct != null ? esc(x.tariff_pct) + "%" : "—"}</td></tr>`
        )
        .join("");
      $("#batch-results").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Style</th><th>Region</th><th>Status</th><th>Landed</th><th>80% Range</th><th>Eff. Duty</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    });
  }

  async function loadBenchmarks() {
    if (!state.benchmarks) {
      const token = await ensureAdminToken();
      const res = await fetch("/api/v1/admin/benchmarks", { headers: authHeaders(token) });
      state.benchmarks = await res.json();
    }
    renderBenchmarks();
  }

  function renderBenchmarks() {
    const b = state.benchmarks;
    if (!b) return;
    const h = b.headline || {};
    $("#bench-headline").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Costing MAE (40 Styles)</div><div class="kpi-val">$${Number(h.costing_mae_usd || 0).toFixed(2)}</div><div class="kpi-sub">-${esc(h.costing_error_reduction_pct)}% vs manual baseline</div></div>
      <div class="kpi-card"><div class="kpi-label">Allocation Margin Lift</div><div class="kpi-val">+${Number(h.allocation_margin_lift_pct || 0).toFixed(2)}%</div><div class="kpi-sub">-${esc(h.allocation_excess_reduction_pct)}% excess inventory</div></div>
      <div class="kpi-card"><div class="kpi-label">Governed Agent Pass</div><div class="kpi-val">${Number(h.governed_agent_pass_pct || 0).toFixed(0)}%</div><div class="kpi-sub">vs ${Number(h.unguarded_agent_pass_pct || 0).toFixed(0)}% raw (${esc(h.llm_model)})</div></div>
    `;

    const body = $("#bench-body");
    if (state.benchView === "evals") {
      const ae = b.agent_evals || {};
      const evalRuns = b.eval_runs || [];
      const pillars = ae.pillars ? Object.entries(ae.pillars) : [];
      const pillarHtml = pillars.length
        ? `<div class="kpi-grid" style="grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin-bottom:12px;">${pillars
            .map(
              ([, ps]) => `
              <div class="kpi-card">
                <div class="kpi-label">${esc(ps.title)}</div>
                <div class="kpi-val">${esc(ps.governed_passed)}/${esc(ps.total)} (${Number(ps.governed_pass_rate_pct || 0).toFixed(0)}%)</div>
                <div class="kpi-sub">vs Unguarded ${esc(ps.unguarded_passed)}/${esc(ps.total)} (${Number(ps.unguarded_pass_rate_pct || 0).toFixed(0)}%)</div>
              </div>`
            )
            .join("")}</div>`
        : "";
      const latestRun = evalRuns[0];
      const runBannerHtml = latestRun
        ? `<div class="panel-card" style="padding:10px 14px;margin-bottom:12px;font-size:12.5px;">
             <strong>Latest SQLite Eval Run:</strong> <span class="mono">${esc(latestRun.run_id)}</span> ·
             <span class="mono">${esc(latestRun.suite_version)}</span> ·
             <span class="mono">${esc(latestRun.provider)}/${esc(latestRun.model_id)}</span> ·
             <strong>${Number(latestRun.overall_pass_rate || 0).toFixed(1)}%</strong> (${esc(latestRun.created_utc)})
             ${ae.a2ui_validated_surfaces != null ? ` · A2UI Surfaces: <strong>${esc(ae.a2ui_validated_surfaces)}</strong>` : ""}
           </div>`
        : "";
      const rows = (ae.cases || [])
        .map(
          (c) => `
          <tr>
            <td class="mono">${esc(c.id)}</td>
            <td>${esc(c.pillar_title || c.pillar || c.category)}</td>
            <td><span class="pill ${c.unguarded.passed ? "ok" : "bad"}">${c.unguarded.passed ? "PASS" : "FAIL"}</span></td>
            <td><span class="pill ${c.governed.passed ? "ok" : "bad"}">${c.governed.passed ? "PASS" : "FAIL"}</span></td>
            <td class="mono">${esc(c.governed.status)}</td>
            <td>${esc(c.prompt.slice(0, 72))}${c.prompt.length > 72 ? "..." : ""}</td>
          </tr>`
        )
        .join("");
      const metaLine = ae.pillars
        ? `Live 4-Pillar HTTP A/B evaluation on <span class="mono">${esc(ae.llm_model)}</span> (${esc(ae.suite_version || "v2")}) · Pass lift: +${Number(ae.pass_rate_lift_pp || 0).toFixed(1)} pp · Wire hygiene: ${Number(ae.wire_hygiene_pass_rate_pct || 0).toFixed(0)}%`
        : `Live A/B evaluation on <span class="mono">${esc(ae.llm_model)}</span> · Tool routing: ${esc(ae.autonomous_tool_routing_correct)}/${esc(ae.autonomous_tool_routing_total)} · Critic catches: ${esc(ae.live_llm_numerical_drifts_caught_by_validator)}`;
      body.innerHTML = `
        <div class="muted" style="margin-bottom:10px;">${metaLine}</div>
        ${pillarHtml}
        ${runBannerHtml}
        <div class="table-wrap"><table><thead><tr><th>ID</th><th>Pillar</th><th>Unguarded</th><th>Governed</th><th>Status</th><th>Prompt</th></tr></thead><tbody>${rows}</tbody></table></div>
      `;
    } else if (state.benchView === "costing") {
      const cf = b.costing.fit || {};
      const cRows = (b.costing.leaderboard || [])
        .map((r) => `<tr>${Object.values(r).map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`)
        .join("");
      const cHead = Object.keys((b.costing.leaderboard || [{}])[0] || {})
        .map((k) => `<th>${esc(k)}</th>`)
        .join("");
      const u = b.uci_factory;
      const uRows = (u.leaderboard || [])
        .map((r) => `<tr><td>${esc(r.model)}</td><td>${esc(r.cv_mae)}</td><td>${esc(r.train_mae)}</td><td>${esc(r.holdout_mae)}</td><td>${esc(r.holdout_r2)}</td></tr>`)
        .join("");
      body.innerHTML = `
        <div class="panel-card">
          <div class="panel-title">Garment Costing — 6-Model 5-Fold CV</div>
          <p class="muted" style="margin-bottom:10px">Train FOB MAE $${Number(cf.train_fob_mae_usd || 0).toFixed(2)} · Val FOB MAE $${Number(cf.val_fob_mae_usd || 0).toFixed(2)} · Val R² ${Number(cf.val_fob_r2 || 0).toFixed(3)}</p>
          <div class="table-wrap"><table><thead><tr>${cHead}</tr></thead><tbody>${cRows}</tbody></table></div>
        </div>
        <div class="panel-card">
          <div class="panel-title">UCI #597 Factory Efficiency — 100% Real Data (1,197 Runs)</div>
          <p class="muted" style="margin-bottom:10px">Winner: ${esc(u.winning_model_name)} · Holdout MAE ${esc(u.ml_mae)} (-${esc(u.error_reduction_vs_mean_pct)}% vs mean) · R² ${esc(u.ml_r2)}</p>
          <div class="table-wrap"><table><thead><tr><th>Model</th><th>CV MAE</th><th>Train MAE</th><th>Holdout MAE</th><th>Holdout R²</th></tr></thead><tbody>${uRows}</tbody></table></div>
        </div>`;
    } else if (state.benchView === "allocation") {
      const nets = Object.keys(b.allocation || {});
      const netData = b.allocation[state.allocNet] || b.allocation[nets[0]];
      const fit = netData.fit || {};
      const lb = netData.leaderboard || [];
      const head = Object.keys(lb[0] || {}).map((k) => `<th>${esc(k)}</th>`).join("");
      const rows = lb.map((r) => `<tr>${Object.values(r).map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("");
      const prov = b.provenance || {};
      body.innerHTML = `
        <div class="panel-card">
          <div class="section-head" style="margin-bottom:10px">
            <div><div class="panel-title">Store-Size Demand Forecaster &amp; HiGHS LP</div><p class="muted">Winner: ${esc(fit.winner)} · Train WAPE ${Number(fit.train_wape_pct || 0).toFixed(2)}% · Holdout WAPE ${Number(fit.holdout_wape_pct || 0).toFixed(2)}%</p></div>
            <select id="alloc-net-select" class="btn-ghost">${nets.map((n) => `<option value="${esc(n)}" ${n === state.allocNet ? "selected" : ""}>${esc(n)}</option>`).join("")}</select>
          </div>
          <div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>
          <p class="muted" style="margin-top:10px">Public data loaded at runtime: U.S. Census MRTS (${esc(prov.census_mrts_naics448?.records)} mos), BLS PPI (${esc(prov.bls_apparel_indices?.records)} mos, $${esc(prov.bls_apparel_indices?.us_sewing_mean_wage_usd_hr)}/hr U.S. sewing wage), UCI #597 (${esc(prov.uci_garment_factory_597?.records)} real runs), USITC HTS Ch. 61/62.</p>
        </div>`;
      $("#alloc-net-select").addEventListener("change", (e) => {
        state.allocNet = e.target.value;
        renderBenchmarks();
      });
    }
  }

  // ---- OpenTelemetry Traces ----
  $("#traces-refresh-btn").addEventListener("click", () => loadTraces());
  $("#traces-clear-btn").addEventListener("click", async () => {
    const token = await ensureAdminToken();
    await fetch("/api/v1/admin/traces", { method: "DELETE", headers: authHeaders(token) });
    state.selectedTraceId = null;
    state.selectedSpanId = null;
    loadTraces();
  });

  async function loadTraces() {
    const token = await ensureAdminToken();
    const res = await fetch("/api/v1/admin/traces", { headers: authHeaders(token) });
    const data = await res.json();
    state.traces = data.traces || [];
    $("#traces-meta").textContent = `Source: ${data.trace_file} · OTLP: ${data.otlp_endpoint || "local JSONL"}`;

    const totLlm = state.traces.reduce((a, t) => a + (t.llm_calls || 0), 0);
    const totIn = state.traces.reduce((a, t) => a + (t.input_tokens || 0), 0);
    const totOut = state.traces.reduce((a, t) => a + (t.output_tokens || 0), 0);
    const totErr = state.traces.reduce((a, t) => a + (t.error_count || 0), 0);

    $("#traces-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Traces</div><div class="kpi-val">${state.traces.length}</div></div>
      <div class="kpi-card"><div class="kpi-label">LLM Calls</div><div class="kpi-val">${totLlm}</div></div>
      <div class="kpi-card"><div class="kpi-label">Tokens (In / Out)</div><div class="kpi-val">${totIn.toLocaleString()} / ${totOut.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Errors</div><div class="kpi-val">${totErr}</div></div>
    `;

    const cont = $("#traces-content");
    if (!state.traces.length) {
      cont.innerHTML = `<div class="panel-card muted">No traces recorded yet. Run a prompt in <strong>User</strong> to capture a live OpenTelemetry span tree.</div>`;
      return;
    }

    if (!state.selectedTraceId || !state.traces.some((t) => t.trace_id === state.selectedTraceId)) {
      state.selectedTraceId = state.traces[0].trace_id;
    }

    const traceRows = state.traces
      .map(
        (t) => `
        <tr class="clickable ${t.trace_id === state.selectedTraceId ? "selected" : ""}" data-tid="${esc(t.trace_id)}">
          <td class="mono">${esc(t.trace_id.slice(0, 12))}</td>
          <td>${esc(t.user_role)}</td>
          <td class="mono">${esc(t.final_status)}</td>
          <td class="mono">${fmtSec(t.duration_ms)}</td>
          <td>${esc(t.span_count)}</td>
          <td>${esc(t.llm_calls)} / ${esc(t.tool_calls)}</td>
          <td class="mono">${esc(t.input_tokens)}/${esc(t.output_tokens)}</td>
          <td>${esc((t.user_prompt || "").slice(0, 52))}</td>
        </tr>`
      )
      .join("");

    cont.innerHTML = `
      <div class="table-wrap"><table><thead><tr><th>Trace</th><th>Role</th><th>Status</th><th>Time</th><th>Spans</th><th>LLM/Tool</th><th>Tokens</th><th>Prompt</th></tr></thead><tbody>${traceRows}</tbody></table></div>
      <div id="waterfall-panel"></div>
    `;

    $$("tr.clickable", cont).forEach((tr) =>
      tr.addEventListener("click", () => {
        state.selectedTraceId = tr.dataset.tid;
        state.selectedSpanId = null;
        loadTraces();
      })
    );

    await loadWaterfall(state.selectedTraceId);
  }

  async function loadWaterfall(tid) {
    const token = await ensureAdminToken();
    const res = await fetch(`/api/v1/admin/traces/${encodeURIComponent(tid)}`, { headers: authHeaders(token) });
    const data = await res.json();
    const spans = data.spans || [];
    const panel = $("#waterfall-panel");
    if (!spans.length) {
      panel.innerHTML = "";
      return;
    }
    const maxEnd = Math.max(...spans.map((s) => s.offset_ms + s.duration_ms), 1);
    if (!state.selectedSpanId || !spans.some((s) => s.span_id === state.selectedSpanId)) {
      state.selectedSpanId = spans[0].span_id;
    }

    const wfRows = spans
      .map((s) => {
        const leftPct = Math.min(98, (s.offset_ms / maxEnd) * 100);
        const wPct = Math.max(1.5, (s.duration_ms / maxEnd) * 100);
        let cls = "";
        if (s.status_code === "ERROR") cls = "err";
        else if (s.name.startsWith("generate_content") || s.name === "call_llm") cls = "llm";
        else if (s.name.startsWith("execute_tool")) cls = "tool";
        else if (s.name.includes("security_gate") || s.name.includes("critic")) cls = "guard";
        const a = s.attributes || {};
        const tok = a["gen_ai.usage.input_tokens"] != null ? `${a["gen_ai.usage.input_tokens"]}/${a["gen_ai.usage.output_tokens"] || 0}` : "—";
        const pad = s.depth * 14;
        return `
          <tr class="clickable ${s.span_id === state.selectedSpanId ? "selected" : ""}" data-sid="${esc(s.span_id)}">
            <td class="mono" style="padding-left:${12 + pad}px">${esc(s.name)}</td>
            <td class="mono">${esc(s.duration_ms)} ms</td>
            <td><div class="wf-track"><div class="wf-bar ${cls}" style="left:${leftPct}%;width:${Math.min(wPct, 100 - leftPct)}%"></div></div></td>
            <td class="mono">${tok}</td>
            <td class="mono">${esc(s.status_code)}</td>
          </tr>`;
      })
      .join("");

    const sp = spans.find((s) => s.span_id === state.selectedSpanId) || spans[0];
    const excHtml = (sp.events || [])
      .filter((ev) => ev.name === "exception")
      .map((ev) => {
        const ea = ev.attributes || {};
        return `<div class="error-box"><strong>${esc(ea["exception.type"] || "Exception")}</strong>: ${esc(ea["exception.message"] || "")}${ea["exception.stacktrace"] ? `<pre class="json-view" style="margin-top:8px">${esc(ea["exception.stacktrace"])}</pre>` : ""}</div>`;
      })
      .join("");

    panel.innerHTML = `
      <div class="panel-card" style="display:flex;flex-direction:column;gap:12px">
        <div class="panel-title">Span Waterfall · <span class="mono">${esc(tid)}</span> (${spans.length} spans)</div>
        <div class="table-wrap"><table><thead><tr><th>Span</th><th>Duration</th><th>Timeline</th><th>Tokens</th><th>Status</th></tr></thead><tbody>${wfRows}</tbody></table></div>
        <div class="panel-title" style="margin-top:4px">Span Detail · <span class="mono">${esc(sp.name)}</span></div>
        <div class="muted mono">trace_id=${esc(sp.trace_id)} · span_id=${esc(sp.span_id)} · parent=${esc(sp.parent_span_id || "root")} · ${esc(sp.duration_ms)} ms</div>
        ${excHtml}
        <pre class="json-view">${esc(JSON.stringify(sp.attributes || {}, null, 2))}</pre>
      </div>`;

    $$("#waterfall-panel tr.clickable").forEach((tr) =>
      tr.addEventListener("click", () => {
        state.selectedSpanId = tr.dataset.sid;
        loadWaterfall(tid);
      })
    );
  }

  // ---- Admin Audit Log ----
  const auditRefreshBtn = $("#audit-refresh-btn");
  if (auditRefreshBtn) auditRefreshBtn.addEventListener("click", () => loadAuditLog());

  async function loadAuditLog() {
    const cont = $("#audit-content");
    if (!cont) return;
    try {
      const token = await ensureAdminToken();
      const res = await fetch("/api/v1/admin/audit-log?limit=100", { headers: authHeaders(token) });
      const data = await res.json();
      const events = data.events || [];
      if (!events.length) {
        cont.innerHTML = `<div class="panel-card muted">No audit events recorded yet.</div>`;
        return;
      }
      const rows = events
        .map(
          (ev) => `
          <tr>
            <td class="mono">${esc(ev.timestamp_utc || "")}</td>
            <td class="mono">${esc((ev.request_id || "").slice(0, 14))}</td>
            <td class="mono">${esc(ev.user_id || "")}</td>
            <td>${esc(ev.role || "")}</td>
            <td class="mono">${esc(ev.action || "")}</td>
            <td class="mono">${esc(ev.resource || "")}</td>
            <td><span class="pill ${String(ev.status).includes("denied") || ev.status === "error" ? "bad" : "ok"}">${esc(ev.status || "")}</span></td>
            <td class="mono">${esc(ev.detail || "")}</td>
          </tr>`
        )
        .join("");
      cont.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Time (UTC)</th><th>Request ID</th><th>User</th><th>Role</th><th>Action</th><th>Resource</th><th>Status</th><th>Detail</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    } catch (err) {
      cont.innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
    }
  }

  // ---- Admin Data Vault 2.0 Summary ----
  const vaultRefreshBtn = $("#vault-refresh-btn");
  if (vaultRefreshBtn) vaultRefreshBtn.addEventListener("click", () => loadDataVaultSummary());

  function renderKvTable(title, mapObj) {
    const rows = Object.entries(mapObj || {})
      .map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${Number(v || 0).toLocaleString()}</td></tr>`)
      .join("");
    return `
      <div class="panel-card">
        <div class="panel-title" style="margin-bottom:8px">${esc(title)}</div>
        <div class="table-wrap"><table><thead><tr><th>Table</th><th>Rows</th></tr></thead><tbody>${rows}</tbody></table></div>
      </div>`;
  }

  async function loadDataVaultSummary() {
    const kpiEl = $("#vault-kpis");
    const cont = $("#vault-content");
    if (!kpiEl || !cont) return;
    try {
      const token = await ensureAdminToken();
      const res = await fetch("/api/v1/admin/data-vault/summary", { headers: authHeaders(token) });
      const d = await res.json();
      const sumVals = (obj) => Object.values(obj || {}).reduce((a, b) => a + Number(b || 0), 0);
      kpiEl.innerHTML = `
        <div class="kpi-card"><div class="kpi-label">Hubs (5)</div><div class="kpi-val">${sumVals(d.hubs).toLocaleString()}</div><div class="kpi-sub" style="color:var(--ink-muted)">Business key rows</div></div>
        <div class="kpi-card"><div class="kpi-label">Links (4)</div><div class="kpi-val">${sumVals(d.links).toLocaleString()}</div><div class="kpi-sub" style="color:var(--ink-muted)">Relationships</div></div>
        <div class="kpi-card"><div class="kpi-label">Satellites (7)</div><div class="kpi-val">${sumVals(d.satellites).toLocaleString()}</div><div class="kpi-sub" style="color:var(--ink-muted)">Insert-only history</div></div>
        <div class="kpi-card"><div class="kpi-label">Ref &amp; Mart Views</div><div class="kpi-val">${sumVals(d.reference_tables)} / ${(d.information_mart_views || []).length}</div><div class="kpi-sub" style="color:var(--ink-muted)">Public macro + SQL views</div></div>
      `;
      const martsHtml = (d.information_mart_views || [])
        .map((m) => `<tr><td class="mono">${esc(m)}</td><td>SQL View (Latest Sat)</td></tr>`)
        .join("");
      cont.innerHTML = `
        <div class="vault-grid">
          ${renderKvTable("Hubs (SHA-256 Hash Keys)", d.hubs)}
          ${renderKvTable("Links", d.links)}
          ${renderKvTable("Insert-Only Satellites (HashDiff)", d.satellites)}
          <div class="panel-card">
            <div class="panel-title" style="margin-bottom:8px">Reference &amp; Information Mart Views</div>
            <div class="table-wrap"><table><thead><tr><th>Object</th><th>Type</th></tr></thead><tbody>
              <tr><td class="mono">ref_macro_series</td><td>Reference (${Number(d.reference_tables?.ref_macro_series || 0)} rows)</td></tr>
              ${martsHtml}
            </tbody></table></div>
          </div>
        </div>`;
    } catch (err) {
      cont.innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
    }
  }

  initHealth();
})();
