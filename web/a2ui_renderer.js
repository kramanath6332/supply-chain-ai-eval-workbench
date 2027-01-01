(() => {
  const A2UI_VERSION = "1.0";
  const TRUSTED_CATALOG = new Set([
    "Card",
    "Column",
    "Row",
    "Text",
    "Badge",
    "CheckBox",
    "Slider",
    "ChoicePicker",
    "Button",
    "FileUpload",
    "Divider",
    "MetricTile",
    "DataTable",
    "BarBreakdown",
    "TimeSeriesChart",
  ]);

  function esc(v) {
    return String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function decodeToken(tok) {
    return tok.replace(/~1/g, "/").replace(/~0/g, "~");
  }

  function getByPointer(obj, pointer) {
    if (!pointer || pointer === "/") return obj;
    if (!pointer.startsWith("/")) return undefined;
    const parts = pointer.slice(1).split("/").map(decodeToken);
    let cur = obj;
    for (const part of parts) {
      if (cur == null) return undefined;
      if (Array.isArray(cur)) {
        const idx = Number(part);
        cur = Number.isInteger(idx) ? cur[idx] : undefined;
      } else {
        cur = cur[part];
      }
    }
    return cur;
  }

  function setByPointer(obj, pointer, val) {
    if (!pointer || pointer === "/" || !pointer.startsWith("/")) return;
    const parts = pointer.slice(1).split("/").map(decodeToken);
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i++) {
      const k = parts[i];
      if (cur[k] == null || typeof cur[k] !== "object") cur[k] = {};
      cur = cur[k];
    }
    cur[parts[parts.length - 1]] = val;
  }

  function resolveProp(prop, dataModel) {
    if (prop && typeof prop === "object" && !Array.isArray(prop) && typeof prop.path === "string") {
      return getByPointer(dataModel, prop.path);
    }
    return prop;
  }

  function buildTimeSeriesSvg(series, showActuals) {
    const pts = Array.isArray(series?.points) ? series.points : [];
    if (!pts.length) {
      return `<div class="muted" style="font-size:12px">No time-series observations available.</div>`;
    }
    const mode = series.mode || "store_forecast";
    const W = 720;
    const H = 250;
    const padL = 56;
    const padR = 18;
    const padT = 22;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const allVals = [];
    for (const p of pts) {
      if (mode === "census_macro") {
        if (p.actual_sales_musd != null) allVals.push(Number(p.actual_sales_musd));
      } else {
        if (p.observed_sales != null) allVals.push(Number(p.observed_sales));
        if (p.forecast_demand != null) allVals.push(Number(p.forecast_demand));
        if (showActuals && p.actual_unconstrained_demand != null) {
          allVals.push(Number(p.actual_unconstrained_demand));
        }
      }
    }
    let yMin = allVals.length ? Math.min(...allVals) : 0;
    let yMax = allVals.length ? Math.max(...allVals) : 100;
    if (yMax <= yMin) yMax = yMin + 10;
    const yPad = (yMax - yMin) * 0.12;
    yMin = Math.max(0, yMin - yPad);
    yMax = yMax + yPad;

    const xOf = (i) => padL + (pts.length === 1 ? plotW / 2 : (i / (pts.length - 1)) * plotW);
    const yOf = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

    const fmtVal = (v) => {
      if (mode === "census_macro") return `$${Math.round(v / 1000)}B`;
      return Math.round(v).toLocaleString();
    };
    const fmtTooltipVal = (v) => {
      if (mode === "census_macro") return `$${Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })}M`;
      return `${Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })} units`;
    };

    const gridLines = [];
    for (let g = 0; g <= 4; g++) {
      const val = yMin + (g / 4) * (yMax - yMin);
      const y = yOf(val).toFixed(1);
      gridLines.push(
        `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1" />` +
          `<text x="${padL - 8}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" class="a2ui-axis-lbl">${esc(fmtVal(val))}</text>`
      );
    }

    const xTickStep = Math.max(1, Math.ceil(pts.length / 8));
    const xTicks = [];
    for (let i = 0; i < pts.length; i += xTickStep) {
      xTicks.push(
        `<text x="${xOf(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" class="a2ui-axis-lbl">${esc(pts[i].label || i + 1)}</text>`
      );
    }
    if ((pts.length - 1) % xTickStep !== 0) {
      const li = pts.length - 1;
      xTicks.push(
        `<text x="${xOf(li).toFixed(1)}" y="${H - 12}" text-anchor="middle" class="a2ui-axis-lbl">${esc(pts[li].label || li + 1)}</text>`
      );
    }

    const pathFrom = (accessor) => {
      let d = "";
      let open = false;
      for (let i = 0; i < pts.length; i++) {
        const v = accessor(pts[i]);
        if (v == null || Number.isNaN(Number(v))) {
          open = false;
          continue;
        }
        d += `${open ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(Number(v)).toFixed(1)} `;
        open = true;
      }
      return d.trim();
    };

    const parts = [];
    let holdoutShade = "";
    const firstHoldoutIdx = pts.findIndex((p) => p.phase === "holdout");
    if (mode !== "census_macro" && firstHoldoutIdx >= 0) {
      const hx = xOf(Math.max(0, firstHoldoutIdx - 0.5));
      holdoutShade =
        `<rect x="${hx.toFixed(1)}" y="${padT}" width="${(W - padR - hx).toFixed(1)}" height="${plotH}" fill="#eff6ff" opacity="0.7" />` +
        `<line x1="${hx.toFixed(1)}" y1="${padT}" x2="${hx.toFixed(1)}" y2="${padT + plotH}" stroke="#93c5fd" stroke-dasharray="4 3" stroke-width="1.2" />` +
        `<text x="${(W - padR - 4).toFixed(1)}" y="${padT + 12}" text-anchor="end" class="a2ui-zone-lbl">Holdout (W49–W56)</text>`;
    }

    const legend = [];
    if (mode === "census_macro") {
      const dReal = pathFrom((p) => p.actual_sales_musd);
      if (dReal) parts.push(`<path d="${dReal}" fill="none" stroke="#059669" stroke-width="2.4" stroke-linejoin="round" />`);
      for (let i = 0; i < pts.length; i++) {
        const v = pts[i].actual_sales_musd;
        if (v == null) continue;
        parts.push(
          `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(Number(v)).toFixed(1)}" r="3.2" fill="#059669"><title>${esc(pts[i].label)}: ${esc(fmtTooltipVal(v))}</title></circle>`
        );
      }
      legend.push(`<span class="a2ui-leg"><i style="background:#059669"></i>Actual U.S. Census Sales ($M)</span>`);
    } else {
      const dObs = pathFrom((p) => (p.phase === "history" ? p.observed_sales : null));
      if (dObs) parts.push(`<path d="${dObs}" fill="none" stroke="#64748b" stroke-width="1.9" stroke-linejoin="round" />`);
      legend.push(`<span class="a2ui-leg"><i style="background:#64748b"></i>Observed POS (W1–W48)</span>`);

      for (let i = 0; i < pts.length; i++) {
        if (pts[i].phase === "history" && Number(pts[i].stockout_events || 0) > 0 && pts[i].observed_sales != null) {
          parts.push(
            `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(Number(pts[i].observed_sales)).toFixed(1)}" r="2.7" fill="#d97706"><title>${esc(pts[i].label)}: ${esc(fmtTooltipVal(pts[i].observed_sales))} (${pts[i].stockout_events} stockout event(s))</title></circle>`
          );
        }
      }
      legend.push(`<span class="a2ui-leg"><i class="dot" style="background:#d97706"></i>Stockout week</span>`);

      const dFc = pathFrom((p) => p.forecast_demand);
      if (dFc) parts.push(`<path d="${dFc}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linejoin="round" />`);
      for (let i = 0; i < pts.length; i++) {
        const v = pts[i].forecast_demand;
        if (v == null) continue;
        parts.push(
          `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(Number(v)).toFixed(1)}" r="3.4" fill="#2563eb"><title>${esc(pts[i].label)} ML Forecast: ${esc(fmtTooltipVal(v))}</title></circle>`
        );
      }
      legend.push(`<span class="a2ui-leg"><i style="background:#2563eb"></i>ML Forecast</span>`);

      if (showActuals) {
        const dAct = pathFrom((p) => p.actual_unconstrained_demand);
        if (dAct) parts.push(`<path d="${dAct}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="5 3" stroke-linejoin="round" />`);
        for (let i = 0; i < pts.length; i++) {
          const v = pts[i].actual_unconstrained_demand;
          if (v == null) continue;
          parts.push(
            `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(Number(v)).toFixed(1)}" r="3.2" fill="#059669"><title>${esc(pts[i].label)} Simulated Holdout: ${esc(fmtTooltipVal(v))}</title></circle>`
          );
        }
        legend.push(`<span class="a2ui-leg"><i class="dash" style="border-top-color:#059669"></i>Simulated Holdout</span>`);
      }
    }

    return `
      <div class="a2ui-chart-wrap">
        <div class="a2ui-chart-title">${esc(series.title || "Time-Series Forecast")}</div>
        <div class="a2ui-chart-legend">${legend.join("")}</div>
        <svg class="a2ui-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.title || "Time-Series Chart")}">
          ${gridLines.join("")}
          ${holdoutShade}
          ${parts.join("")}
          ${xTicks.join("")}
        </svg>
        <div class="a2ui-chart-src">${esc(series.source || "")} · Hover points for exact weekly values.</div>
      </div>`;
  }

  function renderSurface(container, initialMessages, handlers = {}) {
    if (!container || !Array.isArray(initialMessages) || !initialMessages.length) return null;

    let surfaceId = null;
    let dataModel = {};
    let compList = [];
    let historyMessages = [];
    let statusBanner = "";
    let statusTone = "neutral";

    function ingest(messages) {
      for (const msg of messages || []) {
        if (!msg || msg.version !== A2UI_VERSION) continue;
        historyMessages.push(msg);
        if (msg.createSurface) {
          surfaceId = msg.createSurface.surfaceId;
        } else if (msg.updateDataModel) {
          if (!surfaceId || msg.updateDataModel.surfaceId === surfaceId) {
            const p = msg.updateDataModel.path || "/";
            if (p === "/") dataModel = JSON.parse(JSON.stringify(msg.updateDataModel.value || {}));
            else setByPointer(dataModel, p, JSON.parse(JSON.stringify(msg.updateDataModel.value)));
          }
        } else if (msg.updateComponents) {
          if (!surfaceId || msg.updateComponents.surfaceId === surfaceId) {
            compList = (msg.updateComponents.components || []).filter(
              (c) => c && c.id && TRUSTED_CATALOG.has(c.component)
            );
          }
        }
      }
      if (historyMessages.length > 16) {
        historyMessages = historyMessages.slice(-16);
      }
    }

    const surfaceApi = {
      getSurfaceId: () => surfaceId,
      getDataModel: () => dataModel,
      applyMessages: (msgs) => {
        statusBanner = "";
        ingest(msgs);
        draw();
      },
      setStatus: (msg, tone = "neutral") => {
        statusBanner = String(msg || "");
        statusTone = tone;
        draw();
      },
    };

    function buildNode(id, compMap) {
      const def = compMap.get(id);
      if (!def) return null;
      const props = def.properties || {};

      switch (def.component) {
        case "Card": {
          const el = document.createElement("div");
          el.className = "a2ui-card";
          for (const cid of props.children || []) {
            const child = buildNode(cid, compMap);
            if (child) el.appendChild(child);
          }
          if (statusBanner) {
            const note = document.createElement("div");
            note.className = `a2ui-status-note ${esc(statusTone)}`;
            note.textContent = statusBanner;
            el.appendChild(note);
          }
          return el;
        }
        case "Column": {
          const el = document.createElement("div");
          el.className = "a2ui-col";
          for (const cid of props.children || []) {
            const child = buildNode(cid, compMap);
            if (child) el.appendChild(child);
          }
          return el;
        }
        case "Row": {
          const el = document.createElement("div");
          el.className = `a2ui-row${props.wrap ? " wrap" : ""}`;
          for (const cid of props.children || []) {
            const child = buildNode(cid, compMap);
            if (child) el.appendChild(child);
          }
          return el;
        }
        case "Divider": {
          const el = document.createElement("hr");
          el.className = "a2ui-divider";
          return el;
        }
        case "Text": {
          const el = document.createElement("div");
          const variant = props.variant || "body";
          el.className = `a2ui-text ${esc(variant)}`;
          el.textContent = String(resolveProp(props.text, dataModel) ?? "");
          return el;
        }
        case "Badge": {
          const el = document.createElement("span");
          const tone = props.tone || "neutral";
          el.className = `a2ui-badge ${esc(tone)}`;
          el.textContent = String(resolveProp(props.text, dataModel) ?? "");
          return el;
        }
        case "MetricTile": {
          const item = resolveProp(props.item, dataModel) || {};
          const el = document.createElement("div");
          el.className = "kpi-card a2ui-metric";
          el.innerHTML =
            `<div class="kpi-label">${esc(item.label || "")}</div>` +
            `<div class="kpi-val">${esc(item.value || "")}</div>` +
            (item.sub ? `<div class="kpi-sub" style="color:var(--ink-muted)">${esc(item.sub)}</div>` : "");
          return el;
        }
        case "CheckBox": {
          const ptr = props.checked && typeof props.checked === "object" ? props.checked.path : null;
          const isChecked = Boolean(resolveProp(props.checked, dataModel));
          const lbl = document.createElement("label");
          lbl.className = "a2ui-checkbox-row";
          const inp = document.createElement("input");
          inp.type = "checkbox";
          inp.checked = isChecked;
          inp.addEventListener("change", () => {
            if (ptr) setByPointer(dataModel, ptr, inp.checked);
            draw();
          });
          const span = document.createElement("span");
          span.textContent = String(props.label || "");
          lbl.appendChild(inp);
          lbl.appendChild(span);
          return lbl;
        }
        case "ChoicePicker": {
          const ptr = props.value && typeof props.value === "object" ? props.value.path : null;
          const curVal = String(resolveProp(props.value, dataModel) ?? "");
          const wrap = document.createElement("label");
          wrap.className = "a2ui-select-field";
          const lbl = document.createElement("span");
          lbl.textContent = String(props.label || "");
          const sel = document.createElement("select");
          sel.className = "btn-ghost";
          for (const opt of props.options || []) {
            const o = document.createElement("option");
            o.value = String(opt.value ?? "");
            o.textContent = String(opt.label ?? opt.value ?? "");
            if (o.value === curVal) o.selected = true;
            sel.appendChild(o);
          }
          sel.addEventListener("change", () => {
            if (ptr) setByPointer(dataModel, ptr, sel.value);
          });
          wrap.appendChild(lbl);
          wrap.appendChild(sel);
          return wrap;
        }
        case "Slider": {
          const ptr = props.value && typeof props.value === "object" ? props.value.path : null;
          const curVal = Number(resolveProp(props.value, dataModel) ?? props.min ?? 0);
          const unit = String(props.unit || "");
          const wrap = document.createElement("label");
          wrap.className = "a2ui-slider-field";
          const top = document.createElement("span");
          const valStrong = document.createElement("strong");
          valStrong.textContent = `${curVal}${unit}`;
          top.textContent = `${props.label || ""}: `;
          top.appendChild(valStrong);
          const inp = document.createElement("input");
          inp.type = "range";
          inp.min = String(props.min ?? 0);
          inp.max = String(props.max ?? 100);
          inp.step = String(props.step ?? 1);
          inp.value = String(curVal);
          inp.addEventListener("input", () => {
            const num = Number(inp.value);
            valStrong.textContent = `${num}${unit}`;
            if (ptr) setByPointer(dataModel, ptr, num);
          });
          wrap.appendChild(top);
          wrap.appendChild(inp);
          return wrap;
        }
        case "Button": {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `a2ui-btn ${props.variant === "primary" ? "btn-primary" : "btn-ghost"}`;
          btn.textContent = String(props.label || "Run");
          btn.addEventListener("click", async () => {
            if (typeof handlers.onAction !== "function") return;
            const context = {};
            for (const p of props.contextPaths || []) {
              const key = String(p).split("/").filter(Boolean).pop();
              if (key) context[key] = getByPointer(dataModel, p);
            }
            btn.disabled = true;
            const prevText = btn.textContent;
            btn.textContent = "Working...";
            try {
              await handlers.onAction(
                {
                  surfaceId,
                  name: String(props.action || ""),
                  sourceComponentId: id,
                  context,
                },
                surfaceApi
              );
            } finally {
              btn.disabled = false;
              if (btn.isConnected) btn.textContent = prevText;
            }
          });
          return btn;
        }
        case "FileUpload": {
          const wrap = document.createElement("label");
          wrap.className = "a2ui-upload-field";
          const lbl = document.createElement("span");
          lbl.textContent = String(props.label || "Upload file");
          const inp = document.createElement("input");
          inp.type = "file";
          if (props.accept) inp.accept = String(props.accept);
          inp.addEventListener("change", async () => {
            const file = inp.files?.[0];
            if (!file || typeof handlers.onUpload !== "function") return;
            await handlers.onUpload(
              {
                surfaceId,
                action: String(props.action || ""),
                sourceComponentId: id,
                file,
              },
              surfaceApi
            );
          });
          wrap.appendChild(lbl);
          wrap.appendChild(inp);
          return wrap;
        }
        case "DataTable": {
          const headers = resolveProp(props.headers, dataModel) || [];
          const rows = resolveProp(props.rows, dataModel) || [];
          const hiIdx = resolveProp(props.highlightRow, dataModel);
          if (!rows.length) {
            const empty = document.createElement("div");
            empty.className = "muted";
            empty.style.fontSize = "12px";
            empty.textContent = "No rows yet.";
            return empty;
          }
          const wrap = document.createElement("div");
          wrap.className = "table-wrap";
          const thead = `<thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>`;
          const tbody = `<tbody>${rows
            .map((r, rIdx) => {
              const cls = hiIdx === rIdx ? ' class="highlight"' : "";
              return `<tr${cls}>${r.map((cell) => `<td>${esc(cell)}</td>`).join("")}</tr>`;
            })
            .join("")}</tbody>`;
          wrap.innerHTML = `<table>${thead}${tbody}</table>`;
          return wrap;
        }
        case "BarBreakdown": {
          const items = resolveProp(props.items, dataModel) || [];
          const maxV = Math.max(...items.map((x) => Number(x.value || 0)), 1);
          const wrap = document.createElement("div");
          wrap.className = "a2ui-bars";
          wrap.innerHTML = items
            .map(
              (x) =>
                `<div class="bar-row">` +
                `<span>${esc(x.label || "")}</span>` +
                `<div class="bar-track"><div class="bar-fill" style="width:${(Number(x.value || 0) / maxV) * 100}%"></div></div>` +
                `<span class="mono">$${Number(x.value || 0).toFixed(2)}</span>` +
                `</div>`
            )
            .join("");
          return wrap;
        }
        case "TimeSeriesChart": {
          const series = getByPointer(dataModel, props.seriesPath || "/chart") || {};
          const showActuals = props.showActualsPath
            ? Boolean(getByPointer(dataModel, props.showActualsPath))
            : Boolean(series.showActuals);
          const wrap = document.createElement("div");
          wrap.innerHTML = buildTimeSeriesSvg(series, showActuals);
          return wrap;
        }
        default:
          return null;
      }
    }

    function draw() {
      container.innerHTML = "";
      if (!compList.length) return;
      const compMap = new Map(compList.map((c) => [c.id, c]));
      const rootNode = compMap.has("root") ? buildNode("root", compMap) : buildNode(compList[0].id, compMap);
      if (rootNode) container.appendChild(rootNode);

      const inspector = document.createElement("details");
      inspector.className = "a2ui-inspector";
      inspector.innerHTML =
        `<summary>A2UI v1.0 surface JSON (${compList.length} trusted components)</summary>` +
        `<pre class="json-view">${esc(JSON.stringify(historyMessages, null, 2))}</pre>`;
      container.appendChild(inspector);
    }

    ingest(initialMessages);
    draw();
    return surfaceApi;
  }

  window.A2UIRenderer = {
    A2UI_VERSION,
    TRUSTED_CATALOG,
    renderSurface,
  };
})();
