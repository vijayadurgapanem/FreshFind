(() => {
  "use strict";

  const state = {
    query: "",
    mode: "auto",
    selectedUrl: null,
    selectedSliceId: null,
    outlineData: null,
    sliceKindFilter: "all",
    sliceQuery: "",
    health: null,
  };

  const $ = (id) => document.getElementById(id);

  // Safe DOM builder — never injects untrusted API/web content via innerHTML
  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined || val === false) continue;
      if (key === "class") node.className = String(val);
      else if (key === "text") node.textContent = String(val);
      else if (key.startsWith("on") && typeof val === "function") node.addEventListener(key.slice(2), val);
      else node.setAttribute(key, val === true ? "" : String(val));
    }
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === null || child === undefined || child === false) continue;
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function safeHttpUrl(raw) {
    try {
      const u = new URL(raw);
      return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
    } catch {
      return null;
    }
  }

  function hostnameOf(raw) {
    try {
      return new URL(raw).hostname.replace(/^www\./, "");
    } catch {
      return raw || "source";
    }
  }

  function parseApiError(payload, status) {
    if (payload?.error?.message) {
      return { code: payload.error.code || `HTTP ${status}`, message: String(payload.error.message) };
    }
    if (typeof payload?.detail === "string") {
      return { code: `HTTP ${status}`, message: payload.detail };
    }
    if (Array.isArray(payload?.detail) && payload.detail.length) {
      const first = payload.detail[0];
      return { code: `HTTP ${status}`, message: first.msg || JSON.stringify(first) };
    }
    return { code: `HTTP ${status}`, message: "The backend returned an unexpected response." };
  }

  async function apiJson(path, options = {}) {
    const resp = await fetch(path, options);
    const text = await resp.text();
    let payload = null;
    try {
      payload = text ? JSON.parse(text) : null;
    } catch {
      payload = null;
    }
    if (!resp.ok) {
      const err = parseApiError(payload, resp.status);
      const e = new Error(err.message);
      e.code = err.code;
      throw e;
    }
    if (payload?.error) {
      const e = new Error(payload.error.message || "Request failed");
      e.code = payload.error.code || "error";
      throw e;
    }
    return payload;
  }

  function renderErrorCard(container, title, err) {
    clear(container);
    container.appendChild(
      el("div", { class: "state-card is-error", role: "alert" }, [
        el("h3", { text: `${title}${err.code ? ` (${err.code})` : ""}` }),
        el("p", { text: err.message || "Unknown error." }),
      ])
    );
  }

  function renderWarnings(container, warnings) {
    clear(container);
    if (!Array.isArray(warnings) || !warnings.length) {
      container.hidden = true;
      return;
    }
    container.hidden = false;
    for (const w of warnings) {
      const isObj = w && typeof w === "object";
      const code = isObj ? w.code || "other" : "notice";
      const detail = isObj ? w.detail || "" : String(w);
      if (!detail) continue;
      container.appendChild(
        el("div", { class: "warning-banner", "data-code": code }, [
          el("span", { class: "warning-code", text: code }),
          el("span", { text: detail }),
        ])
      );
    }
  }

  function pill(text, cls = "") {
    return el("span", { class: `pill ${cls}`.trim(), text });
  }

  function renderRichContent(text) {
    const frag = document.createDocumentFragment();
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code block
      if (line.trim().startsWith("```")) {
        const buf = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          buf.push(lines[i]);
          i += 1;
        }
        i += 1;
        frag.appendChild(el("pre", { class: "viewer-code" }, [el("code", { text: buf.join("\n") })]));
        continue;
      }

      // Pipe-aligned table block (2+ consecutive lines containing " | ")
      if (line.includes(" | ")) {
        const tblLines = [];
        while (i < lines.length && lines[i].includes(" | ") && !lines[i].trim().startsWith("```")) {
          tblLines.push(lines[i]);
          i += 1;
        }
        if (tblLines.length >= 2) {
          const rows = tblLines.map((ln) => ln.split(" | ").map((c) => c.trim()));
          const thead = el("thead", {}, [
            el("tr", {}, rows[0].map((cell) => el("th", { text: cell }))),
          ]);
          const tbody = el(
            "tbody",
            {},
            rows.slice(1).map((r) => el("tr", {}, r.map((cell) => el("td", { text: cell }))))
          );
          frag.appendChild(el("div", { class: "table-scroll" }, [el("table", { class: "evidence-table" }, [thead, tbody])]));
          continue;
        }
        frag.appendChild(el("p", { text: tblLines[0] }));
        continue;
      }

      // Regular paragraph lines grouped until blank/code/table
      if (!line.trim()) {
        i += 1;
        continue;
      }
      const pBuf = [];
      while (i < lines.length && lines[i].trim() && !lines[i].trim().startsWith("```") && !lines[i].includes(" | ")) {
        pBuf.push(lines[i]);
        i += 1;
      }
      frag.appendChild(el("p", { text: pBuf.join("\n") }));
    }

    return frag;
  }

  // ---- Theme ----
  function initTheme() {
    const saved = localStorage.getItem("freshfind-theme");
    const preferred = saved || (window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", preferred);
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("freshfind-theme", next);
    });
  }

  // ---- Tabs & Mobile Drawer ----
  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    const map = { outline: "panelOutline", verify: "panelVerify", page: "panelPage" };
    Object.entries(map).forEach(([k, id]) => {
      $(id).classList.toggle("is-active", k === tabName);
    });
  }

  function openDrawer() {
    $("explorerPane").classList.add("is-open");
  }

  function closeDrawer() {
    $("explorerPane").classList.remove("is-open");
  }

  // ---- Health Status (GET /health) ----
  async function loadHealth() {
    const dot = $("healthDot");
    const label = $("healthLabel");
    const details = $("healthDetails");
    dot.setAttribute("data-state", "loading");
    try {
      const data = await apiJson("/health");
      state.health = data;
      dot.setAttribute("data-state", data.status === "ok" ? "ok" : "error");
      const providers = Array.isArray(data.providers_configured) ? data.providers_configured.length : 0;
      label.textContent = data.status === "ok" ? `Online · ${data.cache_pages} cached` : "Degraded";
      clear(details);
      const rows = [
        ["Status", data.status],
        ["Version", data.version],
        ["Default mode", data.default_mode],
        ["Cached pages", String(data.cache_pages)],
        ["Snapshots", String(data.cache_snapshots)],
        ["Corpus docs", data.corpus_available ? String(data.corpus_docs) : "Unavailable"],
        ["Providers", (data.providers_configured || []).join(", ") || "none"],
      ];
      for (const [k, v] of rows) {
        details.appendChild(el("dt", { text: k }));
        details.appendChild(el("dd", { text: v }));
      }
      // Also hint corpus availability cleanly
      if (!data.corpus_available) {
        $("quickPrompts").hidden = true;
      }
    } catch (err) {
      dot.setAttribute("data-state", "error");
      label.textContent = "Offline";
      clear(details);
      details.appendChild(el("dt", { text: "Error" }));
      details.appendChild(el("dd", { text: err.message }));
    }
  }

  // ---- Search (agent-search/1 POST /find) ----
  function showSearchSkeletons() {
    const list = $("resultsList");
    clear(list);
    $("emptyInitial").hidden = true;
    for (let i = 0; i < 4; i++) {
      list.appendChild(
        el("div", { class: "skeleton-card", "aria-hidden": "true" }, [
          el("div", { class: "skel-line w-40" }),
          el("div", { class: "skel-line w-75" }),
          el("div", { class: "skel-line w-100" }),
          el("div", { class: "skel-line w-60" }),
        ])
      );
    }
  }

  function renderResults(data, elapsedMs) {
    const list = $("resultsList");
    clear(list);
    $("emptyInitial").hidden = true;
    $("resultsMeta").hidden = false;
    renderWarnings($("findWarnings"), data.warnings);

    const results = Array.isArray(data.results) ? data.results : [];
    const modeText = state.mode === "corpus" ? "Local Corpus" : state.mode === "live" ? "Live Web" : "Auto";
    $("resultsSummary").textContent = `${results.length} result${results.length === 1 ? "" : "s"} · ${modeText} · ${Math.round(elapsedMs)} ms`;

    if (!results.length) {
      list.appendChild(
        el("div", { class: "state-card" }, [
          el("h2", { text: "No matching sources found" }),
          el("p", {
            text:
              state.mode === "corpus"
                ? "Try one of the offline corpus queries above, or switch Mode to Auto / Live Web."
                : "Try broadening your query, changing Freshness to Any / Historical, or testing Local Corpus mode.",
          }),
        ])
      );
      return;
    }

    results.forEach((item, idx) => {
      const href = safeHttpUrl(item.url);
      const host = hostnameOf(item.url);
      const trustPct = typeof item.trust === "number" ? Math.round(Math.max(0, Math.min(1, item.trust)) * 100) : null;
      const trustCls = trustPct !== null ? (trustPct >= 75 ? "" : trustPct >= 50 ? "is-mid" : "is-low") : "";

      const metaPills = [];
      if (typeof item.score === "number") {
        metaPills.push(pill(`Score ${item.score.toFixed(2)}`, "pill-mono"));
      }
      if (trustPct !== null) {
        metaPills.push(
          el("span", { class: "pill", title: `Trust score ${item.trust.toFixed(3)}` }, [
            "Trust ",
            el("span", { class: "trust-bar" }, [
              el("span", { class: `trust-fill ${trustCls}`.trim(), style: `width:${trustPct}%` }),
            ]),
            ` ${trustPct}%`,
          ])
        );
      }
      if (item.date) {
        metaPills.push(pill(item.date, item.outdated ? "pill-warn" : "pill-fresh"));
      }
      if (item.outdated === true) {
        metaPills.push(pill("Outdated", "pill-warn"));
      }
      if (item.source_kind === "search_snippet") {
        metaPills.push(pill("Search snippet", "pill-info"));
      }
      if (item.section && item.section !== "Root" && item.section !== "Search Snippet") {
        metaPills.push(pill(item.section));
      }

      const card = el(
        "article",
        { class: `result-card${state.selectedUrl === item.url ? " is-selected" : ""}`, "data-url": item.url },
        [
          el("div", { class: "result-head" }, [
            el("span", { class: "rank-num", text: String(idx + 1) }),
            el("span", { class: "source-initial", text: host.slice(0, 1) }),
            href
              ? el("a", { class: "result-url-link", href, target: "_blank", rel: "noopener noreferrer", text: item.url })
              : el("span", { class: "result-url-link", text: item.url }),
          ]),
          el("h2", { class: "result-title" }, [
            href
              ? el("a", { href, target: "_blank", rel: "noopener noreferrer", text: item.title || item.url })
              : document.createTextNode(item.title || item.url),
          ]),
          el("p", { class: "result-snippet", text: item.why || item.snippet || "" }),
          el("div", { class: "result-meta" }, metaPills),
          el("div", { class: "result-actions" }, [
            el("button", {
              type: "button",
              class: "btn-secondary is-accent",
              text: "Inspect Outline",
              onclick: () => inspectSource(item.url, state.query, card),
            }),
            el("button", {
              type: "button",
              class: "btn-secondary",
              text: "Verify Claim",
              onclick: () => {
                $("claimUrlInput").value = item.url;
                if (!$("claimInput").value.trim()) $("claimInput").value = state.query;
                switchTab("verify");
                openDrawer();
                $("claimInput").focus();
              },
            }),
            el("button", {
              type: "button",
              class: "btn-secondary",
              text: "Page & Drift",
              onclick: () => {
                $("pageUrlInput").value = item.url;
                switchTab("page");
                openDrawer();
                runOpenPage(item.url);
              },
            }),
          ]),
        ]
      );
      list.appendChild(card);
    });
  }

  async function runSearch(evt) {
    if (evt) evt.preventDefault();
    const query = $("queryInput").value.trim();
    if (!query) return;

    state.query = query;
    state.mode = $("modeSelect").value;
    const role = $("roleSelect").value || null;
    const freshness = $("freshnessSelect").value || null;
    const maxResults = Number($("maxResultsSelect").value) || 10;

    $("appShell").setAttribute("data-has-results", "true");
    $("searchBtn").disabled = true;
    $("searchSpinner").hidden = false;
    $("clearQueryBtn").hidden = false;
    showSearchSkeletons();
    renderWarnings($("findWarnings"), []);

    const t0 = performance.now();
    try {
      const data = await apiJson("/find", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contract: "agent-search/1",
          query,
          mode: state.mode,
          role,
          freshness,
          max_results: maxResults,
        }),
      });
      renderResults(data, performance.now() - t0);
    } catch (err) {
      $("resultsMeta").hidden = true;
      renderErrorCard($("resultsList"), "Search failed", err);
    } finally {
      $("searchBtn").disabled = false;
      $("searchSpinner").hidden = true;
    }
  }

  // ---- Source Inspection (agent-search/1 POST /inspect) ----
  async function inspectSource(url, query, cardEl = null) {
    state.selectedUrl = url;
    state.selectedSliceId = null;
    state.sliceKindFilter = "all";
    state.sliceQuery = "";

    document.querySelectorAll(".result-card").forEach((c) => {
      c.classList.toggle("is-selected", c === cardEl || c.dataset.url === url);
    });

    switchTab("outline");
    openDrawer();
    $("outlineEmpty").hidden = true;
    const container = $("outlineContent");
    container.hidden = false;
    clear(container);
    container.appendChild(
      el("div", { class: "inline-loading" }, [
        el("span", { class: "spinner" }),
        `Inspecting ${hostnameOf(url)}…`,
      ])
    );

    try {
      const data = await apiJson("/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contract: "agent-search/1",
          url,
          query: query || null,
          mode: state.mode,
          role: $("roleSelect").value || null,
          freshness: $("freshnessSelect").value || null,
        }),
      });
      state.outlineData = data;
      renderOutline(data);
    } catch (err) {
      renderErrorCard(container, "Inspect failed", err);
    }
  }

  function renderOutline(data) {
    const container = $("outlineContent");
    clear(container);

    const href = safeHttpUrl(data.url);
    const fr = data.freshness || null;
    const metaPills = [];
    if (fr) {
      if (typeof fr.freshness_score === "number") {
        metaPills.push(
          pill(`Freshness ${Math.round(fr.freshness_score * 100)}%`, fr.is_likely_outdated ? "pill-warn" : "pill-fresh")
        );
      }
      if (fr.primary_version) metaPills.push(pill(`v${fr.primary_version}`, "pill-info"));
      if (fr.modified_at || fr.published_at) {
        const ymd = String(fr.modified_at || fr.published_at).slice(0, 10);
        metaPills.push(pill(ymd));
      }
      if (typeof fr.age_days === "number") metaPills.push(pill(`${fr.age_days}d old`));
      if (fr.is_likely_outdated) metaPills.push(pill("Likely outdated", "pill-warn"));
    }

    const head = el("div", { class: "source-head" }, [
      el("h3", { text: data.title || data.url }),
      href
        ? el("a", { class: "source-head-url", href, target: "_blank", rel: "noopener noreferrer", text: data.url })
        : el("span", { class: "source-head-url", text: data.url }),
      el("div", { class: "result-meta", style: "margin-bottom:0" }, metaPills),
    ]);
    container.appendChild(head);

    if (Array.isArray(data.warnings) && data.warnings.length) {
      const wBox = el("div", { class: "warning-stack" });
      renderWarnings(wBox, data.warnings);
      container.appendChild(wBox);
    }

    const outline = Array.isArray(data.outline) ? data.outline : [];
    const filterInput = el("input", {
      type: "search",
      class: "slice-filter-input",
      placeholder: `Filter ${outline.length} slices…`,
      value: state.sliceQuery,
      oninput: (e) => {
        state.sliceQuery = e.target.value;
        drawSliceList();
      },
    });

    const kindSelect = el("select", {
      class: "slice-filter-input",
      style: "flex:0 0 auto;width:auto",
      onchange: (e) => {
        state.sliceKindFilter = e.target.value;
        drawSliceList();
      },
    }, [
      el("option", { value: "all", text: "All kinds" }),
      el("option", { value: "section", text: "Section" }),
      el("option", { value: "table", text: "Table" }),
      el("option", { value: "chart", text: "Chart" }),
    ]);

    const controls = el("div", { class: "slice-controls" }, [filterInput, kindSelect]);
    const listWrap = el("div", { class: "slice-list", id: "sliceListWrap" });
    const viewerWrap = el("div", { id: "sliceViewerWrap" });

    container.appendChild(el("div", { class: "section-label", text: `Document Outline (${outline.length} slices)` }));
    container.appendChild(controls);
    container.appendChild(listWrap);
    container.appendChild(viewerWrap);

    function drawSliceList() {
      clear(listWrap);
      const needle = state.sliceQuery.trim().toLowerCase();
      const filtered = outline.filter((s) => {
        if (state.sliceKindFilter !== "all" && s.kind !== state.sliceKindFilter) return false;
        if (needle) {
          const hay = `${s.title || ""} ${s.preview || ""} ${s.section_path || ""}`.toLowerCase();
          if (!hay.includes(needle)) return false;
        }
        return true;
      });
      if (!filtered.length) {
        listWrap.appendChild(el("div", { class: "state-card compact", text: "No slices match the current filter." }));
        return;
      }
      for (const s of filtered) {
        const kindCls = s.kind === "table" ? "pill-info" : s.kind === "chart" ? "pill-warn" : "";
        const btn = el(
          "button",
          {
            type: "button",
            class: `slice-item${state.selectedSliceId === s.slice_id ? " is-active" : ""}`,
            "data-slice-id": s.slice_id,
            onclick: () => openSlice(data.url, s, viewerWrap),
          },
          [
            el("div", { class: "slice-item-top" }, [
              el("span", { class: "slice-title", text: s.title || s.section_path || s.slice_id }),
              el("span", { style: "display:inline-flex;gap:4px;flex-shrink:0" }, [
                pill(s.kind || "section", kindCls),
                pill(`${s.tokens ?? s.token_estimate ?? 0} tok`, "pill-mono"),
              ]),
            ]),
            s.preview ? el("div", { class: "slice-preview", text: s.preview }) : null,
          ]
        );
        listWrap.appendChild(btn);
      }
    }

    drawSliceList();

    // Related links returned by /inspect
    if (Array.isArray(data.related_links) && data.related_links.length) {
      const rList = el(
        "div",
        { class: "related-list" },
        data.related_links.map((lk) =>
          el("button", {
            type: "button",
            class: "related-link-btn",
            text: `↗ ${lk.title || lk.url}`,
            title: lk.url,
            onclick: () => inspectSource(lk.url, state.query),
          })
        )
      );
      container.appendChild(el("div", { class: "related-box" }, [el("h4", { text: "Related Links" }), rList]));
    }

    // Auto-open the top-ranked slice for immediate evidence reading
    if (outline.length) {
      openSlice(data.url, outline[0], viewerWrap);
    }
  }

  // ---- Open Exact Slice (agent-search/1 POST /open) ----
  async function openSlice(url, slice, viewerWrap) {
    state.selectedSliceId = slice.slice_id;
    document.querySelectorAll(".slice-item").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.sliceId === slice.slice_id);
    });

    clear(viewerWrap);
    viewerWrap.appendChild(
      el("div", { class: "inline-loading" }, [
        el("span", { class: "spinner" }),
        "Opening exact evidence slice…",
      ])
    );

    try {
      const data = await apiJson("/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contract: "agent-search/1",
          url,
          slice_id: slice.slice_id,
          mode: state.mode,
        }),
      });

      clear(viewerWrap);
      const copyBtn = el("button", {
        type: "button",
        class: "btn-ghost-sm",
        text: "Copy ID",
        onclick: async () => {
          try {
            await navigator.clipboard.writeText(data.slice_id);
            copyBtn.textContent = "Copied";
            setTimeout(() => (copyBtn.textContent = "Copy ID"), 1400);
          } catch {
            copyBtn.textContent = data.slice_id;
          }
        },
      });

      const bodyNode = el("div", { class: "viewer-body" });
      bodyNode.appendChild(renderRichContent(data.content));

      const viewer = el("div", { class: "content-viewer" }, [
        el("div", { class: "viewer-bar" }, [
          el("span", { class: "mono", text: `${data.kind || "section"} · ${data.slice_id}` }),
          el("span", { style: "display:inline-flex;gap:6px;align-items:center" }, [
            data.date ? pill(data.date, "pill-fresh") : null,
            copyBtn,
          ]),
        ]),
        bodyNode,
      ]);

      viewerWrap.appendChild(viewer);
    } catch (err) {
      renderErrorCard(viewerWrap, "Open slice failed", err);
    }
  }

  // ---- Claim Verification (native POST /inspect) ----
  async function runVerify(evt) {
    if (evt) evt.preventDefault();
    const claim = $("claimInput").value.trim();
    if (!claim) return;
    const urlVal = $("claimUrlInput").value.trim();

    $("verifyBtn").disabled = true;
    $("verifySpinner").hidden = false;
    const out = $("verifyResults");
    clear(out);
    out.appendChild(el("div", { class: "inline-loading" }, [el("span", { class: "spinner" }), "Verifying claim against source text…"]));

    try {
      const payload = {
        claim,
        mode: state.mode,
      };
      if (urlVal) payload.urls = [urlVal];
      const data = await apiJson("/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderVerifyResults(out, data);
    } catch (err) {
      renderErrorCard(out, "Verification failed", err);
    } finally {
      $("verifyBtn").disabled = false;
      $("verifySpinner").hidden = true;
    }
  }

  function renderVerifyResults(out, data) {
    clear(out);
    if (Array.isArray(data.warnings) && data.warnings.length) {
      const wb = el("div", { class: "warning-stack" });
      renderWarnings(wb, data.warnings);
      out.appendChild(wb);
    }

    const confPct = Math.round((data.confidence || 0) * 100);
    out.appendChild(
      el("div", { class: "verdict-card", "data-verdict": data.verdict }, [
        el("div", { class: "verdict-head" }, [
          el("span", { class: "verdict-label", text: String(data.verdict || "unsupported").replace(/_/g, " ") }),
          pill(`${confPct}% confidence`, "pill-mono"),
        ]),
        el("p", { style: "margin:0 0 8px;font-size:13px", text: data.summary || "" }),
        el("div", { class: "result-meta", style: "margin-bottom:0" }, [
          pill(`${data.sources_checked ?? 0} source${data.sources_checked === 1 ? "" : "s"}`),
          pill(`${data.tokens_returned ?? 0} tok returned`, "pill-mono"),
          pill(`${(data.compression_ratio ?? 1).toFixed(1)}× compression`, "pill-mono"),
          pill(`${Math.round(data.latency_ms ?? 0)} ms`, "pill-mono"),
        ]),
      ])
    );

    if (Array.isArray(data.conflicts) && data.conflicts.length) {
      out.appendChild(el("div", { class: "section-label", text: `Conflicts (${data.conflicts.length})` }));
      for (const c of data.conflicts) {
        out.appendChild(
          el("div", { class: "warning-banner", "data-code": "injection" }, [
            el("span", { class: "warning-code", text: c.kind || "conflict" }),
            el("span", { text: c.detail || `${c.value_a} vs ${c.value_b}` }),
          ])
        );
      }
    }

    const evList = Array.isArray(data.evidence) ? data.evidence : [];
    if (evList.length) {
      out.appendChild(el("div", { class: "section-label", text: `Evidence Quotes (${evList.length})` }));
      for (const ev of evList) {
        const statusCls = ev.status === "supports" ? "pill-fresh" : ev.status === "contradicts" ? "pill-danger" : "pill-warn";
        const tags = [];
        if (ev.verified_verbatim) tags.push(pill("Verbatim", "pill-fresh"));
        if (ev.matched_numbers?.length) tags.push(pill(`Numbers: ${ev.matched_numbers.join(", ")}`, "pill-mono"));
        if (ev.matched_versions?.length) tags.push(pill(`Versions: ${ev.matched_versions.join(", ")}`, "pill-info"));
        out.appendChild(
          el("div", { class: "evidence-card" }, [
            el("div", { class: "slice-item-top" }, [
              el("span", { class: "slice-title", text: `${ev.title || hostnameOf(ev.url)} · ${ev.section_path || "Root"}` }),
              pill(ev.status, statusCls),
            ]),
            el("blockquote", { class: `evidence-quote${ev.status === "contradicts" ? " is-contradicts" : ""}`, text: ev.quote || "" }),
            el("div", { class: "result-meta", style: "margin-bottom:0" }, tags),
            ev.mismatch_details?.length
              ? el("p", { style: "margin:6px 0 0;font-size:12px;color:var(--danger)", text: ev.mismatch_details.join("; ") })
              : null,
          ])
        );
      }
    }
  }

  // ---- Page & Drift (native POST /open) ----
  async function runOpenPage(overrideUrl = null) {
    const url = (overrideUrl || $("pageUrlInput").value).trim();
    if (!url) return;
    $("pageUrlInput").value = url;
    const compareUrl = $("compareUrlInput").value.trim() || null;
    const section = $("sectionFilterInput").value.trim() || null;
    const forceRefresh = $("forceRefreshCheck").checked;

    $("openPageBtn").disabled = true;
    $("pageSpinner").hidden = false;
    const out = $("pageResults");
    clear(out);
    out.appendChild(el("div", { class: "inline-loading" }, [el("span", { class: "spinner" }), "Loading page & drift report…"]));

    try {
      const data = await apiJson("/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          compare_url: compareUrl,
          section,
          max_tokens: 1200,
          check_drift: true,
          force_refresh: forceRefresh,
          mode: state.mode,
        }),
      });
      renderPageResults(out, data);
    } catch (err) {
      renderErrorCard(out, "Open page failed", err);
    } finally {
      $("openPageBtn").disabled = false;
      $("pageSpinner").hidden = true;
    }
  }

  function renderPageResults(out, data) {
    clear(out);
    if (Array.isArray(data.warnings) && data.warnings.length) {
      const wb = el("div", { class: "warning-stack" });
      renderWarnings(wb, data.warnings);
      out.appendChild(wb);
    }

    const stats = [
      pill(`HTTP ${data.status_code}`, data.status_code < 400 ? "pill-fresh" : "pill-danger"),
      pill(data.cache_hit ? "Cache hit" : "Fresh fetch", data.cache_hit ? "pill-info" : ""),
      pill(`${data.tokens_returned}/${data.raw_tokens_total} tok`, "pill-mono"),
      pill(`${(data.tokens_saved_pct ?? 0).toFixed(0)}% saved`, "pill-fresh"),
      pill(`${Math.round(data.latency_ms ?? 0)} ms`, "pill-mono"),
    ];
    out.appendChild(
      el("div", { class: "source-head" }, [
        el("h3", { text: data.title || data.url }),
        el("div", { class: "result-meta", style: "margin-bottom:0" }, stats),
      ])
    );

    if (data.drift) {
      const dr = data.drift;
      const dPills = [
        pill(`Mode: ${dr.comparison_mode || "none"}`),
        dr.changed ? pill("Changed", "pill-warn") : pill("No drift", "pill-fresh"),
        pill(`Similarity ${Math.round((dr.similarity ?? 1) * 100)}%`, "pill-mono"),
      ];
      if (dr.version_direction && dr.version_direction !== "unknown" && dr.version_direction !== "same") {
        dPills.push(pill(dr.version_direction, "pill-info"));
      }
      out.appendChild(
        el("div", { class: "drift-card" }, [
          el("strong", { text: "Drift & Version Report" }),
          el("div", { class: "drift-stats" }, dPills),
          el("div", { text: dr.summary || "" }),
        ])
      );
    }

    const passages = Array.isArray(data.passages) ? data.passages : [];
    if (passages.length) {
      out.appendChild(el("div", { class: "section-label", text: `Extracted Passages (${passages.length})` }));
      for (const p of passages) {
        const body = el("div", { class: "viewer-body", style: "max-height:240px" });
        body.appendChild(renderRichContent(p.text));
        out.appendChild(
          el("div", { class: "content-viewer", style: "margin-top:8px" }, [
            el("div", { class: "viewer-bar" }, [
              el("span", { text: p.section_path || "Root" }),
              pill(`${p.token_estimate} tok`, "pill-mono"),
            ]),
            body,
          ])
        );
      }
    }
  }

  // ---- Wire Events ----
  function bindEvents() {
    $("searchForm").addEventListener("submit", runSearch);
    $("queryInput").addEventListener("input", () => {
      $("clearQueryBtn").hidden = !$("queryInput").value;
    });
    $("clearQueryBtn").addEventListener("click", () => {
      $("queryInput").value = "";
      $("clearQueryBtn").hidden = true;
      $("queryInput").focus();
    });
    $("modeSelect").addEventListener("change", () => {
      state.mode = $("modeSelect").value;
    });

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("modeSelect").value = chip.dataset.mode || "corpus";
        state.mode = $("modeSelect").value;
        $("queryInput").value = chip.dataset.query || "";
        $("clearQueryBtn").hidden = false;
        runSearch();
      });
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("openExplorerMobileBtn").addEventListener("click", openDrawer);
    $("closeExplorerBtn").addEventListener("click", closeDrawer);

    $("verifyForm").addEventListener("submit", runVerify);
    $("verifyDemoBtn").addEventListener("click", () => {
      $("modeSelect").value = "corpus";
      state.mode = "corpus";
      $("claimInput").value = "The default HTTP timeout in PyRuntime v4.1 is 90 seconds.";
      $("claimUrlInput").value = "https://docs.pyruntime.org/v4.1/config";
    });

    $("pageForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runOpenPage();
    });

    // Health popover
    $("healthToggle").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("healthPopover");
      const open = pop.hidden;
      pop.hidden = !open;
      $("healthToggle").setAttribute("aria-expanded", open ? "true" : "false");
    });
    $("healthRefreshBtn").addEventListener("click", loadHealth);
    document.addEventListener("click", (e) => {
      if (!$("healthPopover").hidden && !e.target.closest(".health-wrap")) {
        $("healthPopover").hidden = true;
        $("healthToggle").setAttribute("aria-expanded", "false");
      }
    });

    // Keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "")) {
        e.preventDefault();
        $("queryInput").focus();
      } else if (e.key === "Escape") {
        $("healthPopover").hidden = true;
        $("healthToggle").setAttribute("aria-expanded", "false");
        closeDrawer();
      }
    });
  }

  initTheme();
  bindEvents();
  loadHealth();
})();
