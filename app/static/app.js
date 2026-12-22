/* Eka Lab console — dependency-free, same-origin API client. */
(function () {
  "use strict";

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  class SafeHTML {
    constructor(value) { this.value = String(value); }
  }

  function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, function (char) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char];
    });
  }

  function safeValue(value) {
    if (value instanceof SafeHTML) return value.value;
    if (Array.isArray(value)) return value.map(safeValue).join("");
    if (value === null || value === undefined || value === false || value === true) return "";
    return escapeHTML(value);
  }

  // All interpolations are escaped unless they are SafeHTML produced by this tag.
  function html(strings) {
    const values = Array.prototype.slice.call(arguments, 1);
    let output = "";
    strings.forEach(function (string, index) {
      output += string;
      if (index < values.length) output += safeValue(values[index]);
    });
    return new SafeHTML(output);
  }

  function paint(element, template) {
    if (!element) return;
    const isTemplate = template instanceof SafeHTML;
    const isTemplateList = Array.isArray(template) && template.every(function (item) {
      return item instanceof SafeHTML;
    });
    if (!isTemplate && !isTemplateList) {
      throw new Error("paint() only accepts safe HTML templates");
    }
    element.innerHTML = isTemplate ? template.value : template.map(function (item) {
      return item.value;
    }).join("");
  }

  const ICON_NAMES = new Set([
    "chat", "book", "chart", "layers", "activity", "plus", "send", "spark", "cpu",
    "database", "clock", "token", "route", "search", "tool", "check", "x", "alert",
    "chevron", "upload", "refresh", "trash", "server", "shield", "file", "arrow-right",
    "external", "copy", "menu", "info", "target"
  ]);

  function icon(name) {
    const safeName = ICON_NAMES.has(name) ? name : "info";
    return new SafeHTML('<svg class="icon" aria-hidden="true"><use href="#i-' + safeName + '"></use></svg>');
  }

  function asArray(value) { return Array.isArray(value) ? value : []; }
  function asObject(value) { return value && typeof value === "object" && !Array.isArray(value) ? value : {}; }

  function maybeParsed(value) {
    if (typeof value !== "string") return value;
    const trimmed = value.trim();
    if (!trimmed || !/^[[{]/.test(trimmed)) return value;
    try { return JSON.parse(trimmed); } catch (_) { return value; }
  }

  function display(value, fallback) {
    const empty = fallback === undefined ? "—" : fallback;
    if (value === null || value === undefined || value === "") return empty;
    if (value === true) return "是";
    if (value === false) return "否";
    if (typeof value === "object") {
      try { return JSON.stringify(value); } catch (_) { return String(value); }
    }
    return String(value);
  }

  function prettyJSON(value) {
    if (value === undefined || value === null) return "—";
    if (typeof value === "string") {
      const parsed = maybeParsed(value);
      if (parsed !== value) return JSON.stringify(parsed, null, 2);
      return value;
    }
    try { return JSON.stringify(value, null, 2); } catch (_) { return String(value); }
  }

  function formatNumber(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (Number.isFinite(number)) return number.toLocaleString("zh-CN");
    return String(value);
  }

  function round1(number) { return Math.round(number * 10) / 10; }

  function formatMs(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    return (Math.round(number * 10) / 10).toLocaleString("zh-CN") + " ms";
  }

  function formatScore(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    if (number !== 0 && Math.abs(number) < 0.0001) return number.toExponential(2);
    return number.toFixed(4);
  }

  function formatBytes(bytes) {
    const number = Number(bytes) || 0;
    if (number < 1024) return number + " B";
    if (number < 1024 * 1024) return (number / 1024).toFixed(1) + " KB";
    return (number / 1024 / 1024).toFixed(2) + " MB";
  }

  function formatDate(value) {
    if (!value) return "—";
    if (typeof value === "string" && /^\d{4}-\d{2}-\d{2}[T ]/.test(value)) {
      const normalized = value.replace(" ", "T");
      const date = new Date(normalized);
      if (!Number.isNaN(date.getTime())) return formatDateObject(date);
      return value.slice(0, 16).replace("T", " ");
    }
    let number = Number(value);
    if (Number.isFinite(number)) {
      if (number < 100000000000) number *= 1000;
      const date = new Date(number);
      if (!Number.isNaN(date.getTime())) return formatDateObject(date);
    }
    const date = new Date(value);
    if (!Number.isNaN(date.getTime())) return formatDateObject(date);
    return String(value);
  }

  function pad2(value) { return String(value).padStart(2, "0"); }
  function formatDateObject(date) {
    return date.getFullYear() + "-" + pad2(date.getMonth() + 1) + "-" + pad2(date.getDate()) +
      " " + pad2(date.getHours()) + ":" + pad2(date.getMinutes());
  }

  function engineLabel(engine) {
    if (engine === "llm") return "真实大模型";
    if (engine === "local_demo") return "本地演示引擎";
    return display(engine, "引擎未标识");
  }

  function agentLabel(agent) {
    const labels = {
      knowledge: "知识专家", math: "数学专家", general: "通用专家",
      supervisor: "Supervisor", retriever: "检索专家"
    };
    if (!agent) return "";
    return labels[agent] ? agent + " · " + labels[agent] : String(agent);
  }

  function embeddingLabel(provider) {
    if (!provider) return "—";
    const value = String(provider);
    if (/hash/i.test(value)) return "Hash 演示向量";
    if (/bge/i.test(value)) return "BGE 本地模型";
    if (/openai/i.test(value)) return "OpenAI Embedding";
    return value;
  }

  function routeLabel(route) {
    const labels = { rules: "规则分诊", llm: "LLM 分诊", default: "默认路由", direct: "直接路由" };
    if (!route) return "";
    return labels[route] || String(route);
  }

  function errorMessage(error, fallback) {
    if (error && error.message) return error.message;
    return fallback || "请求失败，请稍后重试。";
  }

  const API_KEY_STORAGE = "eka_api_key";
  function getStoredApiKey() {
    try { return window.sessionStorage.getItem(API_KEY_STORAGE) || ""; } catch (_) { return ""; }
  }
  function setStoredApiKey(value) {
    try {
      if (value) window.sessionStorage.setItem(API_KEY_STORAGE, value);
      else window.sessionStorage.removeItem(API_KEY_STORAGE);
    } catch (_) { /* storage unavailable */ }
  }

  async function api(path, options) {
    const settings = options || {};
    const timeout = settings.timeout || 120000;
    const controller = new AbortController();
    const timer = window.setTimeout(function () { controller.abort(); }, timeout);
    const fetchOptions = Object.assign({}, settings, { signal: controller.signal });
    delete fetchOptions.timeout;
    fetchOptions.headers = new Headers(settings.headers || {});
    if (settings.body && !(settings.body instanceof FormData) && !fetchOptions.headers.has("Content-Type")) {
      fetchOptions.headers.set("Content-Type", "application/json");
    }
    const storedKey = getStoredApiKey();
    if (storedKey && !fetchOptions.headers.has("X-API-Key")) {
      fetchOptions.headers.set("X-API-Key", storedKey);
    }

    let response;
    try {
      response = await fetch(path, fetchOptions);
      const raw = await response.text();
      let payload = null;
      if (raw) {
        try { payload = JSON.parse(raw); } catch (_) { payload = raw; }
      }
      if (!response.ok) {
        let message = "HTTP " + response.status;
        if (payload && typeof payload === "object" && payload.detail !== undefined) {
          const detail = payload.detail;
          if (Array.isArray(detail)) {
            message = detail.map(function (item) {
              return item && item.msg ? item.msg : display(item, "参数校验失败");
            }).join("；");
          } else if (typeof detail === "string") {
            message = detail;
          } else {
            message = display(detail, message);
          }
        } else if (typeof payload === "string" && payload.trim()) {
          message = payload.slice(0, 300);
        }
        if (response.status === 401 && path !== "/api/auth/me") {
          window.setTimeout(handleApiUnauthorized, 0);
        }
        const error = new Error(message);
        error.status = response.status;
        error.payload = payload;
        throw error;
      }
      return payload;
    } catch (error) {
      if (error.name === "AbortError") {
        throw new Error("请求超过 " + Math.round(timeout / 1000) + " 秒，请检查后端任务是否仍在执行。");
      }
      if (error instanceof TypeError) {
        throw new Error("无法连接 API，请确认 FastAPI 服务已在当前端口启动。");
      }
      throw error;
    } finally {
      window.clearTimeout(timer);
    }
  }

  const elements = {
    topbarTitle: $("#topbar-title"),
    globalHealth: $("#global-health"),
    globalHealthText: $("#global-health-text"),
    globalEngine: $("#global-engine"),
    globalEngineText: $("#global-engine-text"),
    sidebarStatusDot: $("#sidebar-status-dot"),
    sidebarStatusText: $("#sidebar-status-text"),
    sidebarBackend: $("#sidebar-backend"),
    sidebarEngine: $("#sidebar-engine"),
    sidebarEmbedding: $("#sidebar-embedding"),
    sidebarIdentity: $("#sidebar-identity"),
    authButton: $("#auth-button"),
    authDialog: $("#auth-dialog"),
    authDialogStatus: $("#auth-dialog-status"),
    apiKeyInput: $("#api-key-input"),
    saveApiKeyButton: $("#save-api-key-button"),
    clearApiKeyButton: $("#clear-api-key-button"),
    chatForm: $("#chat-form"),
    chatInput: $("#chat-input"),
    sendButton: $("#send-button"),
    newChatButton: $("#new-chat-button"),
    chatEmpty: $("#chat-empty"),
    messageList: $("#message-list"),
    chatMessages: $("#chat-messages"),
    runPanel: $("#run-panel"),
    chatDocuments: $("#chat-documents"),
    chatChunks: $("#chat-chunks"),
    chatQueries: $("#chat-queries"),
    chatBackendNote: $("#chat-backend-note"),
    statDocuments: $("#stat-documents"),
    statChunks: $("#stat-chunks"),
    statQueries: $("#stat-queries"),
    statEmbedding: $("#stat-embedding"),
    statBackend: $("#stat-backend"),
    refreshDocuments: $("#refresh-documents"),
    documentsBody: $("#documents-body"),
    documentsCount: $("#documents-count"),
    documentsSubtitle: $("#documents-subtitle"),
    uploadForm: $("#upload-form"),
    documentFile: $("#document-file"),
    dropzone: $("#dropzone"),
    dropzoneTitle: $("#dropzone-title"),
    selectedFile: $("#selected-file"),
    selectedFileName: $("#selected-file-name"),
    selectedFileSize: $("#selected-file-size"),
    clearFile: $("#clear-file"),
    uploadError: $("#upload-error"),
    uploadButton: $("#upload-button"),
    resetDemoButton: $("#reset-demo-button"),
    resetDialog: $("#reset-dialog"),
    confirmReset: $("#confirm-reset-button"),
    retrievalForm: $("#retrieval-form"),
    retrievalQuery: $("#retrieval-query"),
    retrievalTopK: $("#retrieval-top-k"),
    retrievalButton: $("#retrieval-button"),
    retrievalTabs: $("#retrieval-tabs"),
    retrievalStageTitle: $("#retrieval-stage-title"),
    retrievalStageDescription: $("#retrieval-stage-description"),
    retrievalQueryEcho: $("#retrieval-query-echo"),
    retrievalResults: $("#retrieval-results"),
    evalForm: $("#eval-form"),
    evalLimit: $("#eval-limit"),
    runEvalButton: $("#run-eval-button"),
    evalProgress: $("#eval-progress"),
    evalProgressText: $("#eval-progress-text"),
    evalRecall1: $("#eval-recall1"),
    evalRecall3: $("#eval-recall3"),
    evalMrr: $("#eval-mrr"),
    evalLatency: $("#eval-latency"),
    evalSampleNote: $("#eval-sample-note"),
    evalScope: $("#eval-scope"),
    evalResults: $("#eval-results"),
    historyRetrievalBody: $("#history-retrieval-body"),
    historyE2EBody: $("#history-e2e-body"),
    refreshMonitor: $("#refresh-monitor"),
    monitorUpdated: $("#monitor-updated"),
    monitorOverview: $("#monitor-overview"),
    monitorLogs: $("#monitor-logs"),
    logsCount: $("#logs-count"),
    toastContainer: $("#toast-container")
  };

  const VIEW_TITLES = {
    chat: "对话工作台", knowledge: "知识库", evaluation: "评测与监控", architecture: "架构与演示"
  };

  const state = {
    view: "chat",
    health: null,
    stats: null,
    auth: { me: null },
    documents: [],
    documentsTotal: 0,
    documentsLoading: false,
    documentsLoaded: false,
    documentsError: "",
    documentsSeq: 0,
    selectedFile: null,
    uploading: false,
    resetting: false,
    chat: {
      mode: "single",
      threadId: null,
      messages: [],
      busy: false,
      lastResponse: null,
      runError: "",
      runLoading: false
    },
    retrieval: null,
    retrievalLoading: false,
    retrievalError: "",
    retrievalQuery: "",
    retrievalTopK: 10,
    stage: "vector",
    evalLoading: false,
    evalResult: null,
    history: null,
    historyLoading: false,
    historyError: "",
    monitor: null,
    logs: [],
    logsError: "",
    monitorLoading: false,
    monitorSeq: 0,
    expandedLogs: new Set()
  };

  function toast(message, type, duration) {
    const kind = ["success", "error", "warning"].indexOf(type) >= 0 ? type : "success";
    const element = document.createElement("div");
    element.className = "toast " + kind;
    const toastIcon = kind === "success" ? "check" : "alert";
    paint(element, html`${icon(toastIcon)}<span class="toast-message">${display(message, "操作完成")}</span><button class="toast-close" type="button" aria-label="关闭提示">${icon("x")}</button>`);
    elements.toastContainer.appendChild(element);
    while (elements.toastContainer.children.length > 4) {
      elements.toastContainer.removeChild(elements.toastContainer.firstElementChild);
    }
    let timer;
    function close() {
      window.clearTimeout(timer);
      if (!element.isConnected) return;
      element.classList.add("is-leaving");
      window.setTimeout(function () { element.remove(); }, 190);
    }
    $(".toast-close", element).addEventListener("click", close);
    timer = window.setTimeout(close, duration || (kind === "error" ? 6500 : 4200));
  }

  function setButtonLoading(button, loading, loadingText) {
    if (!button) return;
    const label = $(".btn-label", button);
    if (loading) {
      if (label) {
        if (!button.dataset.idleLabel) button.dataset.idleLabel = label.textContent;
        label.textContent = loadingText || "处理中…";
      }
      button.classList.add("is-loading");
      button.disabled = true;
      button.setAttribute("aria-busy", "true");
    } else {
      button.classList.remove("is-loading");
      button.removeAttribute("aria-busy");
      button.disabled = false;
      if (label && button.dataset.idleLabel) label.textContent = button.dataset.idleLabel;
    }
  }

  function loadingBlock(message) {
    return html`<div class="loading-block"><span class="spinner"></span><p>${display(message, "正在加载…")}</p></div>`;
  }

  function emptyState(title, description, iconName, compact) {
    return html`<div class="empty-state ${compact ? "compact-empty" : ""}"><span class="empty-state-icon">${icon(iconName || "info")}</span><h3>${display(title, "暂无数据")}</h3><p>${display(description, "")}</p></div>`;
  }

  function errorState(message, retryAction, compact) {
    return html`<div class="empty-state error-state ${compact ? "compact-empty" : ""}"><span class="empty-state-icon">${icon("alert")}</span><h3>加载未完成</h3><p>${display(message, "请求失败")}</p>${retryAction ? html`<button class="btn btn-secondary btn-sm" type="button" data-action="${retryAction}">${icon("refresh")}重新加载</button>` : ""}</div>`;
  }

  function switchView(view, updateHash) {
    if (!VIEW_TITLES[view]) view = "chat";
    state.view = view;
    $$('[data-view]').forEach(function (button) {
      const active = button.dataset.view === view;
      button.classList.toggle("is-active", active);
      if (active) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    });
    $$('[data-view-panel]').forEach(function (panel) {
      const active = panel.dataset.viewPanel === view;
      panel.hidden = !active;
      panel.classList.toggle("is-visible", active);
    });
    elements.topbarTitle.textContent = VIEW_TITLES[view];
    document.title = VIEW_TITLES[view] + " · Eka Lab";
    if (updateHash !== false) {
      try { window.history.replaceState(null, "", "#" + view); } catch (_) { /* optional */ }
    }
    if (view === "knowledge") {
      refreshStats();
      if (!state.documentsLoaded && !state.documentsLoading) loadDocuments();
    } else if (view === "evaluation") {
      if (!state.history && !state.historyLoading) loadHistory();
      refreshMonitor();
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  function renderHealth() {
    const health = state.health;
    if (!health) return;
    elements.globalHealth.classList.add("is-online");
    elements.globalHealth.classList.remove("is-offline");
    elements.globalHealthText.textContent = health.status && health.status !== "ok" ? "服务已连接" : "服务正常";
    elements.globalHealth.title = "最近检查：" + formatDate(Date.now());
    elements.sidebarStatusDot.classList.add("is-online");
    elements.sidebarStatusDot.classList.remove("is-offline");
    elements.sidebarStatusText.textContent = "已连接";

    const engine = health.engine || (health.llm_configured === true ? "llm" : health.llm_configured === false ? "local_demo" : "");
    elements.globalEngine.classList.toggle("is-demo", engine === "local_demo");
    elements.globalEngineText.textContent = engine ? engineLabel(engine) : "引擎待标识";
    elements.sidebarEngine.textContent = engine || "—";
    elements.sidebarEngine.title = engineLabel(engine);
    elements.sidebarBackend.textContent = display(health.backend);
    elements.sidebarBackend.title = display(health.backend);
    elements.sidebarEmbedding.textContent = embeddingLabel(health.embedding_provider);
    elements.sidebarEmbedding.title = display(health.embedding_provider);
    renderStats();
  }

  function renderHealthError(message) {
    elements.globalHealth.classList.remove("is-online");
    elements.globalHealth.classList.add("is-offline");
    elements.globalHealthText.textContent = "API 未连接";
    elements.globalHealth.title = message;
    elements.globalEngineText.textContent = "引擎未知";
    elements.globalEngine.classList.remove("is-demo");
    elements.sidebarStatusDot.classList.remove("is-online");
    elements.sidebarStatusDot.classList.add("is-offline");
    elements.sidebarStatusText.textContent = "已断开";
    elements.sidebarBackend.textContent = "不可用";
    elements.sidebarEngine.textContent = "—";
    elements.sidebarEmbedding.textContent = "—";
  }

  async function refreshHealth(options) {
    const silent = options && options.silent;
    try {
      state.health = await api("/api/health", { timeout: 10000 });
      renderHealth();
    } catch (error) {
      renderHealthError(error.message);
      if (!silent) toast(errorMessage(error, "健康检查失败"), "error");
    }
  }

  function renderStats() {
    const stats = state.stats || {};
    const health = state.health || {};
    const documents = stats.documents !== undefined ? stats.documents : health.documents;
    const chunks = stats.chunks !== undefined ? stats.chunks : health.chunks;
    const queries = stats.queries;
    const backend = stats.backend || health.backend;
    const embedding = stats.embedding_provider || health.embedding_provider;

    elements.statDocuments.textContent = formatNumber(documents);
    elements.statChunks.textContent = formatNumber(chunks);
    elements.statQueries.textContent = formatNumber(queries);
    elements.chatDocuments.textContent = formatNumber(documents);
    elements.chatChunks.textContent = formatNumber(chunks);
    elements.chatQueries.textContent = formatNumber(queries);
    elements.statEmbedding.textContent = embeddingLabel(embedding);
    elements.statEmbedding.title = display(embedding, "");
    elements.statBackend.textContent = backend ? "后端 " + backend + (embedding ? " · " + embedding : "") : "等待服务健康检查";
    elements.chatBackendNote.textContent = backend ? "当前后端：" + backend + (embedding ? " · " + embeddingLabel(embedding) : "") : "等待后端统计";
    elements.chatBackendNote.title = backend || "";
  }

  async function refreshStats() {
    try {
      state.stats = await api("/api/stats", { timeout: 15000 });
      renderStats();
    } catch (_) {
      if (state.health) renderStats();
    }
  }

  /* ---------- Auth identity ---------- */

  function renderAuth() {
    const me = state.auth.me;
    if (!elements.sidebarIdentity) return;
    if (!me) {
      elements.sidebarIdentity.textContent = "—";
      elements.sidebarIdentity.title = "";
      return;
    }
    if (!me.authenticated) {
      elements.sidebarIdentity.textContent = "未认证";
      elements.sidebarIdentity.title = "服务已开启 API Key 鉴权，请点击下方按钮输入 Key";
      return;
    }
    const tenant = display(me.tenant_id, "default");
    const role = display(me.role, "user");
    const suffix = me.auth_mode === "open" ? " · 开放" : "";
    elements.sidebarIdentity.textContent = tenant + " · " + role + suffix;
    elements.sidebarIdentity.title = "租户 " + tenant + " · 角色 " + role + (me.actor ? " · " + me.actor : "");
  }

  function authDialogText() {
    const me = state.auth.me;
    if (!me) return "正在读取鉴权状态…";
    if (me.auth_required && !me.authenticated) {
      return me.reason === "invalid"
        ? "当前 API Key 无效：请输入有效的 X-API-Key 后继续。"
        : "当前服务已开启 API Key 鉴权：请输入 X-API-Key 后继续。";
    }
    if (me.auth_required && me.authenticated) {
      return "已认证：租户 " + display(me.tenant_id) + " · 角色 " + display(me.role) +
        "。输入新的 API Key 可切换身份（仅保存在本标签页会话，不会写入磁盘）。";
    }
    return "当前为开放演示模式（未配置 API_KEYS），无需 Key 即可访问。输入 Key 可在鉴权开启后使用。";
  }

  function openAuthDialog(message) {
    if (!elements.authDialog) return;
    elements.authDialogStatus.textContent = message || authDialogText();
    if (!elements.authDialog.open && typeof elements.authDialog.showModal === "function") {
      elements.authDialog.showModal();
    }
  }

  async function loadAuthMe(options) {
    try {
      state.auth.me = await api("/api/auth/me", { timeout: 10000 });
      renderAuth();
      if (state.auth.me && state.auth.me.auth_required && !state.auth.me.authenticated && !(options && options.silent)) {
        openAuthDialog();
      }
    } catch (_) {
      renderAuth();
    }
  }

  async function handleApiUnauthorized() {
    await loadAuthMe({ silent: true });
    openAuthDialog("请求被拒绝（401）：请输入有效的 API Key 后重试。");
  }

  function saveApiKey() {
    const value = elements.apiKeyInput ? elements.apiKeyInput.value.trim() : "";
    setStoredApiKey(value);
    if (elements.apiKeyInput) elements.apiKeyInput.value = "";
    if (elements.authDialog && elements.authDialog.open) elements.authDialog.close();
    refreshHealth({ silent: true });
    refreshStats();
    loadAuthMe();
    if (state.view === "knowledge" && state.documentsLoaded) loadDocuments();
    if (state.view === "evaluation") refreshMonitor();
    toast(value ? "已保存 API Key，正在以新身份重新连接。" : "已清除 API Key。", value ? "success" : "warning");
  }

  function clearApiKey() {
    setStoredApiKey("");
    if (elements.apiKeyInput) elements.apiKeyInput.value = "";
    refreshHealth({ silent: true });
    refreshStats();
    loadAuthMe();
    toast("已清除本标签页保存的 API Key。", "warning");
  }

  /* ---------- Chat ---------- */

  function scrollChatToBottom() {
    window.requestAnimationFrame(function () {
      elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    });
  }

  function updateSendButton() {
    const hasText = elements.chatInput.value.trim().length > 0;
    elements.sendButton.disabled = state.chat.busy || !hasText;
    elements.sendButton.classList.toggle("is-loading", state.chat.busy);
    const label = $(".btn-label", elements.sendButton);
    if (label) label.textContent = state.chat.busy ? "执行中" : "发送";
    elements.newChatButton.disabled = state.chat.busy;
    $$(".mode-button").forEach(function (button) { button.disabled = state.chat.busy; });
    elements.chatMessages.setAttribute("aria-busy", state.chat.busy ? "true" : "false");
  }

  function resizeChatInput() {
    elements.chatInput.style.height = "auto";
    elements.chatInput.style.height = Math.min(elements.chatInput.scrollHeight, 130) + "px";
  }

  function sourceCards(sources) {
    const items = asArray(sources);
    if (!items.length) return "";
    return html`<div class="answer-sources"><div class="evidence-heading">${icon("book")}答案来源 · ${items.length}</div><div class="source-grid">${items.map(function (source, index) {
      const item = asObject(source);
      const title = item.title || item.source || ("文档 " + display(item.document_id, ""));
      return html`<article class="source-card"><div class="source-top"><span class="source-index">${display(item.index, index + 1)}</span><strong class="source-title" title="${display(title)}">${display(title, "未命名文档")}</strong>${item.score !== undefined ? html`<span class="source-score">score ${formatScore(item.score)}</span>` : ""}</div><p class="source-content">${display(item.content, "无来源正文")}</p><div class="source-id">chunk: ${display(item.chunk_id)} · document: ${display(item.document_id)}</div></article>`;
    })}</div></div>`;
  }

  function traceTemplate(trace) {
    const events = asArray(maybeParsed(trace));
    if (!events.length) return html`<p class="trace-summary">本次响应未返回结构化 trace。</p>`;
    const typeLabels = { route: "route", llm: "llm", tool: "tool", retrieval: "retrieval" };
    return html`<div class="trace-list">${events.map(function (event, index) {
      const item = asObject(event);
      const type = display(item.type, "event");
      const failed = /error|fail|失败/i.test(display(item.status, ""));
      const args = item.args !== undefined ? prettyJSON(item.args) : "";
      return html`<div class="trace-item"><div class="trace-type">${typeLabels[type] || type}</div><div class="trace-content"><div class="trace-title-row"><strong class="trace-name">${display(item.name, "步骤 " + (item.step !== undefined ? item.step : index + 1))}</strong>${item.step !== undefined ? html`<span class="trace-duration">#${display(item.step)}</span>` : ""}${item.duration_ms !== undefined && item.duration_ms !== null ? html`<span class="trace-duration">${formatMs(item.duration_ms)}</span>` : ""}<span class="trace-status ${failed ? "error" : ""}">${item.status !== undefined ? display(item.status) : "已记录"}</span></div>${item.summary ? html`<p class="trace-summary">${display(item.summary)}</p>` : ""}${args ? html`<pre class="trace-args">${args}</pre>` : ""}</div></div>`;
    })}</div>`;
  }

  function retrievalEvidence(sources, trace) {
    const items = asArray(sources);
    const events = asArray(maybeParsed(trace)).filter(function (event) {
      return asObject(event).type === "retrieval";
    });
    if (!items.length && !events.length) return "";
    return html`<details class="trace-disclosure" data-evidence-details><summary>${icon("search")}<span>检索证据 · Parent 来源与检索事件</span><svg class="icon chevron"><use href="#i-chevron"></use></svg></summary><div class="trace-body">${items.length ? html`<div class="evidence-list">${items.map(function (source, index) {
      const item = asObject(source);
      return html`<div class="evidence-item"><div class="evidence-meta"><strong>#${display(item.index, index + 1)} parent ${display(item.chunk_id)}</strong><span>doc ${display(item.document_id)}</span><span>score ${formatScore(item.score)}</span></div><p class="evidence-text">${display(item.content, "")}</p></div>`;
    })}</div>` : ""}${events.length ? html`<div class="trace-list retrieval-event-list">${events.map(function (event) {
      const item = asObject(event);
      return html`<div class="evidence-item"><div class="evidence-meta"><strong>${display(item.name, "retrieval")}</strong><span>${display(item.status, "已记录")}</span>${item.duration_ms !== undefined ? html`<span>${formatMs(item.duration_ms)}</span>` : ""}</div>${item.summary ? html`<p class="trace-summary">${display(item.summary)}</p>` : ""}${item.args !== undefined ? html`<pre class="trace-args">${prettyJSON(item.args)}</pre>` : ""}</div>`;
    })}</div>` : ""}<p class="evidence-parent-note">Parent 正文、child_ids 以及向量 / BM25 / RRF / 精排分数，请在“知识库 → 检索链路调试”中逐阶段核对。</p><button class="text-button evidence-link" type="button" data-go-view="knowledge">前往检索调试${icon("arrow-right")}</button></div></details>`;
  }

  function assistantMessageTemplate(message) {
    if (message.pending) {
      return html`<article class="message assistant"><span class="message-avatar">${icon("spark")}</span><div class="message-body"><div class="message-author"><strong>Eka Agent</strong><span>正在执行检索与工具链路</span></div><div class="message-bubble"><span class="typing-dots" aria-label="正在处理"><i></i><i></i><i></i></span></div></div></article>`;
    }
    if (message.error) {
      return html`<article class="message assistant error"><span class="message-avatar">${icon("alert")}</span><div class="message-body"><div class="message-author"><strong>请求未完成</strong></div><div class="message-bubble">${display(message.error, "问答请求失败")}</div><div class="message-meta"><button class="text-button retry-chat" type="button" data-retry-question="${display(message.question, "")}">${icon("refresh")}重试本次问题</button></div></div></article>`;
    }

    const response = asObject(message.response);
    const sources = asArray(response.sources);
    const trace = asArray(maybeParsed(response.trace));
    const tools = asArray(response.used_tools);
    const engine = response.engine || "unknown";
    const hasTokenUsage = response.prompt_tokens !== undefined || response.completion_tokens !== undefined;
    const totalTokens = hasTokenUsage ? Number(response.prompt_tokens || 0) + Number(response.completion_tokens || 0) : null;

    return html`<article class="message assistant"><span class="message-avatar">${icon("spark")}</span><div class="message-body"><div class="message-author"><strong>Eka Agent</strong>${response.engine ? html`<span class="engine-inline run-tag engine-${engine}">${engineLabel(engine)}</span>` : ""}${response.agent ? html`<span>${agentLabel(response.agent)}</span>` : ""}</div><div class="message-bubble">${display(response.answer, "后端未返回答案")}</div><div class="message-meta">${response.latency_ms !== undefined ? html`<span title="端到端延迟">${icon("clock")}${formatMs(response.latency_ms)}</span>` : ""}<span title="输入 / 输出 Token">${icon("token")}${totalTokens === null ? "Token 未计量" : formatNumber(totalTokens) + " tokens"}</span>${response.steps !== undefined ? html`<span>${icon("route")}${display(response.steps)} 步</span>` : ""}${response.route_source ? html`<span>${routeLabel(response.route_source)}</span>` : ""}<span>${display(message.time, "")}</span></div>${tools.length ? html`<div class="message-tools">${tools.map(function (tool) { return html`<span class="tool-chip">${icon("tool")}${display(tool)}</span>`; })}</div>` : ""}${response.fallback_reason ? html`<div class="fallback-note">${icon("alert")}<span>已降级到本地演示引擎：${display(response.fallback_reason)}</span></div>` : ""}${response.citation_note ? html`<div class="fallback-note">${icon("info")}<span>来源提示：${display(response.citation_note)}</span></div>` : ""}${sourceCards(sources)}${trace.length ? html`<details class="trace-disclosure" data-trace-details><summary>${icon("activity")}<span>执行轨迹</span><span class="trace-count">${trace.length} events</span><svg class="icon chevron"><use href="#i-chevron"></use></svg></summary><div class="trace-body">${traceTemplate(trace)}</div></details>` : ""}${retrievalEvidence(sources, trace)}</div></article>`;
  }

  function renderMessages() {
    const messages = state.chat.messages;
    elements.chatEmpty.hidden = messages.length > 0;
    paint(elements.messageList, messages.map(function (message) {
      if (message.role === "user") {
        return html`<article class="message user"><span class="message-avatar">${icon("chat")}</span><div class="message-body"><div class="message-author"><strong>我</strong><span>${display(message.time, "")}</span></div><div class="message-bubble">${display(message.content, "")}</div></div></article>`;
      }
      return assistantMessageTemplate(message);
    }));
  }

  function renderRunPanel() {
    if (state.chat.runLoading) {
      paint(elements.runPanel, html`<div class="aside-empty"><span class="spinner"></span><p class="run-loading-text">正在记录路由、工具调用与检索证据…</p></div>`);
      return;
    }
    if (state.chat.runError) {
      paint(elements.runPanel, html`<div class="aside-empty run-error"><span class="aside-empty-icon">${icon("alert")}</span><p>${display(state.chat.runError)}</p></div>`);
      return;
    }
    const response = state.chat.lastResponse;
    if (!response) {
      paint(elements.runPanel, html`<div class="aside-empty"><span class="aside-empty-icon">${icon("activity")}</span><p>发送问题后，这里会显示延迟、Token、步数与路由。</p></div>`);
      return;
    }
    const sources = asArray(response.sources);
    const trace = asArray(maybeParsed(response.trace));
    const tools = asArray(response.used_tools);
    const hasTokenUsage = response.prompt_tokens !== undefined || response.completion_tokens !== undefined;
    const tokens = hasTokenUsage ? Number(response.prompt_tokens || 0) + Number(response.completion_tokens || 0) : null;
    paint(elements.runPanel, html`<div class="run-metrics"><div class="run-metric"><span>端到端延迟</span><strong title="${formatMs(response.latency_ms)}">${response.latency_ms !== undefined ? formatMs(response.latency_ms) : "—"}</strong></div><div class="run-metric"><span>总 Token</span><strong title="${tokens === null ? "local_demo 可能不产生模型 Token" : "输入与输出 Token 之和"}">${tokens === null ? "未计量" : formatNumber(tokens)}</strong></div><div class="run-metric"><span>Agent 步数</span><strong>${display(response.steps)}</strong></div><div class="run-metric"><span>答案来源</span><strong>${sources.length} 条</strong></div></div><div class="run-tags">${response.engine ? html`<span class="run-tag engine-${response.engine}">${icon("cpu")}${engineLabel(response.engine)}</span>` : ""}${response.agent ? html`<span class="run-tag">${icon("route")}${agentLabel(response.agent)}</span>` : ""}${response.route_source ? html`<span class="run-tag">${routeLabel(response.route_source)}</span>` : ""}<span class="run-tag" title="输入 / 输出 Token；未返回时不按 0 计算">Token ${response.prompt_tokens === undefined && response.completion_tokens === undefined ? "未计量" : display(response.prompt_tokens, 0) + " / " + display(response.completion_tokens, 0)}</span></div>${tools.length ? html`<div class="run-tags run-tools">${tools.map(function (tool) { return html`<span class="run-tag">${icon("tool")}${display(tool)}</span>`; })}</div>` : ""}<div class="run-links">${trace.length ? html`<button class="run-link" type="button" data-run-target="trace"><span>展开本次执行轨迹</span>${icon("chevron")}</button>` : ""}${sources.length ? html`<button class="run-link" type="button" data-run-target="sources"><span>查看检索证据</span>${icon("chevron")}</button>` : ""}<button class="run-link" type="button" data-go-view="evaluation"><span>查看运行日志与监控</span>${icon("chevron")}</button></div>`);
  }

  function renderChat() {
    renderMessages();
    renderRunPanel();
    updateSendButton();
  }

  async function sendQuestion(question, options) {
    const settings = options || {};
    const content = String(question || "").trim();
    if (!content || state.chat.busy) return;
    if (content.length > 1000) {
      toast("问题不能超过 1000 个字符。", "warning");
      return;
    }

    if (settings.appendUser !== false) {
      state.chat.messages.push({ role: "user", content: content, time: formatDateObject(new Date()) });
    }
    const pendingMessage = { role: "assistant", pending: true };
    state.chat.messages.push(pendingMessage);
    state.chat.busy = true;
    state.chat.runLoading = true;
    state.chat.runError = "";
    renderChat();
    scrollChatToBottom();

    const requestBody = {
      question: content,
      mode: state.chat.mode
    };
    if (state.chat.threadId) requestBody.thread_id = state.chat.threadId;

    try {
      const response = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify(requestBody),
        timeout: 180000
      });
      const index = state.chat.messages.indexOf(pendingMessage);
      if (index >= 0) state.chat.messages[index] = { role: "assistant", response: response, time: formatDateObject(new Date()) };
      state.chat.threadId = response.thread_id || state.chat.threadId;
      state.chat.lastResponse = response;
      state.chat.runLoading = false;
      state.chat.runError = "";
      renderChat();
      scrollChatToBottom();
      refreshStats();
    } catch (error) {
      const index = state.chat.messages.indexOf(pendingMessage);
      if (index >= 0) {
        state.chat.messages[index] = {
          role: "assistant", error: errorMessage(error, "问答失败"), question: content
        };
      }
      state.chat.runLoading = false;
      state.chat.runError = errorMessage(error, "本次问答失败");
      renderChat();
      scrollChatToBottom();
      toast(errorMessage(error, "问答请求失败"), "error", 7000);
    } finally {
      state.chat.busy = false;
      updateSendButton();
      renderRunPanel();
      elements.chatInput.focus({ preventScroll: true });
    }
  }

  function newConversation() {
    if (state.chat.busy) return;
    state.chat.threadId = null;
    state.chat.messages = [];
    state.chat.lastResponse = null;
    state.chat.runError = "";
    state.chat.runLoading = false;
    elements.chatInput.value = "";
    resizeChatInput();
    renderChat();
    elements.chatInput.focus({ preventScroll: true });
    toast("已新建本地会话；下一次问答将获取新的 thread_id。", "success", 3000);
  }

  /* ---------- Knowledge ---------- */

  function renderDocuments() {
    if (state.documentsLoading && !state.documents.length) {
      paint(elements.documentsBody, loadingBlock("正在读取文档与分块统计…"));
      return;
    }
    if (state.documentsError && !state.documents.length) {
      paint(elements.documentsBody, errorState(state.documentsError, "retry-documents"));
      return;
    }
    const documents = state.documents;
    elements.documentsCount.textContent = formatNumber(state.documentsTotal || documents.length) + " 篇";
    elements.documentsSubtitle.textContent = documents.length ? "当前返回 " + documents.length + " 篇，按接口顺序展示" : "当前知识库还没有文档";

    if (!documents.length) {
      paint(elements.documentsBody, emptyState("知识库还是空的", "上传 TXT、Markdown、PDF、DOCX 或 HTML，或重置演示数据恢复《员工手册》。", "book"));
      return;
    }

    const rows = documents.map(function (doc) {
      const title = doc.title || doc.source || doc.filename || ("文档 #" + display(doc.id, ""));
      const source = doc.source || doc.filename || "";
      return html`<tr><td><div class="doc-name-cell"><span class="doc-file-icon">${icon("file")}</span><span class="doc-name-text"><strong title="${display(title)}">${display(title, "未命名文档")}</strong><small title="${display(source)}">#${display(doc.id)}${source ? " · " + display(source) : ""}</small></span></div></td><td class="doc-count">${formatNumber(doc.chunks)}</td><td class="doc-count">${formatNumber(doc.parent_count)}</td><td class="doc-count">${formatNumber(doc.child_count)}</td><td class="doc-time">${formatDate(doc.created_at)}</td></tr>`;
    });
    paint(elements.documentsBody, html`<div class="doc-table-wrap"><table class="data-table"><thead><tr><th>文档</th><th>总分块</th><th>Parent</th><th>Child</th><th>入库时间</th></tr></thead><tbody>${rows}</tbody></table></div>`);
  }

  async function loadDocuments() {
    const sequence = ++state.documentsSeq;
    state.documentsLoading = true;
    state.documentsError = "";
    renderDocuments();
    setButtonLoading(elements.refreshDocuments, true, "刷新中");
    try {
      const data = await api("/api/documents", { timeout: 30000 });
      if (sequence !== state.documentsSeq) return;
      state.documents = asArray(data && data.items);
      state.documentsTotal = data && data.total !== undefined ? Number(data.total) : state.documents.length;
      state.documentsLoaded = true;
      state.documentsError = "";
    } catch (error) {
      if (sequence !== state.documentsSeq) return;
      state.documentsError = errorMessage(error, "文档列表读取失败");
      toast(state.documentsError, "error");
    } finally {
      if (sequence === state.documentsSeq) {
        state.documentsLoading = false;
        setButtonLoading(elements.refreshDocuments, false);
        renderDocuments();
      }
    }
  }

  const ALLOWED_EXTENSIONS = ["txt", "md", "pdf", "docx", "html"];
  const MAX_FILE_SIZE = 5 * 1024 * 1024;

  function validateSelectedFile(file) {
    if (!file) return "请先选择要上传的文件。";
    const extension = String(file.name || "").split(".").pop().toLowerCase();
    if (ALLOWED_EXTENSIONS.indexOf(extension) < 0) {
      return "不支持 ." + (extension || "未知") + " 类型，仅允许 txt / md / pdf / docx / html。";
    }
    if (file.size > MAX_FILE_SIZE) {
      return "文件大小为 " + formatBytes(file.size) + "，超过 5 MB 限制。";
    }
    if (file.size === 0) return "文件为空，请选择有内容的文档。";
    return "";
  }

  function showUploadError(message) {
    elements.uploadError.hidden = !message;
    elements.uploadError.textContent = message || "";
  }

  function syncUploadUI() {
    const file = state.selectedFile;
    elements.selectedFile.hidden = !file;
    elements.dropzone.hidden = Boolean(file);
    if (file) {
      elements.selectedFileName.textContent = file.name;
      elements.selectedFileName.title = file.name;
      elements.selectedFileSize.textContent = formatBytes(file.size) + " · 等待上传";
    }
    elements.uploadButton.disabled = state.uploading || !file;
    if (!state.uploading) {
      const label = $(".btn-label", elements.uploadButton);
      if (label) label.textContent = file ? "上传并入库" : "选择文件后上传";
    }
  }

  function chooseFile(file) {
    const validation = validateSelectedFile(file);
    if (validation) {
      state.selectedFile = null;
      elements.documentFile.value = "";
      syncUploadUI();
      showUploadError(validation);
      elements.dropzone.classList.add("is-invalid");
      window.setTimeout(function () { elements.dropzone.classList.remove("is-invalid"); }, 1600);
      toast(validation, "warning");
      return;
    }
    state.selectedFile = file;
    showUploadError("");
    syncUploadUI();
  }

  function clearSelectedFile(force) {
    if (state.uploading && !force) return;
    state.selectedFile = null;
    elements.documentFile.value = "";
    showUploadError("");
    syncUploadUI();
  }

  async function uploadFile(event) {
    event.preventDefault();
    if (state.uploading) return;
    const file = state.selectedFile || (elements.documentFile.files && elements.documentFile.files[0]);
    const validation = validateSelectedFile(file);
    if (validation) {
      showUploadError(validation);
      toast(validation, "warning");
      return;
    }
    state.selectedFile = file;
    state.uploading = true;
    showUploadError("");
    setButtonLoading(elements.uploadButton, true, "解析与入库中…");
    try {
      const formData = new FormData();
      formData.append("file", file, file.name);
      const result = await api("/api/documents/ingest", {
        method: "POST", body: formData, timeout: 180000
      });
      const duplicated = result && result.duplicated;
      const chunks = result && result.chunks;
      toast((result && result.filename) || file.name ? "《" + ((result && result.filename) || file.name) + "》" + (duplicated ? "已存在，去重处理完成" : "入库成功") + (chunks !== undefined ? "，生成 " + chunks + " 个分块。" : "。") : "文档入库完成。", "success", 5200);
      clearSelectedFile(true);
      await Promise.all([loadDocuments(), refreshStats()]);
      refreshHealth({ silent: true });
    } catch (error) {
      const message = errorMessage(error, "文档入库失败");
      showUploadError(message);
      toast(message, "error", 7000);
    } finally {
      state.uploading = false;
      setButtonLoading(elements.uploadButton, false);
      syncUploadUI();
    }
  }

  function resetRetrievalPanel() {
    state.retrieval = null;
    state.retrievalError = "";
    state.retrievalQuery = "";
    state.stage = "vector";
    elements.retrievalQuery.value = "";
    elements.retrievalQueryEcho.textContent = "query: —";
    $$("[data-stage-count]").forEach(function (badge) { badge.textContent = "—"; });
    updateStageTabs();
    renderRetrievalResults();
  }

  async function resetDemoData() {
    if (state.resetting) return;
    state.resetting = true;
    const cancelButton = $(".modal-actions .btn-secondary", elements.resetDialog);
    setButtonLoading(elements.confirmReset, true, "重置中…");
    if (cancelButton) cancelButton.disabled = true;
    try {
      const result = await api("/api/demo/reset", { method: "POST", timeout: 120000 });
      elements.resetDialog.close();
      toast("演示数据已重置" + (result && result.documents !== undefined ? "：" + result.documents + " 篇文档、" + result.chunks + " 个分块。" : "。"), "success");
      state.documentsLoaded = false;
      state.documents = [];
      state.documentsTotal = 0;
      state.stats = null;
      state.expandedLogs.clear();
      newConversationAfterReset();
      resetRetrievalPanel();
      await Promise.all([loadDocuments(), refreshStats()]);
      refreshHealth({ silent: true });
      if (state.view === "evaluation") refreshMonitor();
    } catch (error) {
      toast(errorMessage(error, "重置失败；请确认当前后端为 SQLite 演示库。"), "error", 7000);
    } finally {
      state.resetting = false;
      setButtonLoading(elements.confirmReset, false);
      if (cancelButton) cancelButton.disabled = false;
    }
  }

  function newConversationAfterReset() {
    state.chat.threadId = null;
    state.chat.messages = [];
    state.chat.lastResponse = null;
    state.chat.runError = "";
    state.chat.runLoading = false;
    renderChat();
  }

  const STAGE_CONFIG = {
    vector: { title: "向量召回", description: "按语义相似度查看 Child chunk 候选", score: "向量相似度" },
    keyword: { title: "BM25 关键词召回", description: "按词项匹配与 BM25 分数查看候选", score: "BM25 分数" },
    rrf: { title: "RRF 融合", description: "倒数排名融合，重点看原始排名与融合后的名次", score: "RRF 分数" },
    reranked: { title: "精排结果", description: "Query-Document 相关性重排后的 Child 候选", score: "精排分数" },
    parents: { title: "Parent 回溯", description: "由命中的 Child 回溯大上下文，child_ids 用于核对来源关系", score: "Parent 分数" }
  };

  function updateStageTabs() {
    $$(".stage-tab", elements.retrievalTabs).forEach(function (tab) {
      const active = tab.dataset.stage === state.stage;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    const config = STAGE_CONFIG[state.stage] || STAGE_CONFIG.vector;
    elements.retrievalStageTitle.textContent = state.retrieval ? config.title : "等待检索";
    elements.retrievalStageDescription.textContent = state.retrieval ? config.description : "运行查询后查看该阶段结果";
  }

  function renderRetrievalResults() {
    updateStageTabs();
    elements.retrievalQueryEcho.textContent = "query: " + (state.retrievalQuery || "—");
    if (state.retrievalLoading) {
      paint(elements.retrievalResults, loadingBlock("正在执行双路召回、融合、精排与 Parent 回溯…"));
      return;
    }
    if (state.retrievalError) {
      paint(elements.retrievalResults, errorState(state.retrievalError, "retry-retrieval", true));
      return;
    }
    if (!state.retrieval) {
      paint(elements.retrievalResults, emptyState("检索证据将在这里展开", "可依次切换五个阶段，核对每个 chunk 的排名、分数与 Parent 的 child_ids。", "route", true));
      return;
    }

    const config = STAGE_CONFIG[state.stage];
    const items = asArray(state.retrieval[state.stage]);
    $$("[data-stage-count]").forEach(function (badge) {
      const stage = badge.dataset.stageCount;
      badge.textContent = asArray(state.retrieval[stage]).length;
    });

    if (!items.length) {
      paint(elements.retrievalResults, emptyState("该阶段没有返回结果", "可更换问法、增大 Top K，或检查文档是否已经成功入库。", "search", true));
      return;
    }

    const rows = items.map(function (item, index) {
      const hit = asObject(item);
      const rank = hit.rank !== undefined && hit.rank !== null ? hit.rank : index + 1;
      const isParent = state.stage === "parents";
      const childIds = asArray(maybeParsed(hit.child_ids));
      return html`<article class="hit-row"><span class="rank-badge">#${display(rank)}</span><div class="hit-main"><div class="hit-meta"><strong>${isParent ? "parent" : "child"} ${display(hit.chunk_id)}</strong><span class="hit-doc">doc ${display(hit.document_id)}</span>${isParent && childIds.length ? html`<span class="hit-doc">${childIds.length} children</span>` : ""}</div><p class="hit-content">${display(hit.content, "无正文")}</p>${isParent ? html`<div class="child-ids" title="${childIds.join(", ")}">child_ids: ${childIds.length ? childIds.join(", ") : "—"}</div>` : ""}</div><div class="hit-side"><span class="score-value">${formatScore(hit.score)}</span><span class="score-label">${config.score}</span></div></article>`;
    });
    paint(elements.retrievalResults, html`<div class="hit-list">${rows}</div>`);
  }

  async function runRetrieval(query, topK) {
    const content = String(query || "").trim();
    if (!content || state.retrievalLoading) return;
    state.retrievalQuery = content;
    state.retrievalTopK = Number(topK) || 10;
    state.retrievalLoading = true;
    state.retrievalError = "";
    elements.retrievalQuery.value = content;
    renderRetrievalResults();
    setButtonLoading(elements.retrievalButton, true, "检索中");
    try {
      const result = await api("/api/retrieval/debug", {
        method: "POST",
        body: JSON.stringify({ query: content, top_k: state.retrievalTopK }),
        timeout: 120000
      });
      state.retrieval = result || {};
      if (result && result.query) state.retrievalQuery = result.query;
      state.retrievalError = "";
    } catch (error) {
      state.retrieval = null;
      state.retrievalError = errorMessage(error, "检索调试失败");
      $$("[data-stage-count]").forEach(function (badge) { badge.textContent = "—"; });
      toast(state.retrievalError, "error");
    } finally {
      state.retrievalLoading = false;
      setButtonLoading(elements.retrievalButton, false);
      renderRetrievalResults();
    }
  }

  /* ---------- Evaluation ---------- */

  function setEvalLimit(limit) {
    elements.evalLimit.value = String(limit);
    $$("[data-eval-limit]").forEach(function (button) {
      button.classList.toggle("is-active", Number(button.dataset.evalLimit) === Number(limit));
    });
  }

  function historyMetricEntries(metrics) {
    const excluded = /source|file|path|scope|description|note|method|来源|文件|口径/i;
    return Object.entries(asObject(metrics)).filter(function (entry) {
      const key = entry[0];
      const value = entry[1];
      if (excluded.test(key)) return false;
      if (value === null || value === undefined || typeof value === "object") return false;
      if (typeof value === "number" || typeof value === "boolean") return true;
      return typeof value === "string" && /recall|mrr|accuracy|latency|token|样本|率|延迟|token/i.test(key);
    });
  }

  const METRIC_LABELS = {
    "Recall@1": "Recall@1", "Recall@3": "Recall@3", "MRR": "MRR",
    "可答样本数": "可答样本数", "总样本数": "总样本数",
    "答案准确率": "答案准确率", "拒答正确率": "拒答正确率", "幻觉率": "幻觉率",
    "平均延迟ms": "平均延迟 (ms)", "P95延迟ms": "P95 延迟 (ms)",
    "平均输入token": "平均输入 Token", "平均输出token": "平均输出 Token",
    "recall_at_1": "Recall@1", "recall_at_3": "Recall@3", "mrr": "MRR",
    "answerable": "可答样本", "total": "总样本", "avg_latency_ms": "平均延迟 (ms)"
  };
  const METRIC_ORDER = [
    "Recall@1", "recall_at_1", "Recall@3", "recall_at_3", "MRR", "mrr",
    "答案准确率", "拒答正确率", "幻觉率", "平均延迟ms", "P95延迟ms",
    "平均输入token", "平均输出token", "可答样本数", "总样本数", "answerable", "total"
  ];

  function metricLabel(key) { return METRIC_LABELS[key] || key; }
  function metricOrder(a, b) {
    const ai = METRIC_ORDER.indexOf(a[0]);
    const bi = METRIC_ORDER.indexOf(b[0]);
    return (ai < 0 ? 999 : ai) - (bi < 0 ? 999 : bi);
  }

  function metricGrid(metrics, extraClass) {
    const entries = historyMetricEntries(metrics).sort(metricOrder);
    if (!entries.length) return "";
    return html`<div class="history-metrics ${extraClass || ""}">${entries.map(function (entry) {
      return html`<div class="history-metric"><span title="${display(entry[0])}">${metricLabel(entry[0])}</span><strong title="${display(entry[1])}">${display(entry[1])}</strong></div>`;
    })}</div>`;
  }

  function sourceFileOf(data, fallback, history, kind) {
    const nested = asObject(data && data.data);
    const sourceMap = asObject(history && (history.sources || history.source_files || history.source_paths));
    const source = sourceMap[kind] || sourceMap[kind + "_file"] ||
      (history && history[kind + "_source"]) ||
      (data && (data.source_file || data.source || data.file || data.path || data["来源文件"])) ||
      nested.source_file || nested.source || nested.file || nested.path || nested["来源文件"];
    return display(source, fallback);
  }

  function renderHistory() {
    if (state.historyLoading) {
      const loading = loadingBlock("正在读取 eval 目录中的历史结果…");
      paint(elements.historyRetrievalBody, loading);
      paint(elements.historyE2EBody, loading);
      return;
    }
    if (state.historyError && !state.history) {
      const error = errorState(state.historyError, "retry-history", true);
      paint(elements.historyRetrievalBody, error);
      paint(elements.historyE2EBody, error);
      return;
    }
    const history = state.history || {};
    const retrievalRaw = asObject(history.retrieval);
    const e2eRaw = asObject(history.end_to_end);
    const retrievalNested = asObject(retrievalRaw.data);
    const e2eNested = asObject(e2eRaw.data);
    const retrieval = Object.keys(retrievalNested).length ? retrievalNested : retrievalRaw;
    const e2e = Object.keys(e2eNested).length ? e2eNested : e2eRaw;

    const retrievalMetrics = retrieval.metrics || retrieval["检索指标"] || retrieval["历史指标"] || retrieval;
    const retrievalSource = sourceFileOf(retrievalRaw, "eval/eval_retrieval_result.json", history, "retrieval");
    paint(elements.historyRetrievalBody, html`${metricGrid(retrievalMetrics)}<div class="history-source">${icon("file")}<span>来源文件：<code>${retrievalSource}</code><br>历史 41 条可答检索样本；指标未经本次运行重算。</span></div><details class="raw-disclosure history-raw"><summary>${icon("file")}查看原始 JSON<svg class="icon chevron"><use href="#i-chevron"></use></svg></summary><div class="trace-body"><pre class="trace-args">${prettyJSON(retrievalRaw)}</pre></div></details>`);

    const e2eMetrics = e2e["端到端指标"] || e2e.metrics || e2e["历史指标"] || e2e;
    const subset = e2e["检索指标"] || e2e.retrieval_metrics || e2e.retrieval;
    const subsetEntries = historyMetricEntries(subset || {});
    const e2eSource = sourceFileOf(e2eRaw, "eval/eval_result.json", history, "end_to_end");
    const e2eTotal = display(e2eMetrics["总样本数"], "—");
    const e2eAnswerable = display(e2eMetrics["可答样本数"], "—");
    const e2eUnanswerable = display(e2eMetrics["不可答样本数"], "—");
    const hardEntries = historyMetricEntries(e2eMetrics["困难子集指标"] || {});
    const hardBlock = hardEntries.length ? html`<div class="subset-box"><div class="subset-title">困难子集（多跳/计算/近似陷阱）</div><div class="subset-grid">${hardEntries.sort(metricOrder).map(function (entry) { return html`<span>${metricLabel(entry[0])}<strong>${display(entry[1])}</strong></span>`; })}</div><p>困难子集样本量小、置信区间更宽；按数据集 difficulty="hard" 自动统计。</p></div>` : "";
    const ablationEntries = historyMetricEntries(e2e["对照消融"] || {});
    const ablationBlock = ablationEntries.length ? html`<div class="subset-box"><div class="subset-title">对照消融（去掉拒答约束 · 同一批不可答题）</div><div class="subset-grid">${ablationEntries.sort(metricOrder).map(function (entry) { return html`<span>${metricLabel(entry[0])}<strong>${display(entry[1])}</strong></span>`; })}</div><p>仅把系统提示换成「可结合常识尽量回答」，用于验证幻觉指标能检出硬答；不代表线上配置。</p></div>` : "";
    paint(elements.historyE2EBody, html`${metricGrid(e2eMetrics, "e2e-metrics")}${hardBlock}${ablationBlock}${subsetEntries.length ? html`<div class="subset-box"><div class="subset-title">同一结果文件内的“检索指标”子集</div><div class="subset-grid">${subsetEntries.sort(metricOrder).map(function (entry) { return html`<span>${metricLabel(entry[0])}<strong>${display(entry[1])}</strong></span>`; })}</div><p>这是 ${e2eTotal} 条端到端评估中 ${e2eAnswerable} 条可答样本的检索子集，不是上方 41 条历史检索集。</p></div>` : ""}<div class="history-source">${icon("file")}<span>来源文件：<code>${e2eSource}</code><br>${e2eTotal} 条端到端样本（${e2eAnswerable} 条可答、${e2eUnanswerable} 条不可答），离线标注，不代表线上准确率。</span></div><details class="raw-disclosure history-raw"><summary>${icon("file")}查看原始 JSON<svg class="icon chevron"><use href="#i-chevron"></use></svg></summary><div class="trace-body"><pre class="trace-args">${prettyJSON(e2eRaw)}</pre></div></details>`);
  }

  async function loadHistory() {
    state.historyLoading = true;
    state.historyError = "";
    renderHistory();
    try {
      state.history = await api("/api/eval/historical", { timeout: 30000 });
    } catch (error) {
      state.historyError = errorMessage(error, "历史评估结果读取失败");
      toast(state.historyError, "error");
    } finally {
      state.historyLoading = false;
      renderHistory();
    }
  }

  function renderEvalMetrics(result) {
    if (!result) {
      elements.evalRecall1.textContent = "—";
      elements.evalRecall3.textContent = "—";
      elements.evalMrr.textContent = "—";
      elements.evalLatency.textContent = "—";
      elements.evalSampleNote.textContent = "等待运行样本";
      return;
    }
    elements.evalRecall1.textContent = display(result.recall_at_1);
    elements.evalRecall3.textContent = display(result.recall_at_3);
    elements.evalMrr.textContent = display(result.mrr);
    elements.evalLatency.textContent = formatMs(result.avg_latency_ms);
    const total = display(result.total, "—");
    const answerable = display(result.answerable, "—");
    elements.evalSampleNote.textContent = "可答 " + answerable + " / 总样本 " + total;
  }

  function renderEvalResults() {
    const result = state.evalResult;
    if (state.evalLoading && !result) {
      paint(elements.evalResults, loadingBlock("正在逐条检索并计算 Recall / MRR…"));
      return;
    }
    if (!result) {
      paint(elements.evalResults, emptyState("还没有本次运行结果", "建议先运行 10 条快速检查，或用 41 条独立检索集测当前环境；“历史参考”单独展示原环境结果，不承诺复现。", "chart", true));
      return;
    }
    const items = asArray(result.items);
    const rows = items.map(function (item, index) {
      const row = asObject(item);
      const retrieved = asArray(row.retrieved);
      const hit = row.hit;
      const hitText = hit === true ? "命中" : hit === false ? "未命中" : "未知";
      const hitClass = hit === true ? "yes" : hit === false ? "no" : "";
      const terms = asArray(row.expected_terms);
      return html`<tr><td class="eval-question">${display(row.question, "问题 " + (index + 1))}</td><td><span class="hit-status ${hitClass}">${hit === true ? icon("check") : hit === false ? icon("x") : ""}${hitText}</span></td><td><span class="rank-pill ${row.rank === 1 ? "top" : ""}">${row.rank === null || row.rank === undefined ? "—" : "#" + display(row.rank)}</span></td><td class="expected-terms" title="${terms.join("、")}">${terms.length ? terms.join("、") : display(row.expected_terms, "—")}</td><td><div class="eval-retrieved">${retrieved.length ? retrieved.slice(0, 3).map(function (hitItem, hitIndex) {
        const evidence = asObject(hitItem);
        return html`<div><span>#${hitIndex + 1} · ${display(evidence.chunk_id)} · ${formatScore(evidence.score)}</span><p>${display(evidence.content, "")}</p></div>`;
      }) : "—"}${retrieved.length > 3 ? html`<small>仅展示前 3 条，共 ${retrieved.length} 条候选</small>` : ""}</div></td></tr>`;
    });

    paint(elements.evalResults, html`<div class="eval-result-summary"><div><strong>本次逐条结果 · ${items.length} 条</strong><span>Hit 与 rank 均使用接口返回值，前端不重算排名。</span></div><span>total ${display(result.total)} · answerable ${display(result.answerable)}</span></div>${items.length ? html`<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>问题</th><th>是否命中</th><th>首个命中排名</th><th>期望词</th><th>Top 检索证据</th></tr></thead><tbody>${rows}</tbody></table></div>` : emptyState("本次没有返回逐条样本", "请检查评测数据集或样本数设置。", "search", true)}`);

    const scope = result.scope ? display(result.scope) : "仅统计可答检索样本";
    paint(elements.evalScope, html`${icon("info")}<span><strong>本次 scope：</strong>${scope}。仅衡量检索召回与排名，不包含答案准确率、拒答率或幻觉率。</span>`);
  }

  async function runEvaluation(event) {
    event.preventDefault();
    if (state.evalLoading) return;
    const limit = Number(elements.evalLimit.value);
    if (!Number.isInteger(limit) || limit < 1 || limit > 41) {
      toast("样本数需为 1–41 的整数。", "warning");
      elements.evalLimit.focus();
      return;
    }
    state.evalLoading = true;
    elements.evalProgress.hidden = false;
    elements.evalProgressText.textContent = "正在对前 " + limit + " 条可答问题执行检索…";
    setButtonLoading(elements.runEvalButton, true, "评测运行中");
    renderEvalResults();
    try {
      const result = await api("/api/eval/retrieval", {
        method: "POST", body: JSON.stringify({ limit: limit }), timeout: 300000
      });
      state.evalResult = result || {};
      renderEvalMetrics(state.evalResult);
      renderEvalResults();
      toast("检索评测完成：Recall@1 " + display(state.evalResult.recall_at_1) + "，MRR " + display(state.evalResult.mrr) + "。", "success", 5000);
    } catch (error) {
      toast(errorMessage(error, "检索评测失败"), "error", 7000);
      if (!state.evalResult) {
        paint(elements.evalResults, errorState(errorMessage(error, "评测失败"), "retry-eval", true));
      }
    } finally {
      state.evalLoading = false;
      elements.evalProgress.hidden = true;
      setButtonLoading(elements.runEvalButton, false);
      renderEvalResults();
    }
  }

  /* ---------- Monitor ---------- */

  function renderMonitorOverview() {
    const overview = state.monitor;
    if (state.monitorLoading && !overview) {
      paint(elements.monitorOverview, loadingBlock("正在汇总延迟分位、Token 与引擎分布…"));
      return;
    }
    if (!overview) {
      paint(elements.monitorOverview, errorState(state.monitorError || "监控概览暂不可用", "retry-monitor", true));
      return;
    }
    const latency = asObject(overview.latency);
    const engineCounts = asObject(overview.engine_counts);
    const engineEntries = Object.entries(engineCounts);
    const engineTotal = engineEntries.reduce(function (sum, entry) { return sum + (Number(entry[1]) || 0); }, 0);

    paint(elements.monitorOverview, html`<div class="monitor-summary"><div class="monitor-total"><span class="monitor-total-icon">${icon("activity")}</span><div><strong>${formatNumber(overview.queries)}</strong><span>累计问答 · ${formatNumber(overview.documents)} 文档 / ${formatNumber(overview.chunks)} 分块</span></div></div><div class="monitor-stat"><span>平均延迟</span><strong>${formatMs(latency.avg)}</strong><small>${display(latency.count, 0)} 个延迟样本</small></div><div class="monitor-stat"><span>P95 延迟</span><strong>${formatMs(latency.p95)}</strong><small>P50 ${formatMs(latency.p50)}</small></div><div class="monitor-stat"><span>最大延迟</span><strong>${formatMs(latency.max)}</strong><small>Max · 非 P99</small></div><div class="monitor-stat"><span>近 100 条 Token</span><strong>${formatNumber(overview.total_tokens)}</strong><small>输入 ${formatNumber(overview.prompt_tokens)} / 输出 ${formatNumber(overview.completion_tokens)}</small></div></div><div class="monitor-bottom"><div class="latency-distribution"><span>延迟分布<strong>P50 ${formatMs(latency.p50)}</strong></span><span><strong>P95 ${formatMs(latency.p95)}</strong></span><span><strong>MAX ${formatMs(latency.max)}</strong></span><span>后端 <strong>${display(overview.backend)}</strong></span><span>Embedding <strong title="${display(overview.embedding_provider)}">${embeddingLabel(overview.embedding_provider)}</strong></span></div><div class="engine-distribution"><span>引擎分布</span>${engineEntries.length ? engineEntries.map(function (entry) {
      const percent = engineTotal ? Math.max(4, Math.round((Number(entry[1]) || 0) / engineTotal * 100)) : 0;
      const kind = entry[0] === "local_demo" ? "demo" : "";
      return html`<span class="engine-legend">${engineLabel(entry[0])} ${formatNumber(entry[1])}</span><span class="engine-bar" title="${engineLabel(entry[0])}：${entry[1]}"><i class="${kind}" style="width:${percent}%"></i></span>`;
    }) : html`<span class="engine-legend">暂无调用</span>`}</div></div>`);
  }

  function renderLogs() {
    const logs = state.logs;
    elements.logsCount.textContent = logs.length + " 条";
    if (!logs.length && state.logsError) {
      paint(elements.monitorLogs, errorState(state.logsError, "retry-logs", true));
      return;
    }
    if (!logs.length) {
      paint(elements.monitorLogs, emptyState("暂无问答日志", "在对话工作台完成一次提问后，这里会显示延迟、Token、Agent、trace 与 sources。", "activity", true));
      return;
    }

    const rows = logs.map(function (log, index) {
      const item = asObject(log);
      const key = item.id !== undefined && item.id !== null ? String(item.id) : "index-" + index;
      const expanded = state.expandedLogs.has(key);
      const trace = maybeParsed(item.trace);
      const sources = maybeParsed(item.sources);
      const engine = item.engine || "unknown";
      return html`<tr><td class="doc-time">${formatDate(item.created_at)}</td><td class="log-question"><strong title="${display(item.question)}">${display(item.question, "—")}</strong><small title="${display(item.thread_id)}">${item.id !== undefined ? "#" + display(item.id) + " · " : ""}${display(item.thread_id, "no thread")}${item.trace_id ? " · trace " + display(item.trace_id) : ""}</small></td><td><p class="log-answer" title="${display(item.answer)}">${display(item.answer, "—")}</p></td><td><span class="engine-pill ${engine}">${engineLabel(engine)}</span></td><td class="log-latency">${formatMs(item.latency_ms)}</td><td class="log-tokens" title="输入 / 输出 Token">${display(item.prompt_tokens, 0)} / ${display(item.completion_tokens, 0)}</td><td>${display(item.agent || item.mode, "—")}</td><td><button class="text-button" type="button" data-log-toggle="${key}" data-log-index="${index}" aria-expanded="${expanded ? "true" : "false"}">${expanded ? "收起" : "轨迹"}</button></td></tr><tr class="log-detail-row" ${expanded ? "" : "hidden"}><td colspan="8"><div class="log-detail-inner"><div class="log-detail-grid"><section class="log-detail-section"><h4>结构化执行轨迹</h4>${traceTemplate(trace)}</section><section class="log-detail-section"><h4>引用来源 sources</h4><pre>${prettyJSON(sources)}</pre></section></div><details class="raw-disclosure"><summary>${icon("file")}完整日志 JSON<svg class="icon chevron"><use href="#i-chevron"></use></svg></summary><div class="trace-body"><pre class="trace-args">${prettyJSON(item)}</pre></div></details></div></td></tr>`;
    });

    paint(elements.monitorLogs, html`<div class="logs-body"><div class="logs-table-wrap"><table class="data-table logs-table"><thead><tr><th>时间</th><th>问题 / Thread</th><th>答案摘要</th><th>引擎</th><th>延迟</th><th>Token 入 / 出</th><th>Agent</th><th>详情</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
  }

  async function refreshMonitor() {
    if (state.monitorLoading) return;
    const sequence = ++state.monitorSeq;
    state.monitorLoading = true;
    state.monitorError = "";
    renderMonitorOverview();
    setButtonLoading(elements.refreshMonitor, true, "刷新中");

    const overviewPromise = api("/api/monitor/overview", { timeout: 30000 });
    const logsPromise = api("/api/monitor/logs?limit=20", { timeout: 30000 });
    const results = await Promise.allSettled([overviewPromise, logsPromise]);
    if (sequence !== state.monitorSeq) return;

    if (results[0].status === "fulfilled") {
      state.monitor = results[0].value || {};
      state.monitorError = "";
    } else {
      state.monitorError = errorMessage(results[0].reason, "监控概览读取失败");
    }

    if (results[1].status === "fulfilled") {
      const data = results[1].value;
      state.logs = asArray(data && data.items);
      if (!state.logs.length && state.monitor) state.logs = asArray(state.monitor.recent);
      state.logsError = "";
    } else {
      state.logsError = errorMessage(results[1].reason, "最近日志读取失败");
      if (!state.logs.length && state.monitor && asArray(state.monitor.recent).length) {
        state.logs = asArray(state.monitor.recent);
        state.logsError = "";
      }
    }

    if (!state.logs.length && state.monitor) state.logs = asArray(state.monitor.recent);
    state.monitorLoading = false;
    elements.monitorUpdated.textContent = "更新于 " + formatDateObject(new Date());
    setButtonLoading(elements.refreshMonitor, false);
    renderMonitorOverview();
    renderLogs();
    if (results.some(function (result) { return result.status === "rejected"; })) {
      const rejected = results.find(function (result) { return result.status === "rejected"; });
      toast(errorMessage(rejected.reason, "部分监控数据读取失败"), "warning");
    }
  }

  /* ---------- Event wiring ---------- */

  document.addEventListener("click", function (event) {
    const viewButton = event.target.closest("[data-view]");
    if (viewButton) {
      switchView(viewButton.dataset.view);
      return;
    }
    const goButton = event.target.closest("[data-go-view]");
    if (goButton) {
      switchView(goButton.dataset.goView);
      return;
    }
    const modeButton = event.target.closest("[data-mode]");
    if (modeButton && !state.chat.busy) {
      state.chat.mode = modeButton.dataset.mode === "multi" ? "multi" : "single";
      $$(".mode-button").forEach(function (button) {
        const active = button.dataset.mode === state.chat.mode;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", active ? "true" : "false");
      });
      return;
    }
    const questionButton = event.target.closest("[data-question]");
    if (questionButton) {
      sendQuestion(questionButton.dataset.question);
      return;
    }
    const retryButton = event.target.closest("[data-retry-question]");
    if (retryButton) {
      const question = retryButton.dataset.retryQuestion;
      const index = state.chat.messages.findIndex(function (message) {
        return message.error && message.question === question;
      });
      if (index >= 0) state.chat.messages.splice(index, 1);
      sendQuestion(question, { appendUser: false });
      return;
    }
    const runTarget = event.target.closest("[data-run-target]");
    if (runTarget) {
      const messages = $$(".message.assistant", elements.messageList);
      const last = messages[messages.length - 1];
      if (!last) return;
      const selector = runTarget.dataset.runTarget === "trace" ? "[data-trace-details]" : "[data-evidence-details]";
      const details = $(selector, last);
      if (details) {
        details.open = true;
        details.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      return;
    }
    const retrievalExample = event.target.closest("[data-retrieval-query]");
    if (retrievalExample) {
      runRetrieval(retrievalExample.dataset.retrievalQuery, elements.retrievalTopK.value);
      return;
    }
    const stageButton = event.target.closest("[data-stage]");
    if (stageButton) {
      state.stage = stageButton.dataset.stage;
      renderRetrievalResults();
      return;
    }
    const evalLimitButton = event.target.closest("[data-eval-limit]");
    if (evalLimitButton) {
      setEvalLimit(evalLimitButton.dataset.evalLimit);
      return;
    }
    const logToggle = event.target.closest("[data-log-toggle]");
    if (logToggle) {
      const key = logToggle.dataset.logToggle;
      if (state.expandedLogs.has(key)) state.expandedLogs.delete(key);
      else state.expandedLogs.add(key);
      renderLogs();
      return;
    }
    const action = event.target.closest("[data-action]");
    if (action) {
      const name = action.dataset.action;
      if (name === "retry-documents") loadDocuments();
      else if (name === "retry-history") loadHistory();
      else if (name === "retry-monitor" || name === "retry-logs") refreshMonitor();
      else if (name === "retry-retrieval") runRetrieval(state.retrievalQuery || elements.retrievalQuery.value, state.retrievalTopK);
      else if (name === "retry-eval") runEvaluation(new Event("submit"), null);
    }
  });

  elements.chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    const question = elements.chatInput.value.trim();
    if (!question) {
      toast("请输入问题后再发送。", "warning", 2500);
      return;
    }
    elements.chatInput.value = "";
    resizeChatInput();
    sendQuestion(question);
  });

  elements.chatInput.addEventListener("input", function () {
    updateSendButton();
    resizeChatInput();
  });
  elements.chatInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!elements.sendButton.disabled) elements.chatForm.requestSubmit();
    }
  });
  elements.newChatButton.addEventListener("click", newConversation);

  elements.refreshDocuments.addEventListener("click", loadDocuments);
  elements.documentFile.addEventListener("change", function () {
    chooseFile(elements.documentFile.files && elements.documentFile.files[0]);
  });
  elements.clearFile.addEventListener("click", function () { clearSelectedFile(); });
  elements.uploadForm.addEventListener("submit", uploadFile);

  ["dragenter", "dragover"].forEach(function (type) {
    elements.dropzone.addEventListener(type, function (event) {
      event.preventDefault();
      event.stopPropagation();
      if (!state.uploading) elements.dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach(function (type) {
    elements.dropzone.addEventListener(type, function (event) {
      event.preventDefault();
      event.stopPropagation();
      elements.dropzone.classList.remove("is-dragging");
    });
  });
  elements.dropzone.addEventListener("drop", function (event) {
    if (state.uploading) return;
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length > 1) toast("一次只上传一个文件，已选择第一个文件。", "warning");
    chooseFile(files && files[0]);
  });

  elements.resetDemoButton.addEventListener("click", function () {
    if (state.resetting) return;
    if (state.chat.busy || state.uploading || state.evalLoading) {
      toast("请等待当前问答、上传或评测结束后再重置演示数据。", "warning");
      return;
    }
    if (typeof elements.resetDialog.showModal === "function") elements.resetDialog.showModal();
    else if (window.confirm("确定重置 SQLite 演示数据吗？此操作不影响 PostgreSQL。")) resetDemoData();
  });
  elements.confirmReset.addEventListener("click", resetDemoData);
  elements.resetDialog.addEventListener("cancel", function (event) {
    if (state.resetting) event.preventDefault();
  });

  if (elements.authButton) {
    elements.authButton.addEventListener("click", function () {
      openAuthDialog();
    });
  }
  if (elements.saveApiKeyButton) elements.saveApiKeyButton.addEventListener("click", saveApiKey);
  if (elements.clearApiKeyButton) elements.clearApiKeyButton.addEventListener("click", clearApiKey);
  if (elements.apiKeyInput) {
    elements.apiKeyInput.addEventListener("keydown", function (event) {
      if (event.key === "Enter") {
        event.preventDefault();
        saveApiKey();
      }
    });
  }
  if (elements.authDialog) {
    elements.authDialog.addEventListener("close", function () {
      if (elements.apiKeyInput) elements.apiKeyInput.value = "";
    });
  }

  elements.retrievalForm.addEventListener("submit", function (event) {
    event.preventDefault();
    runRetrieval(elements.retrievalQuery.value, elements.retrievalTopK.value);
  });

  elements.evalForm.addEventListener("submit", runEvaluation);
  elements.evalLimit.addEventListener("input", function () {
    $$("[data-eval-limit]").forEach(function (button) {
      button.classList.toggle("is-active", button.dataset.evalLimit === elements.evalLimit.value);
    });
  });
  elements.refreshMonitor.addEventListener("click", refreshMonitor);

  window.addEventListener("hashchange", function () {
    const view = window.location.hash.replace(/^#/, "");
    if (view && VIEW_TITLES[view] && view !== state.view) switchView(view, false);
  });

  // Initial paint and lightweight health polling.
  syncUploadUI();
  renderChat();
  renderStats();
  updateStageTabs();
  renderRetrievalResults();
  renderEvalMetrics(null);
  renderEvalResults();
  setEvalLimit(10);
  const initialView = window.location.hash.replace(/^#/, "");
  switchView(VIEW_TITLES[initialView] ? initialView : "chat", false);
  loadAuthMe();
  refreshHealth();
  refreshStats();
  window.setInterval(function () {
    if (document.visibilityState === "visible") refreshHealth({ silent: true });
  }, 30000);
})();
