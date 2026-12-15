(() => {
  "use strict";

  const PRESETS = [
    {
      id: "fibonacci",
      label: "Fibonacci",
      sftPrompt: "Write a Python function fibonacci(n) that returns the nth Fibonacci number (fib(0)=0, fib(1)=1).",
      rawPrompt: 'def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number (fib(0)=0, fib(1)=1)."""\n',
    },
    {
      id: "binary_search",
      label: "Binary Search",
      sftPrompt: "Write a Python function binary_search(nums, target) that returns the index of target in a sorted list nums, or -1 if not found.",
      rawPrompt: 'def binary_search(nums: list[int], target: int) -> int:\n    """Return index of target in sorted nums, or -1."""\n',
    },
    {
      id: "valid_parens",
      label: "Valid Parentheses",
      sftPrompt: "Write a Python function valid_parens(s) that checks whether brackets (), [], and {} in string s are balanced.",
      rawPrompt: 'def valid_parens(s: str) -> bool:\n    """Return True if brackets (), [], {} in s are balanced."""\n',
    },
    {
      id: "merge_intervals",
      label: "Merge Intervals",
      sftPrompt: "Write a Python function merge_intervals(intervals) that merges all overlapping [start, end] intervals and returns them sorted.",
      rawPrompt: 'def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    """Merge overlapping [start, end] intervals."""\n',
    },
    {
      id: "stack_class",
      label: "Stack Class",
      sftPrompt: "Write a Python Stack class supporting push(item), pop(), peek(), is_empty(), and size() methods.",
      rawPrompt: 'class Stack:\n    """Simple LIFO stack implementation."""\n\n    def __init__(self) -> None:\n',
    },
  ];

  const DEFAULTS = {
    mode: "sft",
    temperature: 0.2,
    topK: 50,
    maxNewTokens: 160,
    topP: 0.95,
  };

  const state = {
    mode: DEFAULTS.mode,
    activePresetId: PRESETS[0].id,
    modelLoaded: false,
    healthStatus: "loading",
    isStreaming: false,
    abortController: null,
    generatedText: "",
    fullText: "",
    showFull: false,
    healthTimerId: null,
    infoLoaded: false,
  };

  // DOM References
  const el = {
    healthPill: document.getElementById("health-pill"),
    healthLabel: document.getElementById("health-label"),
    healthMeta: document.getElementById("health-meta"),
    healthBanner: document.getElementById("health-banner"),
    healthBannerTitle: document.getElementById("health-banner-title"),
    healthBannerDetail: document.getElementById("health-banner-detail"),
    retryHealthBtn: document.getElementById("retry-health-btn"),

    toggleCardBtn: document.getElementById("toggle-card-btn"),
    closeDrawerBtn: document.getElementById("close-drawer-btn"),
    drawerBackdrop: document.getElementById("drawer-backdrop"),
    drawer: document.getElementById("model-card-drawer"),

    modeSftBtn: document.getElementById("mode-sft"),
    modeRawBtn: document.getElementById("mode-raw"),
    modeHint: document.getElementById("mode-hint"),

    presetsList: document.getElementById("presets-list"),
    promptInput: document.getElementById("prompt-input"),
    promptCharCount: document.getElementById("prompt-char-count"),
    clearPromptBtn: document.getElementById("clear-prompt-btn"),

    tempSlider: document.getElementById("temp-slider"),
    tempValue: document.getElementById("temp-value"),
    topkSlider: document.getElementById("topk-slider"),
    topkValue: document.getElementById("topk-value"),
    tokensSlider: document.getElementById("tokens-slider"),
    tokensValue: document.getElementById("tokens-value"),

    generateBtn: document.getElementById("generate-btn"),
    stopBtn: document.getElementById("stop-btn"),
    resetParamsBtn: document.getElementById("reset-params-btn"),

    streamStateBadge: document.getElementById("stream-state-badge"),
    astBadge: document.getElementById("ast-badge"),
    toggleRawViewBtn: document.getElementById("toggle-raw-view-btn"),
    copyBtn: document.getElementById("copy-btn"),
    copyLabel: document.getElementById("copy-label"),

    teleTokps: document.getElementById("tele-tokps"),
    teleTtft: document.getElementById("tele-ttft"),
    teleLatency: document.getElementById("tele-latency"),
    teleTokens: document.getElementById("tele-tokens"),
    teleStop: document.getElementById("tele-stop"),

    astErrorBox: document.getElementById("ast-error-box"),
    genErrorBox: document.getElementById("gen-error-box"),

    outputScroll: document.getElementById("output-scroll"),
    outputEmpty: document.getElementById("output-empty"),
    outputCode: document.getElementById("output-code"),
    outputCodeInner: document.getElementById("output-code-inner"),
    streamCursor: document.getElementById("stream-cursor"),
  };

  // ---------- HTML Escaping & Single-Pass Python Syntax Highlighter ----------

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const PY_KEYWORDS = new Set([
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield", "match", "case",
  ]);

  const PY_BUILTINS = new Set([
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
    "int", "isinstance", "len", "list", "map", "max", "min", "print",
    "range", "reversed", "set", "sorted", "str", "sum", "tuple", "type", "zip",
  ]);

  // Single-pass tokenizer avoids corrupting injected <span> HTML tags.
  const TOKEN_REGEX = new RegExp(
    [
      /(<\|[a-z_]+\|>)/.source, // group 1: special chat tokens
      /(```[a-zA-Z0-9_-]*|```)/.source, // group 2: markdown code fences
      /(#[^\n]*)/.source, // group 3: comments
      /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/.source, // group 4: strings
      /\b(def|class)(\s+)([A-Za-z_][A-Za-z0-9_]*)/.source, // group 5,6,7: def/class + name
      /\b([A-Za-z_][A-Za-z0-9_]*)\b/.source, // group 8: identifiers / keywords
      /\b(\d+(?:\.\d+)?)\b/.source, // group 9: numbers
    ].join("|"),
    "g"
  );

  function highlightPython(source) {
    if (!source) return "";
    let out = "";
    let lastIndex = 0;
    TOKEN_REGEX.lastIndex = 0;

    let match;
    while ((match = TOKEN_REGEX.exec(source)) !== null) {
      if (match.index > lastIndex) {
        out += escapeHtml(source.slice(lastIndex, match.index));
      }

      if (match[1]) {
        out += `<span class="tok-special">${escapeHtml(match[1])}</span>`;
      } else if (match[2]) {
        out += `<span class="tok-fence">${escapeHtml(match[2])}</span>`;
      } else if (match[3]) {
        out += `<span class="tok-com">${escapeHtml(match[3])}</span>`;
      } else if (match[4]) {
        out += `<span class="tok-str">${escapeHtml(match[4])}</span>`;
      } else if (match[5]) {
        out += `<span class="tok-kw">${escapeHtml(match[5])}</span>${escapeHtml(match[6])}<span class="tok-fn">${escapeHtml(match[7])}</span>`;
      } else if (match[8]) {
        const word = match[8];
        if (PY_KEYWORDS.has(word)) {
          out += `<span class="tok-kw">${escapeHtml(word)}</span>`;
        } else if (PY_BUILTINS.has(word)) {
          out += `<span class="tok-builtin">${escapeHtml(word)}</span>`;
        } else {
          out += escapeHtml(word);
        }
      } else if (match[9]) {
        out += `<span class="tok-num">${escapeHtml(match[9])}</span>`;
      }

      lastIndex = TOKEN_REGEX.lastIndex;
    }

    if (lastIndex < source.length) {
      out += escapeHtml(source.slice(lastIndex));
    }
    return out;
  }

  // ---------- UI Helpers ----------

  function updatePromptCount() {
    const len = el.promptInput.value.length;
    el.promptCharCount.textContent = `${len} ${len === 1 ? "char" : "chars"}`;
  }

  function updateActionButtons() {
    const canGenerate = state.modelLoaded && !state.isStreaming && el.promptInput.value.trim().length > 0;
    el.generateBtn.disabled = !canGenerate;
    el.stopBtn.disabled = !state.isStreaming;
    el.copyBtn.disabled = state.generatedText.length === 0;
  }

  function renderPresets() {
    el.presetsList.innerHTML = "";
    for (const preset of PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip" + (state.activePresetId === preset.id ? " active" : "");
      btn.textContent = preset.label;
      btn.dataset.presetId = preset.id;
      btn.addEventListener("click", () => selectPreset(preset.id));
      el.presetsList.appendChild(btn);
    }
  }

  function selectPreset(presetId) {
    const preset = PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    state.activePresetId = preset.id;
    el.promptInput.value = state.mode === "sft" ? preset.sftPrompt : preset.rawPrompt;
    renderPresets();
    updatePromptCount();
    updateActionButtons();
  }

  function setMode(nextMode) {
    if (nextMode !== "sft" && nextMode !== "raw") return;
    const prevMode = state.mode;
    state.mode = nextMode;

    el.modeSftBtn.classList.toggle("active", nextMode === "sft");
    el.modeSftBtn.setAttribute("aria-pressed", String(nextMode === "sft"));
    el.modeRawBtn.classList.toggle("active", nextMode === "raw");
    el.modeRawBtn.setAttribute("aria-pressed", String(nextMode === "raw"));

    if (nextMode === "sft") {
      el.modeHint.innerHTML = 'Wraps prompt with <code>&lt;|system|&gt;...&lt;|user|&gt;...&lt;|assistant|&gt;</code> SFT template.';
    } else {
      el.modeHint.innerHTML = "Sends prompt verbatim as raw tokens (best for function signatures and docstrings).";
    }

    // If current prompt still matches the active preset in previous mode, swap seamlessly.
    if (state.activePresetId) {
      const preset = PRESETS.find((p) => p.id === state.activePresetId);
      if (preset) {
        const expectedPrev = prevMode === "sft" ? preset.sftPrompt : preset.rawPrompt;
        if (el.promptInput.value.trim() === expectedPrev.trim() || el.promptInput.value.trim() === "") {
          el.promptInput.value = nextMode === "sft" ? preset.sftPrompt : preset.rawPrompt;
          updatePromptCount();
        }
      }
    }
    updateActionButtons();
  }

  function syncSliderDisplays() {
    const temp = parseFloat(el.tempSlider.value);
    el.tempValue.textContent = temp === 0 ? "0.00 (Greedy)" : temp.toFixed(2);

    const topK = parseInt(el.topkSlider.value, 10);
    el.topkValue.textContent = topK === 0 ? "0 (Off)" : String(topK);

    const maxTok = parseInt(el.tokensSlider.value, 10);
    el.tokensValue.textContent = String(maxTok);
  }

  function resetParameters() {
    el.tempSlider.value = String(DEFAULTS.temperature);
    el.topkSlider.value = String(DEFAULTS.topK);
    el.tokensSlider.value = String(DEFAULTS.maxNewTokens);
    syncSliderDisplays();
  }

  function setStreamState(kind, label) {
    el.streamStateBadge.className = `state-badge state-${kind}`;
    el.streamStateBadge.textContent = label;
  }

  function setAstBadge(astValid, astError, stoppedEarly = false) {
    el.astErrorBox.classList.add("hidden");
    el.astErrorBox.textContent = "";

    if (stoppedEarly) {
      el.astBadge.className = "ast-badge ast-neutral";
      el.astBadge.textContent = "AST: Partial (stopped)";
      return;
    }

    if (astValid === true) {
      el.astBadge.className = "ast-badge ast-valid";
      el.astBadge.textContent = "\u2713 AST Valid";
    } else if (astValid === false) {
      el.astBadge.className = "ast-badge ast-invalid";
      el.astBadge.textContent = "\u2717 Syntax Error";
      if (astError) {
        el.astErrorBox.textContent = `AST SyntaxError: ${astError}`;
        el.astErrorBox.classList.remove("hidden");
      }
    } else {
      el.astBadge.className = "ast-badge ast-neutral";
      el.astBadge.textContent = "AST: ready";
    }
  }

  function renderOutputCode() {
    const textToShow = state.showFull && state.fullText ? state.fullText : state.generatedText;
    if (!textToShow && !state.isStreaming) {
      el.outputEmpty.classList.remove("hidden");
      el.outputCode.classList.add("hidden");
      return;
    }

    el.outputEmpty.classList.add("hidden");
    el.outputCode.classList.remove("hidden");
    el.outputCodeInner.innerHTML = highlightPython(textToShow);
    el.streamCursor.classList.toggle("hidden", !state.isStreaming);

    // Keep pinned to bottom when user is already near bottom during streaming
    const scrollEl = el.outputScroll;
    const nearBottom = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 72;
    if (state.isStreaming && nearBottom) {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  }

  function formatDuration(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "0 ms";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(2)} s`;
  }

  // ---------- Health & Model Info Polling ----------

  function applyHealthState(data, networkError = null) {
    el.healthPill.classList.remove("health-ok", "health-loading", "health-error");

    if (networkError) {
      state.modelLoaded = false;
      state.healthStatus = "error";
      el.healthPill.classList.add("health-error");
      el.healthLabel.textContent = "Offline";
      el.healthMeta.textContent = "";
      el.healthBanner.classList.remove("hidden");
      el.healthBanner.classList.add("banner-error");
      el.healthBannerTitle.textContent = "Server unreachable";
      el.healthBannerDetail.textContent = networkError;
      updateActionButtons();
      return;
    }

    const status = data.status || (data.model_loaded ? "ok" : "loading");
    state.healthStatus = status;
    state.modelLoaded = Boolean(data.model_loaded && status === "ok");

    const metaParts = [];
    if (data.device) metaParts.push(data.device);
    if (data.dtype) metaParts.push(data.dtype);
    if (typeof data.rss_mb === "number") metaParts.push(`${Math.round(data.rss_mb)} MB`);
    el.healthMeta.textContent = metaParts.length ? `(${metaParts.join(" \u00b7 ")})` : "";

    const mcRss = document.getElementById("mc-rss");
    if (mcRss && typeof data.rss_mb === "number") {
      mcRss.textContent = `${data.rss_mb.toFixed(1)} MB`;
    }

    if (state.modelLoaded) {
      el.healthPill.classList.add("health-ok");
      el.healthLabel.textContent = "Model Ready";
      el.healthBanner.classList.add("hidden");
      if (!state.infoLoaded) {
        fetchModelInfo();
      }
    } else if (status === "error" || data.error) {
      el.healthPill.classList.add("health-error");
      el.healthLabel.textContent = "Model Error";
      el.healthBanner.classList.remove("hidden");
      el.healthBanner.classList.add("banner-error");
      el.healthBannerTitle.textContent = "Model failed to load";
      el.healthBannerDetail.textContent = data.error || "Check server logs for checkpoint details.";
    } else {
      el.healthPill.classList.add("health-loading");
      el.healthLabel.textContent = "Loading Model\u2026";
      el.healthBanner.classList.remove("hidden", "banner-error");
      el.healthBannerTitle.textContent = "Loading checkpoint";
      el.healthBannerDetail.textContent = data.checkpoint
        ? `Initializing ${data.checkpoint} on ${data.device || "cpu"}\u2026`
        : "Warming up inference engine\u2026";
    }

    updateActionButtons();
  }

  async function fetchHealth() {
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      applyHealthState(data, null);
      scheduleNextHealthPoll(state.modelLoaded ? 30000 : 4000);
    } catch (err) {
      applyHealthState(null, `Cannot reach /health (${err.message})`);
      scheduleNextHealthPoll(5000);
    }
  }

  function scheduleNextHealthPoll(delayMs) {
    if (state.healthTimerId) {
      clearTimeout(state.healthTimerId);
    }
    state.healthTimerId = setTimeout(fetchHealth, delayMs);
  }

  function setText(id, text) {
    const node = document.getElementById(id);
    if (node && text !== undefined && text !== null) {
      node.textContent = text;
    }
  }

  async function fetchModelInfo() {
    try {
      const resp = await fetch("/api/info", { cache: "no-store" });
      if (!resp.ok) return;
      const info = await resp.json();
      state.infoLoaded = true;

      if (info.active_checkpoint) setText("mc-checkpoint", info.active_checkpoint);
      if (info.device || info.dtype) {
        setText("mc-device", `${info.device || "cpu"} / ${info.dtype || "float32"}`);
      }
      if (info.active_mode) setText("mc-mode", info.active_mode);

      const s = info.specs || {};
      if (s.total_params && s.total_params_human) {
        setText("mc-params", `${s.total_params.toLocaleString()} (${s.total_params_human})`);
        setText("kpi-params", s.total_params_human);
      }
      if (s.non_embedding_params && s.embedding_params) {
        const nonEmb = (s.non_embedding_params / 1e6).toFixed(1) + "M";
        const emb = (s.embedding_params / 1e6).toFixed(1) + "M";
        setText("mc-emb", `${nonEmb} / ${emb}`);
      }
      if (s.n_layers && s.d_model) {
        setText("mc-dims", `L=${s.n_layers}, d_model=${s.d_model}`);
      }
      if (s.n_heads && s.n_kv_heads) {
        setText("mc-gqa", `${s.n_heads} Q / ${s.n_kv_heads} KV heads`);
      }
      if (s.d_ff && s.mlp_type && s.norm) {
        setText("mc-mlp", `${s.mlp_type.toUpperCase()} (d_ff=${s.d_ff}) \u00b7 ${s.norm}`);
      }
      if (s.max_seq_len && s.vocab_size) {
        setText("mc-ctx", `max_seq_len=${s.max_seq_len} \u00b7 V=${s.vocab_size.toLocaleString()}`);
      }

      const b = info.benchmarks || {};
      if (b.pretrain_tokens) {
        setText("kpi-pretrain", `${b.pretrain_tokens} Tokens`);
      }
      if (b.sft_python && b.base_88m) {
        const sft = b.sft_python;
        const base = b.base_88m;
        if (typeof sft.ast_valid_pct === "number" && typeof base.ast_valid_pct === "number") {
          const kpiAst = document.getElementById("kpi-ast");
          if (kpiAst) {
            kpiAst.innerHTML = `${sft.ast_valid_pct.toFixed(1)}% <span class="kpi-delta">vs ${base.ast_valid_pct.toFixed(1)}% base</span>`;
          }
          setText("bm-base-ast", `${base.ast_valid_pct.toFixed(1)}% (42/50)`);
          setText("bm-sft-ast", `${sft.ast_valid_pct.toFixed(1)}% (47/50)`);
        }
        if (typeof sft.pass_at_1_pct === "number" && typeof base.pass_at_1_pct === "number") {
          const kpiP1 = document.getElementById("kpi-pass1");
          if (kpiP1) {
            kpiP1.innerHTML = `${sft.pass_at_1_pct.toFixed(1)}% <span class="kpi-delta">6\u00d7 vs base</span>`;
          }
          setText("bm-base-p1", `${base.pass_at_1_pct.toFixed(1)}% (1/50)`);
          setText("bm-sft-p1", `${sft.pass_at_1_pct.toFixed(1)}% (6/50) \u00b7 6\u00d7`);
        }
        if (typeof sft.pass_at_5_pct === "number" && typeof base.pass_at_5_pct === "number") {
          setText("bm-base-p5", `${base.pass_at_5_pct.toFixed(1)}% (3/50)`);
          setText("bm-sft-p5", `${sft.pass_at_5_pct.toFixed(1)}% (5/50)`);
        }
        if (typeof sft.pass_at_1_or_5_pct === "number" && typeof base.pass_at_1_or_5_pct === "number") {
          setText("bm-base-p15", `${base.pass_at_1_or_5_pct.toFixed(1)}% (3/50)`);
          setText("bm-sft-p15", `${sft.pass_at_1_or_5_pct.toFixed(1)}% (8/50)`);
        }
        if (typeof sft.val_loss === "number" && typeof sft.val_ppl === "number") {
          setText("bm-sft-ppl", `${sft.val_loss.toFixed(4)} / ${sft.val_ppl.toFixed(2)}`);
        }
        if (typeof base.val_loss === "number" && typeof base.val_ppl === "number") {
          setText("bm-base-ppl", `${base.val_loss.toFixed(4)} / ${base.val_ppl.toFixed(2)}`);
        }
        if (typeof sft.sft_response_val_loss === "number" && typeof sft.sft_response_val_ppl === "number") {
          const pairStr = b.sft_pairs
            ? ` (${b.sft_pairs.train.toLocaleString()} train / ${b.sft_pairs.val.toLocaleString()} val)`
            : "";
          setText("bm-sft-resp", `${sft.sft_response_val_loss.toFixed(4)} / ${sft.sft_response_val_ppl.toFixed(2)}${pairStr}`);
        }
      }
      if (b.kv_cache) {
        const kv = b.kv_cache;
        if (typeof kv.gqa_kv_reduction_pct === "number") {
          setText("kpi-gqa", `${s.gqa_ratio || "3:1"} (KV -${kv.gqa_kv_reduction_pct}%)`);
          setText("bm-kv-vram", `384 MB vs 1,152 MB (-${kv.gqa_kv_reduction_pct}% KV cache)`);
        }
        if (kv.b8_decode_tok_s && kv.b8_speedup) {
          setText("bm-kv-speed", `${kv.b8_decode_tok_s} tok/s (${kv.b8_speedup} speedup vs 384.8)`);
        }
      }
    } catch {
      // Fallback static specs remain visible.
    }
  }

  // ---------- SSE Streaming Generation ----------

  function parseSseBlock(block) {
    let eventName = "message";
    const dataLines = [];
    const lines = block.split(/\r?\n/);

    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return null;
    const rawData = dataLines.join("\n");
    try {
      return { event: eventName, data: JSON.parse(rawData) };
    } catch {
      return { event: eventName, data: { raw: rawData } };
    }
  }

  async function startGeneration() {
    if (state.isStreaming || !state.modelLoaded) return;
    const prompt = el.promptInput.value;
    if (!prompt.trim()) return;

    const payload = {
      prompt,
      mode: state.mode,
      max_new_tokens: parseInt(el.tokensSlider.value, 10),
      temperature: parseFloat(el.tempSlider.value),
      top_k: parseInt(el.topkSlider.value, 10),
      top_p: DEFAULTS.topP,
    };

    state.isStreaming = true;
    state.abortController = new AbortController();
    state.generatedText = "";
    state.fullText = "";
    state.showFull = false;
    el.toggleRawViewBtn.setAttribute("aria-pressed", "false");
    el.toggleRawViewBtn.textContent = "Show full";

    el.genErrorBox.classList.add("hidden");
    el.genErrorBox.textContent = "";
    setAstBadge(null, null, false);
    el.astBadge.textContent = "AST: Checking\u2026";
    setStreamState("streaming", "Streaming");

    el.teleTokps.textContent = "0.0 tok/s";
    el.teleTtft.textContent = "\u2026";
    el.teleLatency.textContent = "\u2026";
    el.teleTokens.textContent = "0";
    el.teleStop.textContent = "\u2026";

    updateActionButtons();
    renderOutputCode();

    const requestStart = performance.now();
    let firstTokenMs = null;
    let streamedTokens = 0;

    try {
      const response = await fetch("/api/generate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });

      if (!response.ok) {
        let errDetail = `HTTP ${response.status}`;
        try {
          const errJson = await response.json();
          if (errJson && errJson.detail) errDetail = errJson.detail;
        } catch {
          // ignore non-JSON body
        }
        throw new Error(errDetail);
      }

      if (!response.body) {
        throw new Error("Streaming response body is not supported by this browser.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handleEvent = (parsed) => {
        if (!parsed) return;
        const { event, data } = parsed;

        if (event === "start") {
          el.teleTokens.textContent = `0 (${data.prompt_tokens || 0} in)`;
        } else if (event === "token") {
          const now = performance.now();
          if (firstTokenMs === null) {
            firstTokenMs = now - requestStart;
            el.teleTtft.textContent = formatDuration(firstTokenMs);
          }
          streamedTokens += 1;
          state.generatedText += data.token || "";

          const elapsed = Math.max(now - requestStart, 1);
          const tokPerSec = streamedTokens / (elapsed / 1000);

          el.teleTokps.textContent = `${tokPerSec.toFixed(1)} tok/s`;
          el.teleLatency.textContent = formatDuration(elapsed);
          el.teleTokens.textContent = String(streamedTokens);

          updateActionButtons();
          renderOutputCode();
        } else if (event === "done") {
          if (typeof data.generated_text === "string") {
            state.generatedText = data.generated_text;
          }
          if (typeof data.full_text === "string") {
            state.fullText = data.full_text;
          }
          if (typeof data.tok_per_sec === "number") {
            el.teleTokps.textContent = `${data.tok_per_sec.toFixed(1)} tok/s`;
          }
          if (typeof data.ttft_ms === "number") {
            el.teleTtft.textContent = formatDuration(data.ttft_ms);
          }
          if (typeof data.elapsed_ms === "number") {
            el.teleLatency.textContent = formatDuration(data.elapsed_ms);
          }
          if (typeof data.tokens_generated === "number") {
            const pTok = typeof data.prompt_tokens === "number" ? ` (+${data.prompt_tokens} in)` : "";
            el.teleTokens.textContent = `${data.tokens_generated}${pTok}`;
          }
          el.teleStop.textContent = data.stop_reason || "done";
          setAstBadge(data.ast_valid ?? null, data.ast_error ?? null, false);
          setStreamState("done", "Done");
        } else if (event === "error") {
          throw new Error(data.error || "Generation stream failed.");
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: !done });
          const blocks = buffer.split(/\r?\n\r?\n/);
          buffer = blocks.pop() || "";
          for (const block of blocks) {
            handleEvent(parseSseBlock(block));
          }
        }
        if (done) {
          buffer += decoder.decode();
          if (buffer.trim()) {
            const trailingBlocks = buffer.split(/\r?\n\r?\n/);
            for (const block of trailingBlocks) {
              if (block.trim()) handleEvent(parseSseBlock(block));
            }
          }
          break;
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        setStreamState("stopped", "Stopped");
        el.teleStop.textContent = "aborted";
        setAstBadge(null, null, true);
      } else {
        setStreamState("error", "Error");
        setAstBadge(null, null, false);
        el.genErrorBox.textContent = `Generation error: ${err.message || String(err)}`;
        el.genErrorBox.classList.remove("hidden");
      }
    } finally {
      state.isStreaming = false;
      state.abortController = null;
      updateActionButtons();
      renderOutputCode();
    }
  }

  function stopGeneration() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  // ---------- Drawer & Clipboard ----------

  function setDrawerOpen(isOpen) {
    el.drawer.classList.toggle("hidden", !isOpen);
    el.drawerBackdrop.classList.toggle("hidden", !isOpen);
    el.toggleCardBtn.setAttribute("aria-expanded", String(isOpen));
    if (isOpen) {
      el.closeDrawerBtn.focus();
    }
  }

  async function copyOutput() {
    const text = state.showFull && state.fullText ? state.fullText : state.generatedText;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const tmp = document.createElement("textarea");
      tmp.value = text;
      tmp.style.position = "fixed";
      tmp.style.opacity = "0";
      document.body.appendChild(tmp);
      tmp.select();
      document.execCommand("copy");
      document.body.removeChild(tmp);
    }
    el.copyLabel.textContent = "Copied!";
    setTimeout(() => {
      el.copyLabel.textContent = "Copy";
    }, 1500);
  }

  // ---------- Event Wiring & Init ----------

  function init() {
    const requestedPreset = new URLSearchParams(window.location.search).get("preset");
    const initialPreset = PRESETS.some((p) => p.id === requestedPreset)
      ? requestedPreset
      : PRESETS[0].id;
    renderPresets();
    selectPreset(initialPreset);
    setMode(DEFAULTS.mode);
    syncSliderDisplays();
    updatePromptCount();
    updateActionButtons();

    el.modeSftBtn.addEventListener("click", () => setMode("sft"));
    el.modeRawBtn.addEventListener("click", () => setMode("raw"));

    el.promptInput.addEventListener("input", () => {
      const currentVal = el.promptInput.value.trim();
      const matched = PRESETS.find(
        (p) => p.sftPrompt.trim() === currentVal || p.rawPrompt.trim() === currentVal
      );
      state.activePresetId = matched ? matched.id : null;
      renderPresets();
      updatePromptCount();
      updateActionButtons();
    });

    el.promptInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        startGeneration();
      }
    });

    el.clearPromptBtn.addEventListener("click", () => {
      el.promptInput.value = "";
      state.activePresetId = null;
      renderPresets();
      updatePromptCount();
      updateActionButtons();
      el.promptInput.focus();
    });

    el.tempSlider.addEventListener("input", syncSliderDisplays);
    el.topkSlider.addEventListener("input", syncSliderDisplays);
    el.tokensSlider.addEventListener("input", syncSliderDisplays);
    el.resetParamsBtn.addEventListener("click", resetParameters);

    el.generateBtn.addEventListener("click", startGeneration);
    el.stopBtn.addEventListener("click", stopGeneration);
    el.copyBtn.addEventListener("click", copyOutput);

    el.toggleRawViewBtn.addEventListener("click", () => {
      state.showFull = !state.showFull;
      el.toggleRawViewBtn.setAttribute("aria-pressed", String(state.showFull));
      el.toggleRawViewBtn.textContent = state.showFull ? "Output only" : "Show full";
      renderOutputCode();
    });

    el.retryHealthBtn.addEventListener("click", fetchHealth);

    el.toggleCardBtn.addEventListener("click", () => {
      const isOpen = el.drawer.classList.contains("hidden");
      setDrawerOpen(isOpen);
    });
    el.closeDrawerBtn.addEventListener("click", () => setDrawerOpen(false));
    el.drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !el.drawer.classList.contains("hidden")) {
        setDrawerOpen(false);
      }
    });

    fetchHealth();
    fetchModelInfo();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
