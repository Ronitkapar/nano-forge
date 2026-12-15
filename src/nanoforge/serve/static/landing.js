(() => {
  "use strict";

  const PREVIEW_SAMPLES = {
    fibonacci: {
      prompt: "Write a Python function fibonacci(n) that returns the nth Fibonacci number (fib(0)=0, fib(1)=1).",
      code: [
        "```python",
        "def fibonacci(n: int) -> int:",
        "    if n < 0:",
        '        raise ValueError("n must be non-negative")',
        "    a, b = 0, 1",
        "    for _ in range(n):",
        "        a, b = b, a + b",
        "    return a",
        "```",
      ].join("\n"),
    },
    binary_search: {
      prompt: "Write a Python function binary_search(nums, target) that returns the index of target in a sorted list nums, or -1 if not found.",
      code: [
        "```python",
        "def binary_search(nums: list[int], target: int) -> int:",
        "    left, right = 0, len(nums) - 1",
        "    while left <= right:",
        "        mid = (left + right) // 2",
        "        if nums[mid] == target:",
        "            return mid",
        "        if nums[mid] < target:",
        "            left = mid + 1",
        "        else:",
        "            right = mid - 1",
        "    return -1",
        "```",
      ].join("\n"),
    },
    merge_intervals: {
      prompt: "Write a Python function merge_intervals(intervals) that merges all overlapping [start, end] intervals and returns them sorted.",
      code: [
        "```python",
        "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:",
        "    if not intervals:",
        "        return []",
        "    ordered = sorted(intervals, key=lambda pair: pair[0])",
        "    merged = [ordered[0][:]]",
        "    for start, end in ordered[1:]:",
        "        if start <= merged[-1][1]:",
        "            merged[-1][1] = max(merged[-1][1], end)",
        "        else:",
        "            merged.append([start, end])",
        "    return merged",
        "```",
      ].join("\n"),
    },
  };

  const ABLATIONS = {
    rope: {
      title: "RoPE beats learned embeddings with fewer weights and longer reach",
      summary: "At 300M tokens, rotary positional embeddings lowered perplexity by 0.93 while saving 786,432 parameters and extrapolating cleanly to T=1536.",
      facts: [
        ["Base RoPE (T=1024)", "10.42 PPL (88.1M params)"],
        ["Learned Pos (T=1024)", "11.35 PPL (88.9M params)"],
        ["RoPE at T=1536", "11.43 PPL at 300M (7.97 at 1.8B)"],
        ["Learned Pos at T=1536", "Unsupported (ValueError)"],
      ],
      bars: [
        { label: "Base RoPE val PPL (lower is better)", display: "10.42", pct: 74, winner: true },
        { label: "Learned Pos val PPL", display: "11.35", pct: 86, winner: false },
      ],
    },
    gqa: {
      title: "GQA-4 keeps MHA accuracy while cutting KV-cache memory by 66.7%",
      summary: "Sharing 4 KV heads across 12 query heads trades only 0.07 perplexity at 300M tokens while eliminating 9.44M parameters and 768 MB of KV VRAM.",
      facts: [
        ["GQA-4 KV cache (B=32, T=1024)", "384 MB"],
        ["MHA-12 KV cache (B=32, T=1024)", "1,152 MB (3.00x larger)"],
        ["Training throughput", "241,399 vs 224,710 tok/s"],
        ["300M val perplexity", "10.42 vs 10.35"],
      ],
      bars: [
        { label: "GQA-4 KV-cache memory (B=32, T=1024)", display: "384 MB", pct: 33.3, winner: true },
        { label: "MHA-12 KV-cache memory (B=32, T=1024)", display: "1,152 MB", pct: 100, winner: false },
      ],
    },
    sft: {
      title: "AST-verified Python SFT lifts greedy pass@1 sixfold",
      summary: "Two epochs on 16,414 curated instruction pairs teach clean turn termination and raise 50-task syntax validity from 84.0% to 94.0%.",
      facts: [
        ["Greedy pass@1", "12.0% vs 2.0% base (6x)"],
        ["pass@1 or 5", "16.0% vs 6.0% base"],
        ["AST syntax valid", "94.0% vs 84.0% base"],
        ["Clean end-of-turn stop", "47/50 vs 0/50 base"],
      ],
      bars: [
        { label: "SFT Python AST valid (47/50)", display: "94.0%", pct: 94, winner: true },
        { label: "Base 1.80B AST valid (42/50)", display: "84.0%", pct: 84, winner: false },
      ],
    },
  };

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
    "while", "with", "yield",
  ]);

  const PY_BUILTINS = new Set([
    "ValueError", "int", "len", "list", "max", "min", "range", "sorted", "str",
  ]);

  const TOKEN_REGEX = new RegExp(
    [
      /(```[a-zA-Z0-9_-]*|```)/.source,
      /(#[^\n]*)/.source,
      /("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/.source,
      /\b(def|class)(\s+)([A-Za-z_][A-Za-z0-9_]*)/.source,
      /\b([A-Za-z_][A-Za-z0-9_]*)\b/.source,
      /\b(\d+(?:\.\d+)?)\b/.source,
    ].join("|"),
    "g"
  );

  function highlightPython(source) {
    let out = "";
    let lastIndex = 0;
    TOKEN_REGEX.lastIndex = 0;
    let match;
    while ((match = TOKEN_REGEX.exec(source)) !== null) {
      if (match.index > lastIndex) {
        out += escapeHtml(source.slice(lastIndex, match.index));
      }
      if (match[1]) {
        out += `<span class="tok-fence">${escapeHtml(match[1])}</span>`;
      } else if (match[2]) {
        out += `<span class="tok-com">${escapeHtml(match[2])}</span>`;
      } else if (match[3]) {
        out += `<span class="tok-str">${escapeHtml(match[3])}</span>`;
      } else if (match[4]) {
        out += `<span class="tok-kw">${escapeHtml(match[4])}</span>${escapeHtml(match[5])}<span class="tok-fn">${escapeHtml(match[6])}</span>`;
      } else if (match[7]) {
        const w = match[7];
        if (PY_KEYWORDS.has(w)) {
          out += `<span class="tok-kw">${escapeHtml(w)}</span>`;
        } else if (PY_BUILTINS.has(w)) {
          out += `<span class="tok-builtin">${escapeHtml(w)}</span>`;
        } else {
          out += escapeHtml(w);
        }
      } else if (match[8]) {
        out += `<span class="tok-num">${escapeHtml(match[8])}</span>`;
      }
      lastIndex = TOKEN_REGEX.lastIndex;
    }
    if (lastIndex < source.length) {
      out += escapeHtml(source.slice(lastIndex));
    }
    return out;
  }

  function renderPreview(key) {
    const sample = PREVIEW_SAMPLES[key] || PREVIEW_SAMPLES.fibonacci;
    const promptEl = document.getElementById("stage-prompt");
    const codeEl = document.getElementById("stage-code");
    const linkEl = document.getElementById("stage-try-link");
    if (promptEl) promptEl.textContent = sample.prompt;
    if (codeEl) codeEl.innerHTML = highlightPython(sample.code);
    if (linkEl) linkEl.href = `/playground?preset=${encodeURIComponent(key)}`;

    document.querySelectorAll("[data-preview]").forEach((btn) => {
      const isActive = btn.dataset.preview === key;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
  }

  function renderAblation(key) {
    const data = ABLATIONS[key] || ABLATIONS.rope;
    const titleEl = document.getElementById("ablation-title");
    const summaryEl = document.getElementById("ablation-summary");
    const factsEl = document.getElementById("ablation-facts");
    const barsEl = document.getElementById("ablation-bars");

    if (titleEl) titleEl.textContent = data.title;
    if (summaryEl) summaryEl.textContent = data.summary;

    if (factsEl) {
      factsEl.innerHTML = data.facts
        .map(
          ([k, v]) =>
            `<div class="ablation-fact-row"><span class="stage-meta-k">${escapeHtml(k)}</span><span class="stage-meta-v">${escapeHtml(v)}</span></div>`
        )
        .join("");
    }

    if (barsEl) {
      barsEl.innerHTML = data.bars
        .map(
          (bar) =>
            `<div class="bar-group">` +
            `<div class="bar-header"><span class="bar-label">${escapeHtml(bar.label)}</span><span class="bar-val">${escapeHtml(bar.display)}</span></div>` +
            `<div class="bar-track"><div class="bar-fill${bar.winner ? " is-winner" : ""}" style="width: ${bar.pct}%"></div></div>` +
            `</div>`
        )
        .join("");
    }

    document.querySelectorAll("[data-ablation]").forEach((btn) => {
      const isActive = btn.dataset.ablation === key;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
  }

  function initHeaderScroll() {
    const header = document.getElementById("site-header");
    if (!header) return;
    const sync = () => header.classList.toggle("is-scrolled", window.scrollY > 12);
    sync();
    window.addEventListener("scroll", sync, { passive: true });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initHeaderScroll();
    renderPreview("fibonacci");
    renderAblation("rope");

    document.querySelectorAll("[data-preview]").forEach((btn) => {
      btn.addEventListener("click", () => renderPreview(btn.dataset.preview));
    });

    document.querySelectorAll("[data-ablation]").forEach((btn) => {
      btn.addEventListener("click", () => renderAblation(btn.dataset.ablation));
    });
  });
})();
