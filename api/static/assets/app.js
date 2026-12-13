(() => {
  const groupsEl = document.getElementById("groups");
  const metaEl = document.getElementById("env-meta");
  const modelsDirEl = document.getElementById("models-dir");
  const introTitle = document.getElementById("intro-title");
  const introHelp = document.getElementById("intro-help");
  const flashEl = document.getElementById("flash");
  const btnRefresh = document.getElementById("btn-refresh");
  const btnMissing = document.getElementById("btn-download-missing");
  const primaryNav = document.getElementById("primary-nav");

  const PAGE_FALLBACK = {
    dit: {
      id: "dit",
      label: "DiT",
      title: "DiT",
      help: "Diffusion transformers and LoRAs that attach to them.",
    },
    te: {
      id: "te",
      label: "TE",
      title: "Text encoders",
      help: "CLIP / text-encoder weights used by Flux.3 and Flux.2.",
    },
    vae: {
      id: "vae",
      label: "VAE",
      title: "VAE",
      help: "Shared autoencoder weights for Flux.2 / Flux.3.",
    },
    onnx: {
      id: "onnx",
      label: "Onnx",
      title: "ONNX",
      help: "ONNX detectors baked into the image or dropped under models/.",
    },
    pup: {
      id: "pup",
      label: "PUP",
      title: "PUP",
      help: "Prompt upsamplers — external AtomicChat GGUF and built-in Comfy safetensors.",
    },
  };

  let pollTimer = null;
  let lastPayload = null;
  let currentPage = resolvePageFromPath();

  function resolvePageFromPath() {
    const parts = window.location.pathname.replace(/\/+$/, "").split("/");
    const leaf = parts[parts.length - 1] || "dit";
    if (leaf === "assets") return "dit";
    return PAGE_FALLBACK[leaf] ? leaf : "dit";
  }

  function flash(msg) {
    flashEl.textContent = msg || "";
  }

  function formatBytes(n) {
    if (n == null || Number.isNaN(Number(n))) return "";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let v = Number(n);
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    const digits = i === 0 ? 0 : v >= 10 ? 1 : 2;
    return `${v.toFixed(digits)} ${units[i]}`;
  }

  function progressPct(asset) {
    if (asset.progress == null || Number.isNaN(Number(asset.progress))) {
      if (asset.bytes_done != null && asset.bytes_total) {
        return Math.max(
          0,
          Math.min(100, Math.round((100 * Number(asset.bytes_done)) / Number(asset.bytes_total)))
        );
      }
      return null;
    }
    return Math.max(0, Math.min(100, Math.round(Number(asset.progress))));
  }

  function statusLabel(asset) {
    const s = asset.status;
    if (s === "present") {
      const size = formatBytes(asset.bytes);
      return size ? `Present · ${size}` : "Present";
    }
    if (s === "downloading" || s === "queued") {
      const pct = progressPct(asset);
      const done = formatBytes(asset.bytes_done);
      const total = formatBytes(asset.bytes_total);
      const parts = [];
      if (s === "queued" && (pct == null || pct === 0) && !done) return "Queued";
      if (pct != null) parts.push(`${pct}%`);
      if (done && total) parts.push(`${done} / ${total}`);
      else if (done) parts.push(done);
      if (s === "queued" && parts.length) return `Queued · ${parts.join(" · ")}`;
      if (s === "queued") return "Queued";
      return parts.length ? parts.join(" · ") : "Downloading…";
    }
    if (s === "error") return asset.error ? `Error · ${asset.error}` : "Error";
    return "Missing";
  }

  function svgDownload() {
    return `<svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><path fill="currentColor" d="M5 20h14v-2H5v2zM19 9h-4V3H9v6H5l7 7 7-7z"/></svg>`;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function escapeAttr(s) {
    return escapeHtml(s).replaceAll("'", "&#39;");
  }

  function showsBar(asset) {
    return (
      asset.status === "downloading" ||
      asset.status === "queued" ||
      (asset.status === "error" && progressPct(asset) != null)
    );
  }

  function progressMarkup(asset) {
    if (!showsBar(asset)) {
      return `<div class="status-cell">
        <div class="status ${escapeAttr(asset.status)}">${escapeHtml(statusLabel(asset))}</div>
      </div>`;
    }
    const pct = progressPct(asset) ?? 0;
    return `<div class="status-cell">
      <div class="progress-row">
        <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}" aria-label="Download progress">
          <div class="progress-fill" style="width:${pct}%"></div>
        </div>
        <span class="progress-pct">${pct}%</span>
      </div>
      <div class="status ${escapeAttr(asset.status)}">${escapeHtml(statusLabel(asset))}</div>
    </div>`;
  }

  function actionMarkup(a) {
    if (a.baked) return "";
    if (a.status === "present") {
      return `<button type="button" class="icon-btn ghost tiny" disabled title="Already present" aria-label="Already present">${svgDownload()}</button>`;
    }
    if (a.status === "downloading" || a.status === "queued") {
      return `<button type="button" class="icon-btn ghost tiny" disabled title="Download in progress" aria-label="Download in progress">${svgDownload()}</button>`;
    }
    return `<button type="button" class="icon-btn tiny dl-one" data-id="${escapeAttr(a.id)}" title="Download ${escapeAttr(a.label)}" aria-label="Download ${escapeAttr(a.label)}">${svgDownload()}</button>`;
  }

  function rowMarkup(a) {
    const pills = [];
    if (a.precision) pills.push(`<span class="pill">${escapeHtml(a.precision)}</span>`);
    if (a.active_for_pipeline) pills.push(`<span class="pill active">pipeline</span>`);
    if (a.baked) pills.push(`<span class="pill baked">baked</span>`);
    const note = a.note ? `<p class="asset-note">${escapeHtml(a.note)}</p>` : "";
    return `<div class="asset-row" data-id="${escapeAttr(a.id)}" data-status="${escapeAttr(a.status)}">
      <div class="asset-main">
        <p class="asset-title">${escapeHtml(a.label)}${pills.join("")}</p>
        <p class="asset-path">${escapeHtml(a.rel_path)}</p>
        ${note}
      </div>
      ${progressMarkup(a)}
      <div class="asset-actions">${actionMarkup(a)}</div>
    </div>`;
  }

  function bindDownloadButtons(root) {
    root.querySelectorAll(".dl-one").forEach((btn) => {
      btn.addEventListener("click", () => downloadIds([btn.getAttribute("data-id")]));
    });
  }

  function replaceRow(row, asset) {
    const wrap = document.createElement("div");
    wrap.innerHTML = rowMarkup(asset);
    const next = wrap.firstElementChild;
    row.replaceWith(next);
    bindDownloadButtons(next);
  }

  function patchRows(payload) {
    if (!groupsEl.querySelector(".asset-row")) return false;
    const ids = new Set((payload.assets || []).map((a) => a.id));
    const existing = [...groupsEl.querySelectorAll(".asset-row")].map((el) =>
      el.getAttribute("data-id")
    );
    if (existing.length !== ids.size || existing.some((id) => !ids.has(id))) {
      return false;
    }
    for (const a of payload.assets || []) {
      const row = groupsEl.querySelector(`.asset-row[data-id="${CSS.escape(a.id)}"]`);
      if (!row) return false;
      const prev = row.getAttribute("data-status");
      const wasBusy = prev === "downloading" || prev === "queued";
      const isBusy = a.status === "downloading" || a.status === "queued";
      if (prev !== a.status && (wasBusy !== isBusy || a.status === "present" || a.status === "error")) {
        replaceRow(row, a);
        continue;
      }
      row.setAttribute("data-status", a.status);
      const cell = row.querySelector(".status-cell");
      if (!cell) return false;
      if (!showsBar(a)) {
        if (cell.querySelector(".progress-row")) {
          replaceRow(row, a);
        } else {
          const label = cell.querySelector(".status");
          if (label) {
            label.className = `status ${a.status}`;
            label.textContent = statusLabel(a);
          }
        }
        continue;
      }
      const pct = progressPct(a) ?? 0;
      const bar = cell.querySelector(".progress");
      const fill = cell.querySelector(".progress-fill");
      const pctEl = cell.querySelector(".progress-pct");
      const label = cell.querySelector(".status");
      if (!bar || !fill || !pctEl) {
        replaceRow(row, a);
        continue;
      }
      bar.setAttribute("aria-valuenow", String(pct));
      fill.style.width = `${pct}%`;
      pctEl.textContent = `${pct}%`;
      if (label) {
        label.className = `status ${a.status}`;
        label.textContent = statusLabel(a);
      }
    }
    return true;
  }

  function anyBusy(payload) {
    return (payload.assets || []).some(
      (a) => a.status === "downloading" || a.status === "queued"
    );
  }

  function wirePageChrome(payload) {
    currentPage = payload.page || currentPage || "dit";
    const pages = payload.pages || Object.values(PAGE_FALLBACK);
    const meta =
      pages.find((p) => p.id === currentPage) || PAGE_FALLBACK[currentPage] || PAGE_FALLBACK.dit;

    if (primaryNav) {
      primaryNav.querySelectorAll("a[data-page]").forEach((a) => {
        if (a.getAttribute("data-page") === currentPage) {
          a.setAttribute("aria-current", "page");
        } else {
          a.removeAttribute("aria-current");
        }
      });
    }

    if (introTitle) introTitle.textContent = meta.title || meta.label || currentPage;
    if (introHelp) {
      introHelp.innerHTML =
        `${escapeHtml(meta.help || "")} Weights live under ` +
        `<code id="models-dir">${escapeHtml(payload.models_dir || "COMFYUI_MODELS_DIR")}</code>.`;
    } else if (modelsDirEl) {
      modelsDirEl.textContent = payload.models_dir || "COMFYUI_MODELS_DIR";
    }

    document.title = `${meta.label || "Assets"} · Asset Manager`;
  }

  function render(payload, { patch = true } = {}) {
    lastPayload = payload;
    wirePageChrome(payload);
    const modelsDir = document.getElementById("models-dir");
    if (modelsDir) modelsDir.textContent = payload.models_dir || "COMFYUI_MODELS_DIR";

    const token = payload.hf_token_set ? "HF token set" : "HF token missing";
    metaEl.textContent =
      `FLUX_PRECISION ${payload.flux_precision}` +
      ` · CLIP ${payload.flux_clip_precision}` +
      ` · ${payload.flux_variant}` +
      ` · ${token}`;

    if (patch && patchRows(payload)) {
      schedulePoll(anyBusy(payload));
      return;
    }

    const byGroup = new Map();
    for (const asset of payload.assets || []) {
      const g = asset.group || "Other";
      if (!byGroup.has(g)) byGroup.set(g, []);
      byGroup.get(g).push(asset);
    }

    const parts = [];
    for (const [group, assets] of byGroup) {
      parts.push(
        `<section class="group" aria-label="${escapeAttr(group)}">
          <h3>${escapeHtml(group)}</h3>
          <div class="asset-list">${assets.map(rowMarkup).join("")}</div>
        </section>`
      );
    }
    groupsEl.innerHTML = parts.join("") || `<p class="muted">No assets on this page.</p>`;
    bindDownloadButtons(groupsEl);
    schedulePoll(anyBusy(payload));
  }

  async function refresh({ patch = true } = {}) {
    if (!patch) flash("");
    const res = await fetch(`/v1/assets?page=${encodeURIComponent(currentPage)}`, {
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      flash(`Failed to load status (${res.status})`);
      return;
    }
    render(await res.json(), { patch });
  }

  async function downloadIds(ids) {
    const clean = ids.filter(Boolean);
    if (!clean.length) {
      flash("Nothing to download");
      return;
    }
    flash(`Starting ${clean.length} download(s)…`);
    const res = await fetch("/v1/assets/download", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ asset_ids: clean }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      flash(body.detail || `Download failed (${res.status})`);
      return;
    }
    const started = body.started || [];
    flash(started.length ? `Downloading ${started.length}…` : "Already present");
    // Always re-load the current page filter so nav pages stay scoped.
    await refresh({ patch: false });
  }

  function schedulePoll(busy) {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    if (!busy) return;
    pollTimer = setTimeout(() => {
      refresh({ patch: true }).catch(() => {});
    }, 500);
  }

  btnRefresh.addEventListener("click", () => {
    refresh({ patch: false }).catch((e) => flash(String(e)));
  });

  btnMissing.addEventListener("click", () => {
    if (!lastPayload) return;
    const ids = (lastPayload.assets || [])
      .filter((a) => a.downloadable && (a.status === "missing" || a.status === "error"))
      .map((a) => a.id);
    downloadIds(ids).catch((e) => flash(String(e)));
  });

  refresh({ patch: false }).catch((e) => flash(String(e)));
})();
