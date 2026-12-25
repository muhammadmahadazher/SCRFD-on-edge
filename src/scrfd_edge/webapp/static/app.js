"use strict";

const state = {
  user: null,
  csrfToken: null,
  activeTab: "live",
  lastOperatorTab: "live",
  pollTimer: null,
  pollInFlight: false,
  cameras: [],
  people: [],
  liveCamera: null,
  prevStreamStatus: "disconnected",
  lastFacesSig: "",
  lastRecentSig: "",
  confirmCallback: null,
  // Guided registration / add-samples wizard state
  reg: {
    mode: "new", // "new" | "existing"
    personId: null,
    name: "",
    notes: "",
    autoCaptureLive: false,
    samples: [], // { id, label, status: "checking"|"valid"|"rejected", token, crop, detScore, sizePx, reason }
    pendingPicker: null,
    pickerQueue: [],
    webcamStream: null,
  },
};

/* ---------- Utilities ---------- */

function setServerOfflineBanner(offline) {
  const el = document.getElementById("server-offline-banner");
  if (el) el.classList.toggle("hidden", !offline);
}

async function api(url, opts = {}) {
  const headers = new Headers(opts.headers || {});
  const method = (opts.method || "GET").toUpperCase();
  if (!["GET", "HEAD", "OPTIONS"].includes(method) && state.csrfToken) {
    headers.set("X-CSRF-Token", state.csrfToken);
  }
  let resp;
  try {
    resp = await fetch(url, { ...opts, headers, credentials: "same-origin" });
  } catch {
    setServerOfflineBanner(true);
    throw new Error("Cannot reach the local SCRFD server. Check that Start SCRFD is running.");
  }
  setServerOfflineBanner(false);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!resp.ok) {
    if (resp.status === 401 && url !== "/api/auth/login" && url !== "/api/auth/me") {
      handleSessionExpired();
    }
    throw new Error((data && data.detail) || `Request failed (HTTP ${resp.status})`);
  }
  return data;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

function initials(name) {
  const parts = String(name || "?").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

function formatTimeShort(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(11, 19);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).replace("T", " ").slice(0, 19);
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function sourceTypeLabel(st) {
  if (st === "live_camera") return "Live";
  if (st === "photo") return "Photo";
  if (st === "video_clip") return "Clip";
  return st || "Source";
}

function showToast(message, kind = "ok") {
  const stack = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.25s ease";
    setTimeout(() => el.remove(), 260);
  }, 3600);
}

function setBanner(el, message, kind = "ok") {
  if (!message) {
    el.className = "alert hidden";
    el.textContent = "";
    return;
  }
  el.className = `alert alert-${kind}`;
  el.textContent = message;
}

function isAdmin() {
  return Boolean(state.user && state.user.role === "admin");
}

function applyRoleVisibility() {
  const admin = isAdmin();
  document.querySelectorAll(".admin-only").forEach((el) => {
    el.classList.toggle("hidden", !admin);
  });
}

/* ---------- Modal Helpers ---------- */

function openModal(id) {
  const m = document.getElementById(id);
  if (!m) return;
  m.classList.remove("hidden");
  const focusable = m.querySelector("input:not([type=hidden]):not(:disabled), button:not(:disabled), select:not(:disabled)");
  if (focusable) setTimeout(() => focusable.focus(), 20);
}

function closeModal(id) {
  const m = document.getElementById(id);
  if (!m) return;
  m.classList.add("hidden");
  if (id === "register-modal") {
    stopRegWebcam();
  }
}

function openConfirmModal(title, message, okLabel, callback) {
  document.getElementById("confirm-modal-title").textContent = title;
  document.getElementById("confirm-modal-message").textContent = message;
  document.getElementById("confirm-modal-ok").textContent = okLabel || "Confirm";
  state.confirmCallback = callback;
  openModal("confirm-modal");
}

function openImageLightbox(title, src) {
  document.getElementById("image-modal-title").textContent = title || "Preview";
  document.getElementById("image-modal-img").src = src;
  openModal("image-modal");
}

/* ---------- Navigation ---------- */

function switchTab(tabName) {
  if (tabName === "settings" && !isAdmin()) return;
  if (tabName !== "settings") {
    state.lastOperatorTab = tabName;
  }
  state.activeTab = tabName;

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });

  const settingsBtn = document.getElementById("open-settings-btn");
  if (settingsBtn) {
    settingsBtn.classList.toggle("active", tabName === "settings");
  }

  if (tabName === "people") refreshPeople();
  if (tabName === "events") refreshEvents();
  if (tabName === "settings") refreshSettingsAndCameras();
}

/* ---------- Auth & Polling ---------- */

function handleSessionExpired() {
  stopPolling();
  stopRegWebcam();
  document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
  const img = document.getElementById("live-stream-img");
  if (img && img.dataset.streaming) {
    img.removeAttribute("src");
    delete img.dataset.streaming;
  }
  state.user = null;
  state.csrfToken = null;
  state.liveCamera = null;
  state.lastFacesSig = "";
  state.lastRecentSig = "";
  setServerOfflineBanner(false);
  document.getElementById("app-view").classList.add("hidden");
  document.getElementById("login-view").classList.remove("hidden");
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function initAuth() {
  try {
    const me = await api("/api/auth/me");
    if (!me.authenticated) {
      document.getElementById("login-view").classList.remove("hidden");
      document.getElementById("app-view").classList.add("hidden");
      document.getElementById("bootstrap-notice").classList.toggle("hidden", !me.needs_bootstrap);
      document.getElementById("login-username").focus();
      return;
    }
    state.user = me.user;
    state.csrfToken = me.csrf_token;
    document.getElementById("login-view").classList.add("hidden");
    document.getElementById("app-view").classList.remove("hidden");
    document.getElementById("user-badge").textContent = `${me.user.username} · ${me.user.role}`;
    applyRoleVisibility();
    await refreshInitialData();
    stopPolling();
    state.pollTimer = setInterval(pollStatus, 1000);
  } catch (err) {
    document.getElementById("login-view").classList.remove("hidden");
    setBanner(document.getElementById("login-error"), err.message, "danger");
  }
}

async function refreshInitialData() {
  await Promise.all([
    pollStatus(),
    refreshCameras(),
    refreshPeople(),
    refreshEvents(),
    isAdmin() ? refreshSettingsOnly() : Promise.resolve(),
  ]);
}

/* ---------- 1. LIVE MONITOR ---------- */

async function pollStatus() {
  if (!state.user || state.pollInFlight) return;
  state.pollInFlight = true;
  try {
    const st = await api("/api/status");
    renderLiveStatus(st);
  } catch (err) {
    console.warn("status poll:", err);
  } finally {
    state.pollInFlight = false;
  }
}

function renderLiveStatus(st) {
  const det = st.detector || {};
  const cam = st.camera || {};
  const gal = st.gallery || {};
  state.liveCamera = cam;

  // Fallback warning banner
  const fb = document.getElementById("fallback-banner");
  if (det.fallback_active) {
    fb.textContent = `GPU fallback active: running on ${det.actual_backend} (${det.actual_precision}). ${det.fallback_reason || ""}`;
    fb.classList.remove("hidden");
  } else {
    fb.classList.add("hidden");
  }

  // Stream status badges & reconnect toast
  const statusStr = cam.status || "disconnected";
  const wasReconnecting = state.prevStreamStatus === "reconnecting";
  state.prevStreamStatus = statusStr;

  const hdrChip = document.getElementById("header-live-indicator");
  const hdrLabel = document.getElementById("header-live-label");
  const hudBadge = document.getElementById("live-overlay-badge");
  const hudText = document.getElementById("live-overlay-badge-text");
  const statusTextEl = document.getElementById("live-status-text");
  const reconnOverlay = document.getElementById("reconnect-overlay");

  if (statusStr === "connected") {
    hdrChip.className = "status-chip status-live";
    hdrLabel.textContent = cam.camera_name ? `Live · ${cam.camera_name}` : "Live";
    hudBadge.className = "video-hud-badge status-live";
    hudText.textContent = cam.camera_name ? `LIVE · ${cam.camera_name}` : "LIVE";
    statusTextEl.textContent = "Connected";
    reconnOverlay.classList.add("hidden");
    if (wasReconnecting) {
      showToast("Stream reconnected", "ok");
      attachLiveStream(true);
    }
  } else if (statusStr === "reconnecting") {
    hdrChip.className = "status-chip status-reconnecting";
    hdrLabel.textContent = `Reconnecting (#${cam.reconnect_count || 1})`;
    hudBadge.className = "video-hud-badge status-reconnecting";
    hudText.textContent = `RECONNECTING · #${cam.reconnect_count || 1}`;
    statusTextEl.textContent = "Reconnecting";
    reconnOverlay.classList.remove("hidden");
    const retryNote = cam.next_retry_in_s != null ? `Retrying in ${cam.next_retry_in_s}s` : "Attempting to restore stream";
    document.getElementById("reconnect-title").textContent =
      `Connection interrupted — reconnecting (attempt #${cam.reconnect_count || 1})`;
    document.getElementById("reconnect-detail").textContent =
      `${retryNote}${cam.last_error ? ` · ${cam.last_error}` : ""}`;
  } else if (statusStr === "connecting") {
    hdrChip.className = "status-chip status-reconnecting";
    hdrLabel.textContent = "Connecting…";
    hudBadge.className = "video-hud-badge status-reconnecting";
    hudText.textContent = "CONNECTING";
    statusTextEl.textContent = "Connecting…";
    reconnOverlay.classList.add("hidden");
  } else {
    hdrChip.className = "status-chip status-idle";
    hdrLabel.textContent = "Stopped";
    hudBadge.className = "video-hud-badge status-idle";
    hudText.textContent = "Stopped";
    statusTextEl.textContent = "Stopped";
    reconnOverlay.classList.add("hidden");
  }

  // Video image attachment + fullscreen button visibility
  const img = document.getElementById("live-stream-img");
  const placeholder = document.getElementById("live-placeholder");
  const fsBtn = document.getElementById("fullscreen-stream-btn");
  const activeStream = cam.camera_id !== null && statusStr !== "disconnected";
  if (activeStream) {
    if (!img.dataset.streaming) {
      attachLiveStream(false);
    }
    img.classList.remove("hidden");
    placeholder.classList.add("hidden");
    if (fsBtn) fsBtn.classList.remove("hidden");
  } else {
    if (img.dataset.streaming) {
      img.removeAttribute("src");
      delete img.dataset.streaming;
    }
    img.classList.add("hidden");
    placeholder.classList.remove("hidden");
    if (fsBtn) fsBtn.classList.add("hidden");
  }

  // Start/Stop button states + live capture button in registration modal
  const stopBtn = document.getElementById("stop-stream-btn");
  const startBtn = document.getElementById("start-stream-btn");
  if (stopBtn) stopBtn.disabled = !activeStream;
  if (startBtn) startBtn.textContent = activeStream ? "Switch Feed" : "Start Feed";

  const liveCapBtn = document.getElementById("reg-capture-live-btn");
  if (liveCapBtn) {
    liveCapBtn.disabled = statusStr !== "connected";
    liveCapBtn.title = statusStr === "connected" ? "Capture current frame from active stream" : "Start a live stream first";
  }

  // Sync source selector to active camera if user isn't editing it
  const srcSelect = document.getElementById("live-source-select");
  if (cam.camera_id != null && srcSelect && document.activeElement !== srcSelect) {
    const opt = srcSelect.querySelector(`option[value="${cam.camera_id}"]`);
    if (opt) srcSelect.value = String(cam.camera_id);
  }

  // Compact telemetry strip with subtle health state tints
  const dispFps = Number(cam.displayed_fps || 0);
  const procFps = Number(cam.processed_fps || 0);
  const shownFps = dispFps > 0 ? dispFps : procFps;
  document.getElementById("live-displayed-fps").textContent = shownFps.toFixed(1);
  document.getElementById("live-resolution-sub").textContent = cam.frame_resolution || "—";
  document.getElementById("live-p95-ms").textContent =
    cam.processing_p95_ms != null ? `${Math.round(cam.processing_p95_ms)} ms` : "—";
  document.getElementById("live-backend-sub").textContent =
    `${det.detector_model || "500M"} · ${det.actual_precision || "FP32"}`;
  const drops = Number(cam.dropped_frames || 0);
  const dropPct = Number(cam.drop_rate_pct || 0);
  document.getElementById("live-dropped").textContent = drops > 0 ? `${drops} (${dropPct.toFixed(1)}%)` : "0";
  const reconns = Number(cam.reconnect_count || 0);
  document.getElementById("live-reconnects-sub").textContent =
    `${reconns} reconnect${reconns === 1 ? "" : "s"}`;
  document.getElementById("live-gallery-count").textContent = String(gal.identity_count ?? 0);
  document.getElementById("live-gallery-sub").textContent =
    `${gal.embedding_count ?? 0} samples · live`;

  const statusCell = statusTextEl.closest(".metric-cell");
  if (statusCell) {
    statusCell.classList.toggle("metric-ok", statusStr === "connected");
    statusCell.classList.toggle("metric-warn", statusStr === "reconnecting" || statusStr === "connecting");
  }
  const dropCell = document.getElementById("live-dropped").closest(".metric-cell");
  if (dropCell) {
    dropCell.classList.toggle("metric-warn", activeStream && dropPct >= 15);
  }

  // In-frame tracks list (diff-checked to avoid DOM thrash)
  const faces = Array.isArray(cam.latest_faces) ? cam.latest_faces : [];
  document.getElementById("in-frame-count").textContent = String(faces.length);
  const facesSig = JSON.stringify(faces.map((f) => [f.track_id, f.display_state, f.label, f.match_score, f.det_score]));
  if (facesSig !== state.lastFacesSig) {
    state.lastFacesSig = facesSig;
    renderInFrameTracks(faces);
  }

  // Recent matches panel (diff-checked)
  const recent = Array.isArray(st.recent_events) ? st.recent_events : [];
  const recentSig = JSON.stringify(recent.map((e) => [e.id, e.identity_label, e.outcome, e.occurred_at]));
  if (recentSig !== state.lastRecentSig) {
    state.lastRecentSig = recentSig;
    renderRecentMatches(recent);
  }
}

function attachLiveStream(forceRefresh) {
  const img = document.getElementById("live-stream-img");
  if (!img) return;
  if (forceRefresh || !img.dataset.streaming) {
    img.dataset.streaming = "1";
    img.src = `/api/camera/stream?t=${Date.now()}`;
  }
}

function renderInFrameTracks(faces) {
  const container = document.getElementById("live-faces-list");
  if (!faces.length) {
    container.innerHTML = `<p class="empty-inline">No faces currently in frame.</p>`;
    return;
  }
  const admin = isAdmin();
  container.innerHTML = faces.map((f) => {
    const ds = f.display_state || (f.outcome === "match" ? "match" : f.uncertain ? "checking" : "unknown");
    let badgeClass = "pill-unknown";
    let displayName = "Unknown";
    if (ds === "match") {
      badgeClass = "pill-match";
      displayName = f.label;
    } else if (ds === "checking") {
      badgeClass = "pill-checking";
      displayName = "Checking";
    }
    const scoreNum = ds === "match" && f.match_score != null ? Number(f.match_score) : Number(f.det_score || 0);
    const scorePct = Math.max(8, Math.min(100, Math.round(scoreNum * 100)));
    const scoreText =
      ds === "match" && f.match_score != null
        ? `Match ${scoreNum.toFixed(2)}`
        : `Det ${scoreNum.toFixed(2)}`;
    return `
      <div class="track-row" data-track-state="${escapeHtml(ds)}">
        <div class="track-main">
          <div class="track-title-row">
            ${f.track_id != null ? `<span class="track-id-tag mono">#${f.track_id}</span>` : ""}
            <strong>${escapeHtml(displayName)}</strong>
            <span class="pill ${badgeClass}">${escapeHtml(ds === "match" ? "Confirmed" : ds === "checking" ? "Checking" : "Unknown")}</span>
          </div>
          <span class="muted small-copy mono">${escapeHtml(scoreText)}</span>
          <div class="conf-bar" aria-hidden="true"><div class="conf-bar-fill ${ds === "match" ? "" : "conf-warn"}" style="width:${scorePct}%"></div></div>
        </div>
        ${admin && ds !== "match" ? `<button type="button" class="btn btn-secondary btn-sm" data-quick-register="1">Register</button>` : ""}
      </div>
    `;
  }).join("");
}

function renderRecentMatches(events) {
  const container = document.getElementById("recent-matches-list");
  if (!events.length) {
    container.innerHTML = `<p class="empty-inline">Match and unknown events will appear here.</p>`;
    return;
  }
  container.innerHTML = events.map((ev) => {
    const isMatch = ev.outcome === "match";
    const isUnknown = ev.outcome === "unknown";
    const pillClass = isMatch ? "pill-match" : isUnknown ? "pill-unknown" : "pill-subtle";
    const pillText = isMatch ? "Match" : isUnknown ? "Unknown" : "No Face";
    return `
      <div class="recent-row">
        <div class="recent-main">
          <div class="track-title-row">
            <strong>${escapeHtml(ev.identity_label)}</strong>
            <span class="pill ${pillClass}">${pillText}</span>
          </div>
          <span class="muted small-copy">
            ${escapeHtml(ev.source_name)}${ev.track_id != null ? ` · #${ev.track_id}` : ""}
          </span>
        </div>
        <span class="muted small-copy mono">${escapeHtml(formatTimeShort(ev.occurred_at))}</span>
      </div>
    `;
  }).join("");
}

async function refreshCameras() {
  const data = await api("/api/cameras");
  state.cameras = data.cameras || [];
  const sel = document.getElementById("live-source-select");
  const prevVal = sel.value;
  if (!state.cameras.length) {
    sel.innerHTML = `<option value="">No saved sources yet</option>`;
  } else {
    sel.innerHTML = state.cameras
      .map((c) => `<option value="${c.id}">${escapeHtml(c.name)} (${escapeHtml(c.protocol.replace("_", " "))})</option>`)
      .join("");
    const activeCamId = data.live && data.live.camera_id;
    if (activeCamId != null && state.cameras.some((c) => c.id === activeCamId)) {
      sel.value = String(activeCamId);
    } else if (prevVal && state.cameras.some((c) => String(c.id) === prevVal)) {
      sel.value = prevVal;
    }
  }
  document.getElementById("test-source-btn").disabled = !state.cameras.length;
  const editSrcBtn = document.getElementById("edit-source-btn");
  if (editSrcBtn) editSrcBtn.disabled = !state.cameras.length;
  const startBtn = document.getElementById("start-stream-btn");
  const emptyStartBtn = document.getElementById("empty-start-btn");
  if (startBtn) startBtn.disabled = !state.cameras.length;
  if (emptyStartBtn) {
    emptyStartBtn.disabled = false;
    emptyStartBtn.textContent = state.cameras.length ? "Start Selected Source" : "Connect Camera";
  }

  renderSettingsCameraList();
}

function openCameraModal(existingCam = null) {
  const form = document.getElementById("quick-source-form");
  form.reset();
  setBanner(document.getElementById("qs-feedback"), "");
  const idInput = document.getElementById("qs-camera-id");
  const titleEl = document.getElementById("add-source-title");
  const submitBtn = document.getElementById("qs-submit-btn");
  if (existingCam) {
    idInput.value = String(existingCam.id);
    document.getElementById("qs-name").value = existingCam.name || "";
    document.getElementById("qs-url").value = existingCam.url || "";
    document.getElementById("qs-protocol").value = existingCam.protocol || "http_mjpeg";
    titleEl.textContent = `Edit Camera · ${existingCam.name}`;
    const isActive = state.liveCamera && state.liveCamera.camera_id === existingCam.id && state.liveCamera.status !== "disconnected";
    submitBtn.textContent = isActive ? "Save & Reconnect" : "Save Changes";
  } else {
    idInput.value = "";
    titleEl.textContent = "Connect Camera";
    submitBtn.textContent = "Save Source";
  }
  openModal("add-source-modal");
}

async function testSelectedSource() {
  const sel = document.getElementById("live-source-select");
  const camId = Number(sel.value);
  if (!camId) return;
  const btn = document.getElementById("test-source-btn");
  const banner = document.getElementById("connection-test-banner");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> Testing…`;
  setBanner(banner, "");
  try {
    const res = await api(`/api/cameras/${camId}/test`, { method: "POST" });
    if (res.reachable) {
      setBanner(banner, `${res.camera_name || "Source"}: ${res.detail}`, "ok");
    } else {
      setBanner(banner, `${res.camera_name || "Source"}: ${res.detail}`, "danger");
    }
  } catch (err) {
    setBanner(banner, err.message, "danger");
  } finally {
    btn.disabled = !state.cameras.length;
    btn.textContent = "Test Connection";
  }
}

async function startSelectedSource(explicitId) {
  const camId = explicitId || Number(document.getElementById("live-source-select").value);
  if (!camId) {
    showToast("Add and select a stream source first.", "warn");
    return;
  }
  const btn = document.getElementById("start-stream-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Starting…";
  }
  setBanner(document.getElementById("connection-test-banner"), "");
  try {
    await api(`/api/cameras/${camId}/start`, { method: "POST" });
    const img = document.getElementById("live-stream-img");
    delete img.dataset.streaming;
    showToast("Live stream started", "ok");
    await pollStatus();
    if (state.activeTab !== "live") switchTab("live");
  } catch (err) {
    setBanner(document.getElementById("connection-test-banner"), err.message, "danger");
    showToast(err.message, "danger");
  } finally {
    if (btn) btn.disabled = !state.cameras.length;
  }
}

async function stopActiveStream() {
  const btn = document.getElementById("stop-stream-btn");
  if (btn) btn.disabled = true;
  try {
    await api("/api/cameras/stop", { method: "POST" });
    showToast("Live stream stopped", "ok");
    await pollStatus();
  } catch (err) {
    showToast(err.message, "danger");
  }
}

/* ---------- 2. PEOPLE DIRECTORY & GUIDED REGISTRATION ---------- */

async function refreshPeople() {
  const data = await api("/api/people");
  state.people = data.people || [];
  document.getElementById("nav-people-count").textContent = String(state.people.length);
  document.getElementById("people-gallery-subtitle").textContent =
    `${state.people.length} registered ${state.people.length === 1 ? "person" : "people"} · ${data.gallery_embeddings} active face samples in FAISS gallery`;
  renderPeopleGrid();
}

function renderPeopleGrid() {
  const grid = document.getElementById("people-grid");
  const query = (document.getElementById("people-search").value || "").trim().toLowerCase();
  const filtered = state.people.filter((p) => {
    if (!query) return true;
    return (
      String(p.name || "").toLowerCase().includes(query) ||
      String(p.notes || "").toLowerCase().includes(query)
    );
  });

  const admin = isAdmin();
  if (!state.people.length) {
    grid.innerHTML = `
      <div class="empty-card">
        <h2>No people registered yet</h2>
        <p class="muted">Register a person with 1–3 clear face samples. The live gallery updates immediately without restarting the stream.</p>
        ${admin ? `<button type="button" class="btn btn-primary" data-action="open-register">+ Register First Person</button>` : ""}
      </div>
    `;
    return;
  }

  if (!filtered.length) {
    grid.innerHTML = `
      <div class="empty-card">
        <h2>No matching people</h2>
        <p class="muted">No registered people match "${escapeHtml(query)}".</p>
        <button type="button" class="btn btn-ghost" data-action="clear-people-search">Clear Search</button>
      </div>
    `;
    return;
  }

  grid.innerHTML = filtered.map((p) => {
    const mon = escapeHtml(initials(p.name));
    const avatarHtml = p.avatar_url
      ? `<img class="avatar" src="${escapeHtml(p.avatar_url)}" alt="${escapeHtml(p.name)}" loading="lazy" onerror="this.outerHTML='<div class=&quot;avatar&quot; aria-hidden=&quot;true&quot;>${mon}</div>'" />`
      : `<div class="avatar" aria-hidden="true">${mon}</div>`;
    const sampleBadge = p.sample_count > 0
      ? `<span class="pill pill-match">${p.sample_count} sample${p.sample_count === 1 ? "" : "s"}</span>`
      : `<span class="pill pill-warn">No samples</span>`;
    return `
      <article class="person-card" data-person-id="${p.id}">
        <div class="person-card-top">
          ${avatarHtml}
          <div class="person-meta">
            <strong>${escapeHtml(p.name)}</strong>
            <span class="muted small-copy">${escapeHtml(p.notes || "Registered identity")}</span>
          </div>
          ${sampleBadge}
        </div>
        <div class="person-card-foot">
          <span class="muted small-copy">Updated ${escapeHtml(formatDateTime(p.updated_at))}</span>
          ${admin ? `
            <div class="row-actions">
              <button type="button" class="btn btn-secondary btn-sm" data-person-action="add-samples" data-person-id="${p.id}">+ Samples</button>
              <button type="button" class="btn btn-ghost btn-sm" data-person-action="manage" data-person-id="${p.id}">Manage</button>
            </div>
          ` : ""}
        </div>
      </article>
    `;
  }).join("");
}

function openRegisterWizard(existingPerson = null, opts = {}) {
  stopRegWebcam();
  state.reg = {
    mode: existingPerson ? "existing" : "new",
    workflow: "manual", // "manual" | "smart"
    smartApplied: false,
    smartBusy: false,
    smartSummary: "",
    personId: existingPerson ? existingPerson.id : null,
    name: existingPerson ? existingPerson.name : "",
    notes: existingPerson ? existingPerson.notes || "" : "",
    autoCaptureLive: Boolean(opts && opts.autoCaptureLive),
    samples: [],
    pendingPicker: null,
    pickerQueue: [],
    webcamStream: null,
  };

  document.getElementById("reg-name").value = state.reg.name;
  document.getElementById("reg-notes").value = state.reg.notes;
  setBanner(document.getElementById("reg-step1-error"), "");
  setBanner(document.getElementById("reg-step2-error"), "");
  clearFacePicker(true);
  document.getElementById("reg-file-input").value = "";

  const stepper = document.getElementById("reg-stepper");
  if (stepper) stepper.classList.toggle("hidden", Boolean(existingPerson));

  if (existingPerson) {
    document.getElementById("register-step-label").textContent = "Add Face Samples";
    document.getElementById("register-modal-title").textContent = `Add Samples · ${existingPerson.name}`;
    showRegStep(2);
  } else {
    document.getElementById("register-step-label").textContent = "Step 1 of 2 · Identity";
    document.getElementById("register-modal-title").textContent = "Register Person";
    showRegStep(1);
  }
  renderRegSamples();
  updateRegWorkflowUI();
  openModal("register-modal");
}

function setRegWorkflow(workflow) {
  state.reg.workflow = workflow === "smart" ? "smart" : "manual";
  state.reg.smartApplied = false;
  state.reg.smartSummary = "";
  state.reg.samples.forEach((s) => {
    if (s.status === "valid") {
      s.selected = true;
      s.smartRank = null;
      s.smartReason = null;
      s.manualOverride = false;
    }
  });
  updateRegWorkflowUI();
  renderRegSamples();
}

function updateRegWorkflowUI() {
  const isSmart = state.reg.workflow === "smart";
  const btnManual = document.getElementById("reg-mode-manual");
  const btnSmart = document.getElementById("reg-mode-smart");
  const hint = document.getElementById("reg-mode-hint");
  const smartPanel = document.getElementById("reg-smart-panel");
  if (btnManual) {
    btnManual.classList.toggle("active", !isSmart);
    btnManual.setAttribute("aria-selected", String(!isSmart));
  }
  if (btnSmart) {
    btnSmart.classList.toggle("active", isSmart);
    btnSmart.setAttribute("aria-selected", String(isSmart));
  }
  if (hint) {
    hint.textContent = isSmart
      ? "Collect 5–10 candidates and automatically pick the best 3."
      : "Save every valid face photo you add.";
  }
  if (smartPanel) {
    smartPanel.classList.toggle("hidden", !isSmart);
  }
}

function invalidateSmartSelectionIfNeeded() {
  if (state.reg.workflow === "smart" && state.reg.smartApplied) {
    state.reg.smartApplied = false;
    state.reg.smartSummary = "Candidates changed — click Select Best 3 to refresh recommendations.";
    state.reg.samples.forEach((s) => {
      if (s.status === "valid") {
        s.selected = true;
        s.smartRank = null;
        s.smartReason = null;
        s.manualOverride = false;
      }
    });
  }
}

async function runSmartSelectBest() {
  const valid = state.reg.samples.filter((s) => s.status === "valid" && s.token);
  if (valid.length < 2 || state.reg.smartBusy) return;
  const errEl = document.getElementById("reg-step2-error");
  setBanner(errEl, "");
  state.reg.smartBusy = true;
  renderRegSamples();
  try {
    const res = await api("/api/enroll/select-best", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_tokens: valid.map((s) => s.token),
        k: 3,
        person_id: state.reg.personId,
      }),
    });
    const byTok = new Map((res.decisions || []).map((d) => [d.sample_token, d]));
    valid.forEach((s) => {
      const dec = byTok.get(s.token);
      if (dec) {
        s.selected = Boolean(dec.selected);
        s.smartRank = dec.rank || null;
        s.smartReason = dec.reason || "";
        s.manualOverride = false;
      }
    });
    state.reg.smartApplied = true;
    const selCount = (res.selected_tokens || []).length;
    const exclCount = (res.unselected_tokens || []).length;
    const red = res.stats && res.stats.skipped_redundant ? res.stats.skipped_redundant : 0;
    const lowq = res.stats && res.stats.skipped_low_quality ? res.stats.skipped_low_quality : 0;
    const notes = [];
    if (red) notes.push(`${red} near-duplicate`);
    if (lowq) notes.push(`${lowq} lower-quality`);
    state.reg.smartSummary = `Selected best ${selCount} of ${valid.length} candidates` +
      (exclCount ? ` (${notes.length ? notes.join(", ") : `${exclCount} excluded`})` : "") +
      ". Review or toggle any card before saving.";
  } catch (err) {
    setBanner(errEl, err.message || "Smart selection failed.", "danger");
  } finally {
    state.reg.smartBusy = false;
    renderRegSamples();
  }
}

function showRegStep(stepNum) {
  const s1 = document.getElementById("reg-step-1");
  const s2 = document.getElementById("reg-step-2");
  const backBtn = document.getElementById("reg-back-btn");
  const nextBtn = document.getElementById("reg-next-btn");
  const saveBtn = document.getElementById("reg-save-btn");
  const ind1 = document.getElementById("reg-step-ind-1");
  const ind2 = document.getElementById("reg-step-ind-2");

  if (stepNum === 1) {
    s1.classList.remove("hidden");
    s2.classList.add("hidden");
    backBtn.classList.add("hidden");
    nextBtn.classList.remove("hidden");
    saveBtn.classList.add("hidden");
    if (ind1 && ind2) {
      ind1.className = "wizard-step active";
      ind2.className = "wizard-step";
    }
    document.getElementById("register-step-label").textContent = "Step 1 of 2 · Identity";
    document.getElementById("register-modal-title").textContent = "Register Person";
  } else {
    s1.classList.add("hidden");
    s2.classList.remove("hidden");
    backBtn.classList.toggle("hidden", state.reg.mode === "existing");
    nextBtn.classList.add("hidden");
    saveBtn.classList.remove("hidden");
    if (ind1 && ind2) {
      ind1.className = "wizard-step done";
      ind2.className = "wizard-step active";
    }
    if (state.reg.mode === "new") {
      document.getElementById("register-step-label").textContent = `Step 2 of 2 · Face Samples for ${state.reg.name}`;
      document.getElementById("register-modal-title").textContent = `Add Face Samples · ${state.reg.name}`;
    }
    const liveCapBtn = document.getElementById("reg-capture-live-btn");
    const liveReady = state.liveCamera && state.liveCamera.status === "connected";
    liveCapBtn.disabled = !liveReady;
  }
}

function handleRegStep1Next() {
  const name = document.getElementById("reg-name").value.trim();
  const notes = document.getElementById("reg-notes").value.trim();
  const errEl = document.getElementById("reg-step1-error");
  if (!name) {
    setBanner(errEl, "Please enter a name for this person.", "danger");
    document.getElementById("reg-name").focus();
    return;
  }
  if (name === "Unknown" || name === "No face") {
    setBanner(errEl, `"${name}" is a reserved system label. Choose a different name.`, "danger");
    return;
  }
  const dup = state.people.find((p) => p.name.toLowerCase() === name.toLowerCase());
  if (dup) {
    setBanner(errEl, `"${dup.name}" is already registered. Use "+ Samples" on their card to add more photos.`, "warn");
    return;
  }
  setBanner(errEl, "");
  state.reg.name = name;
  state.reg.notes = notes;
  showRegStep(2);
  if (state.reg.autoCaptureLive && state.liveCamera && state.liveCamera.status === "connected") {
    state.reg.autoCaptureLive = false;
    previewLiveCameraSample();
  }
}

function clearFacePicker(clearQueue = false) {
  state.reg.pendingPicker = null;
  if (clearQueue) {
    state.reg.pickerQueue = [];
  }
  if (!clearQueue && state.reg.pickerQueue && state.reg.pickerQueue.length > 0) {
    const nextItem = state.reg.pickerQueue.shift();
    showFacePicker(nextItem.sourceLabel, nextItem.previewJpeg, nextItem.candidates, nextItem.message, true);
    return;
  }
  const box = document.getElementById("reg-picker-box");
  if (box) box.classList.add("hidden");
  const grid = document.getElementById("reg-picker-grid");
  if (grid) grid.innerHTML = "";
}

function showFacePicker(sourceLabel, previewJpeg, candidates, message, fromQueue = false) {
  if (!fromQueue && state.reg.pendingPicker) {
    state.reg.pickerQueue.push({ sourceLabel, previewJpeg, candidates, message });
    return;
  }
  state.reg.pendingPicker = { sourceLabel, candidates };
  const qNote = state.reg.pickerQueue.length ? ` (${state.reg.pickerQueue.length} more queued)` : "";
  document.getElementById("reg-picker-title").textContent =
    `${candidates.length} faces detected — select ${state.reg.name || "the right person"}${qNote}`;
  document.getElementById("reg-picker-hint").textContent =
    message || "Click the face that belongs to this person, or dismiss and capture a single-face frame.";
  document.getElementById("reg-picker-preview").src = previewJpeg;
  document.getElementById("reg-picker-grid").innerHTML = candidates.map((c, idx) => {
    const q = c.quality || null;
    const qBadge = q
      ? `<span class="pill ${q.status === "good" ? "pill-match" : "pill-warn"}">${escapeHtml(q.headline || "Good sample")}</span>`
      : "";
    return `
      <button type="button" class="face-picker-option" data-pick-candidate="${idx}">
        <img src="${c.aligned_crop_jpeg}" alt="Candidate face #${c.index}" />
        <strong>Pick Face #${c.index}</strong>
        ${qBadge}
        <span class="muted small-copy mono">det ${Number(c.det_score || 0).toFixed(2)} · ${c.face_size_px[0]}×${c.face_size_px[1]}px</span>
      </button>
    `;
  }).join("");
  document.getElementById("reg-picker-box").classList.remove("hidden");
}

function appendRegQualityContext(fd) {
  if (state.reg.personId != null) {
    fd.append("person_id", String(state.reg.personId));
  }
  state.reg.samples
    .filter((s) => s.status === "valid" && s.token)
    .forEach((s) => fd.append("staged_tokens", s.token));
}

async function previewAndStageFile(file, customLabel) {
  const id = `s_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const entry = {
    id,
    label: customLabel || file.name || "Captured photo",
    status: "checking",
    token: null,
    crop: null,
    detScore: null,
    sizePx: null,
    quality: null,
    reason: null,
  };
  state.reg.samples.push(entry);
  renderRegSamples();

  const fd = new FormData();
  fd.append("source", "upload");
  fd.append("allow_multi_select", "true");
  appendRegQualityContext(fd);
  fd.append("file", file, file.name || "capture.jpg");
  try {
    const res = await api("/api/enroll/preview", { method: "POST", body: fd });
    if (res.selection_required && Array.isArray(res.candidates) && res.candidates.length > 1) {
      state.reg.samples = state.reg.samples.filter((s) => s.id !== id);
      showFacePicker(entry.label, res.preview_jpeg, res.candidates, res.message);
    } else {
      entry.status = "valid";
      entry.token = res.sample_token;
      entry.crop = res.aligned_crop_jpeg;
      entry.detScore = res.det_score;
      entry.sizePx = res.face_size_px;
      entry.quality = res.quality || null;
      entry.selected = true;
      entry.smartRank = null;
      entry.smartReason = null;
      entry.manualOverride = false;
      invalidateSmartSelectionIfNeeded();
    }
  } catch (err) {
    entry.status = "rejected";
    entry.reason = err.message || "Face check failed.";
  }
  renderRegSamples();
}

async function previewLiveCameraSample() {
  const id = `s_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const entry = {
    id,
    label: `Live capture (${formatTimeShort(new Date().toISOString())})`,
    status: "checking",
    token: null,
    crop: null,
    detScore: null,
    sizePx: null,
    quality: null,
    reason: null,
  };
  state.reg.samples.push(entry);
  renderRegSamples();

  const fd = new FormData();
  fd.append("source", "live_camera");
  fd.append("allow_multi_select", "true");
  appendRegQualityContext(fd);
  try {
    const res = await api("/api/enroll/preview", { method: "POST", body: fd });
    if (res.selection_required && Array.isArray(res.candidates) && res.candidates.length > 1) {
      state.reg.samples = state.reg.samples.filter((s) => s.id !== id);
      showFacePicker(entry.label, res.preview_jpeg, res.candidates, res.message);
    } else {
      entry.status = "valid";
      entry.token = res.sample_token;
      entry.crop = res.aligned_crop_jpeg;
      entry.detScore = res.det_score;
      entry.sizePx = res.face_size_px;
      entry.quality = res.quality || null;
      entry.selected = true;
      entry.smartRank = null;
      entry.smartReason = null;
      entry.manualOverride = false;
      invalidateSmartSelectionIfNeeded();
    }
  } catch (err) {
    entry.status = "rejected";
    entry.reason = err.message || "Could not capture a valid face from the live stream.";
  }
  renderRegSamples();
}

async function startRegWebcam() {
  const box = document.getElementById("reg-webcam-box");
  const video = document.getElementById("reg-webcam-video");
  const errEl = document.getElementById("reg-step2-error");
  setBanner(errEl, "");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setBanner(errEl, "Browser camera access requires HTTPS or localhost and a connected camera.", "warn");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 } }, audio: false });
    state.reg.webcamStream = stream;
    video.srcObject = stream;
    box.classList.remove("hidden");
  } catch (err) {
    setBanner(errEl, `Unable to open browser camera: ${err.message}`, "danger");
  }
}

function stopRegWebcam() {
  if (state.reg.webcamStream) {
    state.reg.webcamStream.getTracks().forEach((t) => t.stop());
    state.reg.webcamStream = null;
  }
  const box = document.getElementById("reg-webcam-box");
  const video = document.getElementById("reg-webcam-video");
  if (video) video.srcObject = null;
  if (box) box.classList.add("hidden");
}

function snapRegWebcam() {
  const video = document.getElementById("reg-webcam-video");
  if (!video || !video.videoWidth) return;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (blob) {
      previewAndStageFile(new File([blob], "camera_snap.jpg", { type: "image/jpeg" }), "Camera snapshot");
    }
  }, "image/jpeg", 0.92);
}

function renderRegSamples() {
  const list = document.getElementById("reg-samples-list");
  const valid = state.reg.samples.filter((s) => s.status === "valid");
  const selectedValid = valid.filter((s) => s.selected !== false);
  const rejected = state.reg.samples.filter((s) => s.status === "rejected");
  const checking = state.reg.samples.filter((s) => s.status === "checking");
  const isSmart = state.reg.workflow === "smart";

  const target = isSmart ? 6 : 3;
  const pct = Math.min(100, Math.round((valid.length / target) * 100));
  document.getElementById("reg-progress-fill").style.width = `${pct}%`;
  document.getElementById("reg-progress-text").textContent = isSmart
    ? `${valid.length} candidate${valid.length === 1 ? "" : "s"} collected (5–10 recommended for Smart Enrollment)`
    : `${valid.length} of ${target} recommended samples ready`;
  const pill = document.getElementById("reg-progress-pill");
  if (checking.length > 0) {
    pill.className = "pill pill-checking";
    pill.textContent = `Checking ${checking.length}…`;
  } else if (isSmart && state.reg.smartApplied) {
    pill.className = "pill pill-match";
    pill.textContent = `${selectedValid.length} selected for gallery`;
  } else if (valid.length >= 1) {
    pill.className = "pill pill-match";
    pill.textContent = isSmart
      ? (valid.length >= 5 ? "Ready for Select Best 3" : "Add more angles or select now")
      : (valid.length >= target ? "Great coverage · Ready" : "Ready to save");
  } else {
    pill.className = "pill pill-subtle";
    pill.textContent = "Add at least 1 valid sample";
  }

  const smartBtn = document.getElementById("reg-smart-select-btn");
  const smartSummary = document.getElementById("reg-smart-summary");
  if (smartBtn) {
    smartBtn.disabled = state.reg.smartBusy || checking.length > 0 || valid.length < 2;
    smartBtn.textContent = state.reg.smartBusy ? "Selecting…" : "Select Best 3";
  }
  if (smartSummary) {
    smartSummary.textContent =
      state.reg.smartSummary ||
      (valid.length < 2
        ? "Collect 5–10 candidate photos from varied angles, then click Select Best 3."
        : `${valid.length} valid candidates staged — click Select Best 3 to pick the highest-utility trio.`);
  }

  document.getElementById("reg-checked-summary").textContent =
    state.reg.samples.length
      ? isSmart && state.reg.smartApplied
        ? `${selectedValid.length} selected · ${valid.length - selectedValid.length} excluded · ${rejected.length} rejected`
        : `${valid.length} valid · ${rejected.length} rejected`
      : "";

  const saveCount = isSmart ? selectedValid.length : valid.length;
  const saveBtn = document.getElementById("reg-save-btn");
  saveBtn.disabled = saveCount === 0 || checking.length > 0 || state.reg.smartBusy;
  saveBtn.textContent =
    state.reg.mode === "existing"
      ? `Save ${saveCount || ""} Sample${saveCount === 1 ? "" : "s"}`
      : `Register & Activate (${saveCount})`;

  if (!state.reg.samples.length) {
    list.innerHTML = `<p class="empty-inline">Upload photos or capture a frame to preview detected faces here.</p>`;
    return;
  }

  const orderedSamples = (isSmart && state.reg.smartApplied)
    ? [...state.reg.samples].sort((a, b) => {
        const sa = a.status === "valid" && a.selected !== false ? 0 : 1;
        const sb = b.status === "valid" && b.selected !== false ? 0 : 1;
        if (sa !== sb) return sa - sb;
        const ra = a.smartRank || 99;
        const rb = b.smartRank || 99;
        return ra - rb;
      })
    : state.reg.samples;

  list.innerHTML = orderedSamples.map((s) => {
    if (s.status === "checking") {
      return `
        <div class="sample-item">
          <div class="track-title-row">
            <span class="spinner" aria-hidden="true"></span>
            <strong class="small-copy">${escapeHtml(s.label)}</strong>
          </div>
          <span class="muted small-copy">Detecting face…</span>
        </div>
      `;
    }
    if (s.status === "valid") {
      const dims = Array.isArray(s.sizePx) ? `${s.sizePx[0]}×${s.sizePx[1]}px` : "";
      const q = s.quality || null;
      const isWarn = q && q.status === "warning";
      const badgeClass = isWarn ? "pill-warn" : "pill-match";
      const badgeLabel = q && q.headline ? q.headline : "Good sample";
      const qPct = q && typeof q.quality_score === "number" ? ` · Q ${Math.round(q.quality_score * 100)}%` : "";
      const isSelected = s.selected !== false;
      const showSmartState = isSmart && state.reg.smartApplied;
      const smartClass = showSmartState
        ? (isSelected ? "sample-item-selected" : "sample-item-unselected")
        : (isWarn ? "sample-item-warn" : "");
      const smartHeadHtml = showSmartState
        ? `
          <div class="sample-smart-head">
            <span class="pill ${isSelected ? "pill-match" : "pill-subtle"}">
              ${isSelected ? (s.smartRank && !s.manualOverride ? `Selected #${s.smartRank}` : "Selected (Manual)") : "Excluded"}
            </span>
            <button type="button" class="btn-link" data-toggle-select="${escapeHtml(s.id)}">
              ${isSelected ? "Exclude" : "Include"}
            </button>
          </div>
        `
        : "";
      const smartReasonHtml = showSmartState && s.smartReason
        ? `<div class="sample-smart-reason">${escapeHtml(s.smartReason)}</div>`
        : "";
      const extraTips = !showSmartState && q && isWarn && Array.isArray(q.feedback) && q.feedback.length > 1
        ? `<div class="muted small-copy">${escapeHtml(q.feedback.join(" · "))}</div>`
        : "";
      return `
        <div class="sample-item sample-item-valid ${smartClass}" data-sample-status="valid" data-sample-selected="${isSelected ? "true" : "false"}">
          ${smartHeadHtml}
          <div class="sample-crop-row">
            <img class="sample-crop-img" src="${s.crop}" alt="Detected face preview" />
            <div class="person-meta">
              <span class="pill ${badgeClass}">${escapeHtml(badgeLabel)}</span>
              <span class="muted small-copy mono">det ${Number(s.detScore || 0).toFixed(2)}${dims ? ` · ${dims}` : ""}${qPct}</span>
              ${extraTips}
            </div>
          </div>
          ${smartReasonHtml}
          <div class="panel-head">
            <span class="muted small-copy">${escapeHtml(s.label)}</span>
            <button type="button" class="btn-link" data-remove-staged="${escapeHtml(s.id)}">Remove</button>
          </div>
        </div>
      `;
    }
    return `
      <div class="sample-item sample-item-rejected" data-sample-status="rejected">
        <div class="panel-head">
          <span class="pill pill-unknown">Rejected</span>
          <button type="button" class="btn-link" data-remove-staged="${escapeHtml(s.id)}">Dismiss</button>
        </div>
        <strong class="small-copy">${escapeHtml(s.label)}</strong>
        <div class="sample-reason">${escapeHtml(s.reason)}</div>
      </div>
    `;
  }).join("");
}

async function saveRegistration() {
  const allValid = state.reg.samples.filter((s) => s.status === "valid" && s.token);
  const toSave = state.reg.workflow === "smart"
    ? allValid.filter((s) => s.selected !== false)
    : allValid;
  const toDiscard = allValid.filter((s) => !toSave.includes(s));
  if (!toSave.length) return;
  const saveBtn = document.getElementById("reg-save-btn");
  const errEl = document.getElementById("reg-step2-error");
  setBanner(errEl, "");
  saveBtn.disabled = true;
  saveBtn.innerHTML = `<span class="spinner" aria-hidden="true"></span> Saving…`;

  let createdPersonId = null;
  try {
    let targetPersonId = state.reg.personId;
    if (state.reg.mode === "new") {
      const pResp = await api("/api/people", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: state.reg.name, notes: state.reg.notes }),
      });
      targetPersonId = pResp.person.id;
      createdPersonId = targetPersonId;
    }

    const fd = new FormData();
    toSave.forEach((s) => fd.append("sample_tokens", s.token));
    toDiscard.forEach((s) => fd.append("discard_tokens", s.token));
    await api(`/api/people/${targetPersonId}/samples`, { method: "POST", body: fd });

    closeModal("register-modal");
    showToast(
      state.reg.mode === "new"
        ? `Registered ${state.reg.name} (${toSave.length} sample${toSave.length === 1 ? "" : "s"}) — live gallery updated`
        : `Added ${toSave.length} sample${toSave.length === 1 ? "" : "s"} to ${state.reg.name} — live gallery updated`,
      "ok"
    );
    await Promise.all([refreshPeople(), pollStatus()]);
  } catch (err) {
    // Roll back newly created empty person if sample persistence failed
    if (createdPersonId != null) {
      try {
        await api(`/api/people/${createdPersonId}`, { method: "DELETE" });
      } catch {
        // ignore rollback error
      }
    }
    setBanner(errEl, err.message, "danger");
    saveBtn.disabled = false;
    renderRegSamples();
  }
}

async function openPersonDetailModal(personId) {
  try {
    const data = await api(`/api/people/${personId}`);
    const p = data.person;
    document.getElementById("person-detail-title").textContent = p.name;
    document.getElementById("edit-person-id").value = String(p.id);
    document.getElementById("edit-person-name").value = p.name;
    document.getElementById("edit-person-notes").value = p.notes || "";
    setBanner(document.getElementById("edit-person-error"), "");

    const grid = document.getElementById("detail-samples-grid");
    if (!p.samples || !p.samples.length) {
      grid.innerHTML = `<p class="empty-inline">No samples saved yet.</p>`;
    } else {
      grid.innerHTML = p.samples.map((s) => `
        <div class="saved-sample-card">
          <img src="${escapeHtml(s.image_url)}" alt="Saved face sample" />
          <span class="muted small-copy mono">det ${Number(s.det_score || 0).toFixed(2)}</span>
          <button type="button" class="btn-link" data-delete-sample="${s.id}" data-person-id="${p.id}">Remove</button>
        </div>
      `).join("");
    }
    openModal("person-detail-modal");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

/* ---------- 3. PHOTOS & CLIPS ---------- */

function bindDropzone(dropzoneId, inputId, labelId, onFiles) {
  const dz = document.getElementById(dropzoneId);
  const inp = document.getElementById(inputId);
  if (!dz || !inp) return;

  const updateLabel = (files) => {
    const lbl = document.getElementById(labelId);
    if (lbl && files && files.length) {
      lbl.textContent = files.length === 1 ? files[0].name : `${files.length} files selected`;
    }
  };

  inp.addEventListener("change", () => {
    updateLabel(inp.files);
    if (onFiles && inp.files.length) onFiles(inp.files);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
    });
  });
  dz.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return;
    if (onFiles) {
      onFiles(files);
    } else {
      inp.files = files;
      updateLabel(files);
    }
  });
}

async function handlePhotoAnalyze(e) {
  e.preventDefault();
  const file = document.getElementById("photo-file").files[0];
  const out = document.getElementById("photo-result");
  if (!file) {
    out.innerHTML = `<div class="alert alert-warn">Please select or drop a photo first.</div>`;
    return;
  }
  const btn = document.getElementById("photo-submit-btn");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> Analyzing…`;
  out.innerHTML = `<div class="alert">Running SCRFD detection and gallery matching…</div>`;

  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await api("/api/analyze/photo", { method: "POST", body: fd });
    const facesHtml = r.faces.length
      ? r.faces.map((f) => {
          const isMatch = f.outcome === "match";
          return `
            <div class="track-row">
              <div class="track-title-row">
                <strong>${escapeHtml(f.label)}</strong>
                <span class="pill ${isMatch ? "pill-match" : "pill-unknown"}">${isMatch ? "Match" : "Unknown"}</span>
              </div>
              <span class="muted small-copy mono">
                ${f.match_score != null ? `sim ${Number(f.match_score).toFixed(2)} · ` : ""}det ${Number(f.det_score).toFixed(2)}
              </span>
            </div>
          `;
        }).join("")
      : `<p class="empty-inline">No faces detected in this photo.</p>`;

    out.innerHTML = `
      <img class="result-preview-img" src="${r.annotated_preview}" alt="Annotated photo result" data-lightbox-title="${escapeHtml(r.source_name)}" />
      <div class="panel-head">
        <span class="muted small-copy">${r.face_count} face${r.face_count === 1 ? "" : "s"} detected</span>
        <span class="muted small-copy mono">${r.total_ms} ms · ${escapeHtml(r.backend_used)}</span>
      </div>
      <div class="stack-xs">${facesHtml}</div>
    `;
    refreshEvents();
  } catch (err) {
    out.innerHTML = `<div class="alert alert-danger" role="alert">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Photo";
  }
}

async function handleVideoAnalyze(e) {
  e.preventDefault();
  const file = document.getElementById("video-file").files[0];
  const out = document.getElementById("video-result");
  if (!file) {
    out.innerHTML = `<div class="alert alert-warn">Please select or drop a video clip first.</div>`;
    return;
  }
  const btn = document.getElementById("video-submit-btn");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> Analyzing Clip…`;
  out.innerHTML = `<div class="alert">Processing recorded clip frames on CPU…</div>`;

  const fd = new FormData();
  fd.append("file", file);
  fd.append("frame_step", document.getElementById("video-frame-step").value || "1");
  fd.append("save_annotated", "true");
  try {
    const r = await api("/api/analyze/video", { method: "POST", body: fd });
    const keyframes = Array.isArray(r.keyframe_previews) ? r.keyframe_previews : [];
    const mainPreview = (keyframes[0] && keyframes[0].preview_jpeg) || r.preview_jpeg || "";

    const kfStrip = keyframes.length
      ? `
        <div>
          <span class="metric-label">Annotated Keyframes (${keyframes.length}) — click to inspect</span>
          <div class="keyframe-strip">
            ${keyframes.map((kf, idx) => `
              <button type="button" class="keyframe-btn ${idx === 0 ? "active" : ""}" data-kf-src="${kf.preview_jpeg}">
                <img src="${kf.preview_jpeg}" alt="Frame at ${kf.timestamp_s}s" />
                <span class="mono">${kf.timestamp_s}s · ${escapeHtml((kf.labels || []).join(", "))}</span>
              </button>
            `).join("")}
          </div>
        </div>
      `
      : "";

    const uniqueNames = Array.from(
      new Set((r.timeline || []).flatMap((t) => (t.faces || []).map((f) => f.label)))
    );

    out.innerHTML = `
      ${mainPreview ? `<img id="clip-main-preview" class="result-preview-img" src="${mainPreview}" alt="Annotated clip preview" data-lightbox-title="${escapeHtml(r.source_name)}" />` : ""}
      <div class="panel-head">
        <span class="muted small-copy">
          ${r.processed_frames} frames · ${r.face_frames} with faces · ${r.wall_clock_fps} FPS (p95 ${r.e2e_p95_ms} ms)
        </span>
        ${r.annotated_video_url ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(r.annotated_video_url)}" download>Download Annotated MP4</a>` : ""}
      </div>
      <div class="track-title-row">
        ${uniqueNames.length
          ? uniqueNames.map((n) => `<span class="pill ${n === "Unknown" ? "pill-unknown" : "pill-match"}">${escapeHtml(n)}</span>`).join("")
          : `<span class="pill pill-subtle">No faces found</span>`}
      </div>
      ${kfStrip}
    `;
    refreshEvents();
  } catch (err) {
    out.innerHTML = `<div class="alert alert-danger" role="alert">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Clip";
  }
}

/* ---------- 4. EVENT HISTORY ---------- */

async function refreshEvents() {
  const params = new URLSearchParams();
  const search = (document.getElementById("filter-search").value || "").trim();
  const src = document.getElementById("filter-source").value;
  const out = document.getElementById("filter-outcome").value;
  const rev = document.getElementById("filter-review").value;
  if (search) params.set("search", search);
  if (src) params.set("source_type", src);
  if (out) params.set("outcome", out);
  if (rev) params.set("review_status", rev);
  params.set("limit", "100");

  const tbody = document.getElementById("events-tbody");
  try {
    const data = await api(`/api/events?${params.toString()}`);
    if (!data.events.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted">No events match your current filters.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.events.map((ev) => {
      const outcomeClass = ev.outcome === "match" ? "pill-match" : ev.outcome === "unknown" ? "pill-unknown" : "pill-subtle";
      const revClass = ev.review_status === "confirmed" ? "pill-ok" : ev.review_status === "dismissed" ? "pill-danger" : "pill-subtle";
      return `
        <tr>
          <td>
            <div class="track-title-row">
              <strong>${escapeHtml(ev.identity_label)}</strong>
              <span class="pill ${outcomeClass}">${escapeHtml(ev.outcome === "match" ? "Match" : ev.outcome === "unknown" ? "Unknown" : "No Face")}</span>
              ${ev.track_id != null ? `<span class="track-id-tag mono">#${ev.track_id}</span>` : ""}
            </div>
          </td>
          <td>
            <div class="mono">${escapeHtml(formatDateTime(ev.occurred_at))}</div>
            ${ev.clip_timestamp_s != null ? `<small class="muted mono">clip @ ${ev.clip_timestamp_s}s</small>` : ""}
          </td>
          <td>
            <div>${escapeHtml(ev.source_name)}</div>
            <small class="muted">${escapeHtml(sourceTypeLabel(ev.source_type))}</small>
          </td>
          <td class="mono">
            ${ev.match_score != null ? `sim ${Number(ev.match_score).toFixed(2)}` : "—"}
            <br /><small class="muted">det ${ev.det_score != null ? Number(ev.det_score).toFixed(2) : "—"}</small>
          </td>
          <td>
            <span class="pill ${revClass}">${escapeHtml(ev.review_status)}</span>
            ${ev.reviewed_by ? `<br /><small class="muted">by ${escapeHtml(ev.reviewed_by)}</small>` : ""}
          </td>
          <td class="col-actions">
            <div class="row-actions">
              <button type="button" class="btn btn-secondary btn-sm" data-review-id="${ev.id}" data-review-status="confirmed">Confirm</button>
              <button type="button" class="btn btn-ghost btn-sm" data-review-id="${ev.id}" data-review-status="dismissed">Dismiss</button>
              ${ev.has_snapshot ? `<button type="button" class="btn btn-ghost btn-sm" data-snap-url="/api/events/${ev.id}/snapshot" data-snap-title="${escapeHtml(ev.identity_label)}">Snap</button>` : ""}
            </div>
          </td>
        </tr>
      `;
    }).join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="alert alert-danger">${escapeHtml(err.message)}</td></tr>`;
  }
}

/* ---------- 5. ADVANCED SETTINGS (ADMIN) ---------- */

function renderSettingsCameraList() {
  const box = document.getElementById("camera-list");
  if (!box) return;
  if (!state.cameras.length) {
    box.innerHTML = `<p class="empty-inline">No saved stream sources yet.</p>`;
    return;
  }
  box.innerHTML = state.cameras.map((c) => `
    <div class="source-item">
      <div class="person-meta">
        <strong>${escapeHtml(c.name)}</strong>
        <span class="muted small-copy mono">${escapeHtml(c.protocol)} · ${escapeHtml(c.url)}</span>
      </div>
      <div class="row-actions">
        <button type="button" class="btn btn-ghost btn-sm" data-cam-action="edit" data-cam-id="${c.id}">Edit</button>
        <button type="button" class="btn btn-secondary btn-sm" data-cam-action="test" data-cam-id="${c.id}">Test</button>
        <button type="button" class="btn btn-primary btn-sm" data-cam-action="start" data-cam-id="${c.id}">Start</button>
        <button type="button" class="btn btn-danger-outline btn-sm" data-cam-action="delete" data-cam-id="${c.id}">Delete</button>
      </div>
    </div>
  `).join("");
}

async function refreshSettingsOnly() {
  if (!isAdmin()) return;
  const [sData, uData] = await Promise.all([api("/api/settings"), api("/api/users")]);
  const s = sData.settings;
  document.getElementById("settings-backend-pill").textContent =
    `${sData.detector.actual_backend} · ${sData.detector.actual_precision}`;
  document.getElementById("set-backend").value = s.detector_backend;
  document.getElementById("set-input-size").value = s.detector_input_size || "640x384";
  document.getElementById("set-cadence").value = String(s.live_embed_cadence || 3);
  document.getElementById("set-preset").value = s.preset;
  document.getElementById("set-det-thresh").value = s.det_conf_thresh;
  document.getElementById("set-match-thresh").value = s.match_thresh;
  document.getElementById("set-cooldown").value = s.event_cooldown_s;
  document.getElementById("set-max-dur").value = s.max_clip_duration_s;
  document.getElementById("set-store-snapshots").checked = Boolean(s.store_snapshots);
  document.getElementById("set-ret-days").value = s.snapshot_retention_days;
  document.getElementById("set-max-snaps").value = s.max_snapshots;

  document.getElementById("users-list").innerHTML = (uData.users || []).map((u) => `
    <div class="source-item">
      <strong>${escapeHtml(u.username)}</strong>
      <span class="pill pill-subtle">${escapeHtml(u.role)}</span>
    </div>
  `).join("");
}

async function refreshSettingsAndCameras() {
  await Promise.all([refreshCameras(), refreshSettingsOnly()]);
}

/* ---------- Event Wiring ---------- */

function wireEvents() {
  // Login / Logout
  document.getElementById("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("login-error");
    const btn = document.getElementById("login-submit-btn");
    setBanner(errEl, "");
    btn.disabled = true;
    btn.textContent = "Signing in…";
    try {
      await api("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("login-username").value.trim(),
          password: document.getElementById("login-password").value,
        }),
      });
      document.getElementById("login-password").value = "";
      await initAuth();
    } catch (err) {
      setBanner(errEl, err.message, "danger");
    } finally {
      btn.disabled = false;
      btn.textContent = "Sign In";
    }
  });

  document.getElementById("logout-btn").addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {
      // ignore
    }
    handleSessionExpired();
  });

  // Navigation tabs + keyboard arrow support
  const navTabs = Array.from(document.querySelectorAll(".nav-tab"));
  navTabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = navTabs[(idx + 1) % navTabs.length];
        next.focus();
        switchTab(next.dataset.tab);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = navTabs[(idx - 1 + navTabs.length) % navTabs.length];
        prev.focus();
        switchTab(prev.dataset.tab);
      }
    });
  });

  document.getElementById("brand-home-link").addEventListener("click", (e) => {
    e.preventDefault();
    switchTab("live");
  });
  document.getElementById("open-settings-btn").addEventListener("click", () => switchTab("settings"));
  document.getElementById("settings-back-btn").addEventListener("click", () => switchTab(state.lastOperatorTab || "live"));
  document.getElementById("empty-goto-media-btn").addEventListener("click", () => switchTab("media"));
  document.getElementById("goto-events-link").addEventListener("click", () => switchTab("events"));

  // Login password visibility toggle
  const togglePwBtn = document.getElementById("toggle-login-pw");
  if (togglePwBtn) {
    togglePwBtn.addEventListener("click", () => {
      const pwInput = document.getElementById("login-password");
      const isHidden = pwInput.type === "password";
      pwInput.type = isHidden ? "text" : "password";
      togglePwBtn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
    });
  }

  // Live Monitor Controls
  document.getElementById("test-source-btn").addEventListener("click", testSelectedSource);
  document.getElementById("start-stream-btn").addEventListener("click", () => startSelectedSource());
  document.getElementById("empty-start-btn").addEventListener("click", () => {
    if (!state.cameras.length) {
      openCameraModal(null);
    } else {
      startSelectedSource();
    }
  });
  document.getElementById("stop-stream-btn").addEventListener("click", stopActiveStream);
  document.getElementById("live-register-person-btn").addEventListener("click", () => openRegisterWizard(null));
  document.getElementById("quick-add-source-btn").addEventListener("click", () => openCameraModal(null));
  document.getElementById("edit-source-btn").addEventListener("click", () => {
    const cid = Number(document.getElementById("live-source-select").value);
    const cam = state.cameras.find((c) => c.id === cid);
    if (cam) openCameraModal(cam);
  });
  document.getElementById("reconnect-edit-btn").addEventListener("click", () => {
    const activeId = state.liveCamera && state.liveCamera.camera_id;
    const cam = state.cameras.find((c) => c.id === activeId) || state.cameras[0];
    if (cam) openCameraModal(cam);
  });
  document.getElementById("reconnect-stop-btn").addEventListener("click", stopActiveStream);
  document.getElementById("fullscreen-stream-btn").addEventListener("click", () => {
    const stage = document.getElementById("live-video-stage");
    if (!stage) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (stage.requestFullscreen) {
      stage.requestFullscreen().catch(() => {});
    }
  });

  // Multi-face enrollment picker handlers
  document.getElementById("reg-picker-cancel-btn").addEventListener("click", clearFacePicker);
  document.getElementById("reg-picker-grid").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-pick-candidate]");
    if (!btn || !state.reg.pendingPicker) return;
    const idx = Number(btn.dataset.pickCandidate);
    const c = state.reg.pendingPicker.candidates[idx];
    if (!c) return;
    state.reg.samples.push({
      id: `s_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      label: `${state.reg.pendingPicker.sourceLabel} (Face #${c.index})`,
      status: "valid",
      token: c.sample_token,
      crop: c.aligned_crop_jpeg,
      detScore: c.det_score,
      sizePx: c.face_size_px,
      quality: c.quality || null,
      selected: true,
      smartRank: null,
      smartReason: null,
      manualOverride: false,
      reason: null,
    });
    invalidateSmartSelectionIfNeeded();
    clearFacePicker();
    renderRegSamples();
  });

  // Auto-recover MJPEG img if browser closes socket while backend is connected
  document.getElementById("live-stream-img").addEventListener("error", () => {
    if (state.liveCamera && state.liveCamera.status === "connected") {
      setTimeout(() => attachLiveStream(true), 1200);
    }
  });

  // Quick Register from In-Frame Unknown track (auto-captures live frame on Step 2!)
  document.getElementById("live-faces-list").addEventListener("click", (e) => {
    if (e.target.closest("[data-quick-register]")) {
      openRegisterWizard(null, { autoCaptureLive: true });
    }
  });

  // Quick Add Source modal
  document.getElementById("qs-test-btn").addEventListener("click", async () => {
    const fb = document.getElementById("qs-feedback");
    const url = document.getElementById("qs-url").value.trim();
    const protocol = document.getElementById("qs-protocol").value;
    if (!url) {
      setBanner(fb, "Enter a LAN or localhost URL to test.", "warn");
      return;
    }
    setBanner(fb, "Testing connection…", "ok");
    try {
      const res = await api("/api/cameras/test-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, protocol }),
      });
      setBanner(fb, res.detail, res.reachable ? "ok" : "danger");
    } catch (err) {
      setBanner(fb, err.message, "danger");
    }
  });

  document.getElementById("quick-source-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("qs-feedback");
    const submitBtn = document.getElementById("qs-submit-btn");
    const editId = document.getElementById("qs-camera-id").value.trim();
    const payload = {
      name: document.getElementById("qs-name").value.trim(),
      url: document.getElementById("qs-url").value.trim(),
      protocol: document.getElementById("qs-protocol").value,
    };
    if (!payload.name || !payload.url) {
      setBanner(fb, "Both source name and LAN URL are required.", "warn");
      return;
    }
    if (submitBtn) submitBtn.disabled = true;
    try {
      let savedCam;
      if (editId) {
        const res = await api(`/api/cameras/${Number(editId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        savedCam = res.camera;
      } else {
        const res = await api("/api/cameras", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        savedCam = res.camera;
      }
      const wasActive = Boolean(
        editId && state.liveCamera && state.liveCamera.camera_id === Number(editId) && state.liveCamera.status !== "disconnected"
      );
      closeModal("add-source-modal");
      await refreshCameras();
      document.getElementById("live-source-select").value = String(savedCam.id);
      showToast(editId ? `Updated "${savedCam.name}"` : `Saved stream source "${savedCam.name}"`, "ok");
      if (wasActive) {
        await startSelectedSource(savedCam.id);
      }
    } catch (err) {
      setBanner(fb, err.message, "danger");
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  // People Directory
  document.getElementById("people-search").addEventListener("input", renderPeopleGrid);
  document.getElementById("open-register-btn").addEventListener("click", () => openRegisterWizard(null));

  document.getElementById("people-grid").addEventListener("click", (e) => {
    const openBtn = e.target.closest('[data-action="open-register"]');
    if (openBtn) {
      openRegisterWizard(null);
      return;
    }
    const clearBtn = e.target.closest('[data-action="clear-people-search"]');
    if (clearBtn) {
      document.getElementById("people-search").value = "";
      renderPeopleGrid();
      return;
    }
    const actionBtn = e.target.closest("[data-person-action]");
    if (!actionBtn) return;
    const pid = Number(actionBtn.dataset.personId);
    const person = state.people.find((p) => p.id === pid);
    if (!person) return;
    if (actionBtn.dataset.personAction === "add-samples") {
      openRegisterWizard(person);
    } else if (actionBtn.dataset.personAction === "manage") {
      openPersonDetailModal(pid);
    }
  });

  // Guided Register / Add Samples Wizard
  document.getElementById("reg-next-btn").addEventListener("click", handleRegStep1Next);
  document.getElementById("reg-name").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleRegStep1Next();
    }
  });
  document.getElementById("reg-notes").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleRegStep1Next();
    }
  });
  document.getElementById("reg-back-btn").addEventListener("click", () => showRegStep(1));
  document.getElementById("reg-save-btn").addEventListener("click", saveRegistration);
  document.getElementById("reg-capture-live-btn").addEventListener("click", previewLiveCameraSample);
  document.getElementById("reg-browser-cam-btn").addEventListener("click", startRegWebcam);
  document.getElementById("reg-webcam-snap-btn").addEventListener("click", snapRegWebcam);
  document.getElementById("reg-webcam-close-btn").addEventListener("click", stopRegWebcam);

  bindDropzone("reg-dropzone", "reg-file-input", null, (files) => {
    Array.from(files).forEach((f) => previewAndStageFile(f));
    document.getElementById("reg-file-input").value = "";
  });

  document.getElementById("reg-mode-manual").addEventListener("click", () => setRegWorkflow("manual"));
  document.getElementById("reg-mode-smart").addEventListener("click", () => setRegWorkflow("smart"));
  document.getElementById("reg-smart-select-btn").addEventListener("click", runSmartSelectBest);

  document.getElementById("reg-samples-list").addEventListener("click", (e) => {
    const tog = e.target.closest("[data-toggle-select]");
    if (tog) {
      const sid = tog.dataset.toggleSelect;
      const item = state.reg.samples.find((s) => s.id === sid);
      if (item && item.status === "valid") {
        item.selected = item.selected === false;
        item.manualOverride = true;
        renderRegSamples();
      }
      return;
    }
    const rm = e.target.closest("[data-remove-staged]");
    if (!rm) return;
    const sid = rm.dataset.removeStaged;
    state.reg.samples = state.reg.samples.filter((s) => s.id !== sid);
    invalidateSmartSelectionIfNeeded();
    renderRegSamples();
  });

  // Person Detail Modal
  document.getElementById("person-edit-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pid = Number(document.getElementById("edit-person-id").value);
    const errEl = document.getElementById("edit-person-error");
    setBanner(errEl, "");
    try {
      await api(`/api/people/${pid}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: document.getElementById("edit-person-name").value.trim(),
          notes: document.getElementById("edit-person-notes").value.trim(),
        }),
      });
      showToast("Person details updated", "ok");
      await Promise.all([refreshPeople(), pollStatus()]);
      document.getElementById("person-detail-title").textContent = document.getElementById("edit-person-name").value.trim();
    } catch (err) {
      setBanner(errEl, err.message, "danger");
    }
  });

  document.getElementById("detail-add-samples-btn").addEventListener("click", () => {
    const pid = Number(document.getElementById("edit-person-id").value);
    const person = state.people.find((p) => p.id === pid);
    closeModal("person-detail-modal");
    if (person) openRegisterWizard(person);
  });

  document.getElementById("detail-samples-grid").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-delete-sample]");
    if (!btn) return;
    const sid = Number(btn.dataset.deleteSample);
    const pid = Number(btn.dataset.personId);
    try {
      await api(`/api/people/${pid}/samples/${sid}`, { method: "DELETE" });
      showToast("Sample removed from gallery", "ok");
      await Promise.all([openPersonDetailModal(pid), refreshPeople(), pollStatus()]);
    } catch (err) {
      showToast(err.message, "danger");
    }
  });

  document.getElementById("detail-delete-person-btn").addEventListener("click", () => {
    const pid = Number(document.getElementById("edit-person-id").value);
    const name = document.getElementById("edit-person-name").value.trim();
    openConfirmModal(
      `Delete ${name}?`,
      "This removes the person and all their face embeddings from the live FAISS gallery immediately.",
      "Delete Person",
      async () => {
        await api(`/api/people/${pid}`, { method: "DELETE" });
        closeModal("person-detail-modal");
        showToast(`Deleted ${name}`, "ok");
        await Promise.all([refreshPeople(), pollStatus()]);
      }
    );
  });

  // Photos & Clips
  bindDropzone("photo-dropzone", "photo-file", "photo-file-label");
  bindDropzone("video-dropzone", "video-file", "video-file-label");
  document.getElementById("photo-form").addEventListener("submit", handlePhotoAnalyze);
  document.getElementById("video-form").addEventListener("submit", handleVideoAnalyze);

  document.getElementById("tab-media").addEventListener("click", (e) => {
    const kfBtn = e.target.closest("[data-kf-src]");
    if (kfBtn) {
      const mainImg = document.getElementById("clip-main-preview");
      if (mainImg) mainImg.src = kfBtn.dataset.kfSrc;
      document.querySelectorAll(".keyframe-btn").forEach((b) => b.classList.remove("active"));
      kfBtn.classList.add("active");
      return;
    }
    const img = e.target.closest(".result-preview-img");
    if (img) {
      openImageLightbox(img.dataset.lightboxTitle || "Annotated Preview", img.src);
    }
  });

  // Event History
  document.getElementById("refresh-events-btn").addEventListener("click", refreshEvents);
  document.getElementById("apply-filters-btn").addEventListener("click", refreshEvents);
  document.getElementById("clear-filters-btn").addEventListener("click", () => {
    document.getElementById("filter-search").value = "";
    document.getElementById("filter-source").value = "";
    document.getElementById("filter-outcome").value = "";
    document.getElementById("filter-review").value = "";
    refreshEvents();
  });
  document.getElementById("filter-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") refreshEvents();
  });
  ["filter-source", "filter-outcome", "filter-review"].forEach((id) => {
    document.getElementById(id).addEventListener("change", refreshEvents);
  });

  document.getElementById("events-tbody").addEventListener("click", async (e) => {
    const revBtn = e.target.closest("[data-review-id]");
    if (revBtn) {
      const eid = Number(revBtn.dataset.reviewId);
      const statusVal = revBtn.dataset.reviewStatus;
      try {
        await api(`/api/events/${eid}/review`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review_status: statusVal }),
        });
        showToast(`Event marked ${statusVal}`, "ok");
        await refreshEvents();
      } catch (err) {
        showToast(err.message, "danger");
      }
      return;
    }
    const snapBtn = e.target.closest("[data-snap-url]");
    if (snapBtn) {
      openImageLightbox(`Event Snapshot · ${snapBtn.dataset.snapTitle}`, snapBtn.dataset.snapUrl);
    }
  });

  // Advanced Settings
  document.getElementById("cam-test-draft-btn").addEventListener("click", async () => {
    const fb = document.getElementById("camera-form-feedback");
    const url = document.getElementById("cam-url").value.trim();
    const protocol = document.getElementById("cam-protocol").value;
    if (!url) {
      setBanner(fb, "Enter a stream URL first.", "warn");
      return;
    }
    setBanner(fb, "Testing connection…", "ok");
    try {
      const res = await api("/api/cameras/test-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, protocol }),
      });
      setBanner(fb, res.detail, res.reachable ? "ok" : "danger");
    } catch (err) {
      setBanner(fb, err.message, "danger");
    }
  });

  document.getElementById("camera-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("camera-form-feedback");
    setBanner(fb, "");
    try {
      await api("/api/cameras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: document.getElementById("cam-name").value.trim(),
          url: document.getElementById("cam-url").value.trim(),
          protocol: document.getElementById("cam-protocol").value,
        }),
      });
      document.getElementById("camera-form").reset();
      showToast("Stream source saved", "ok");
      await refreshCameras();
    } catch (err) {
      setBanner(fb, err.message, "danger");
    }
  });

  document.getElementById("camera-list").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-cam-action]");
    if (!btn) return;
    const cid = Number(btn.dataset.camId);
    const act = btn.dataset.camAction;
    if (act === "edit") {
      const cam = state.cameras.find((c) => c.id === cid);
      if (cam) openCameraModal(cam);
    } else if (act === "start") {
      await startSelectedSource(cid);
    } else if (act === "test") {
      const fb = document.getElementById("camera-form-feedback");
      setBanner(fb, "Testing saved source…", "ok");
      try {
        const res = await api(`/api/cameras/${cid}/test`, { method: "POST" });
        setBanner(fb, `${res.camera_name}: ${res.detail}`, res.reachable ? "ok" : "danger");
      } catch (err) {
        setBanner(fb, err.message, "danger");
      }
    } else if (act === "delete") {
      openConfirmModal("Delete stream source?", "If this source is running, the live stream will be stopped.", "Delete", async () => {
        await api(`/api/cameras/${cid}`, { method: "DELETE" });
        showToast("Stream source deleted", "ok");
        await Promise.all([refreshCameras(), pollStatus()]);
      });
    }
  });

  document.getElementById("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("settings-feedback");
    fb.textContent = "Saving…";
    try {
      await api("/api/settings", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          detector_backend: document.getElementById("set-backend").value,
          detector_input_size: document.getElementById("set-input-size").value,
          live_embed_cadence: parseInt(document.getElementById("set-cadence").value, 10),
          preset: document.getElementById("set-preset").value,
          det_conf_thresh: parseFloat(document.getElementById("set-det-thresh").value),
          match_thresh: parseFloat(document.getElementById("set-match-thresh").value),
          event_cooldown_s: parseFloat(document.getElementById("set-cooldown").value),
          max_clip_duration_s: parseInt(document.getElementById("set-max-dur").value, 10),
          store_snapshots: document.getElementById("set-store-snapshots").checked,
          snapshot_retention_days: parseInt(document.getElementById("set-ret-days").value, 10),
          max_snapshots: parseInt(document.getElementById("set-max-snaps").value, 10),
        }),
      });
      fb.textContent = "Settings saved.";
      showToast("Settings saved", "ok");
      await Promise.all([refreshSettingsOnly(), pollStatus()]);
    } catch (err) {
      fb.textContent = err.message;
      showToast(err.message, "danger");
    }
  });

  document.getElementById("user-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("new-username").value.trim(),
          role: document.getElementById("new-role").value,
          password: document.getElementById("new-password").value,
        }),
      });
      document.getElementById("user-form").reset();
      showToast("Account created", "ok");
      await refreshSettingsOnly();
    } catch (err) {
      showToast(err.message, "danger");
    }
  });

  // Global modal close, confirm, and Escape handler
  document.addEventListener("click", (e) => {
    const closeBtn = e.target.closest("[data-close-modal]");
    if (closeBtn) {
      closeModal(closeBtn.dataset.closeModal);
      return;
    }
    if (e.target.classList && e.target.classList.contains("modal-backdrop")) {
      closeModal(e.target.id);
    }
  });

  document.getElementById("confirm-modal-ok").addEventListener("click", async () => {
    const cb = state.confirmCallback;
    state.confirmCallback = null;
    closeModal("confirm-modal");
    if (cb) {
      try {
        await cb();
      } catch (err) {
        showToast(err.message, "danger");
      }
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".modal-backdrop:not(.hidden)").forEach((m) => closeModal(m.id));
    }
  });
}

wireEvents();
initAuth();
