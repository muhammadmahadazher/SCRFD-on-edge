const state = {
  user: null,
  csrfToken: null,
  pollTimer: null,
};

async function api(url, opts = {}) {
  const headers = new Headers(opts.headers || {});
  const method = (opts.method || "GET").toUpperCase();
  if (!["GET", "HEAD", "OPTIONS"].includes(method) && state.csrfToken) {
    headers.set("X-CSRF-Token", state.csrfToken);
  }
  const resp = await fetch(url, { ...opts, headers, credentials: "same-origin" });
  const text = await resp.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!resp.ok) {
    throw new Error((data && data.detail) || `HTTP ${resp.status}`);
  }
  return data;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function applyRoleVisibility() {
  const isAdmin = state.user && state.user.role === "admin";
  document.querySelectorAll(".admin-only").forEach((el) => {
    el.classList.toggle("hidden", !isAdmin);
  });
}

async function initAuth() {
  const me = await api("/api/auth/me");
  if (!me.authenticated) {
    document.getElementById("login-view").classList.remove("hidden");
    document.getElementById("app-view").classList.add("hidden");
    document.getElementById("bootstrap-notice").classList.toggle("hidden", !me.needs_bootstrap);
    return;
  }
  state.user = me.user;
  state.csrfToken = me.csrf_token;
  document.getElementById("login-view").classList.add("hidden");
  document.getElementById("app-view").classList.remove("hidden");
  document.getElementById("user-badge").textContent = `${me.user.username} (${me.user.role})`;
  applyRoleVisibility();
  await refreshAll();
  if (!state.pollTimer) {
    state.pollTimer = setInterval(refreshLiveStatus, 2000);
  }
}

async function refreshAll() {
  await Promise.all([refreshLiveStatus(), refreshPeople(), refreshEvents(), refreshSettingsAndCameras()]);
}

async function refreshLiveStatus() {
  if (!state.user) return;
  try {
    const st = await api("/api/status");
    const det = st.detector;
    const cam = st.camera;

    const pill = document.getElementById("backend-pill");
    pill.textContent = `${det.actual_backend} [${det.actual_precision}]`;
    pill.className = det.fallback_active ? "pill pill-warn" : "pill pill-ok";

    const fb = document.getElementById("fallback-banner");
    if (det.fallback_active) {
      fb.textContent = `GPU -> CPU FALLBACK ACTIVE: running on ${det.actual_backend} (${det.actual_precision}). Reason: ${det.fallback_reason || "GPU unavailable"}`;
      fb.classList.remove("hidden");
    } else {
      fb.classList.add("hidden");
    }

    const sp = document.getElementById("live-status-pill");
    sp.textContent = cam.status;
    sp.className = cam.status === "connected" ? "pill pill-ok" : (cam.status === "reconnecting" ? "pill pill-warn" : "pill");

    document.getElementById("live-fps").textContent = cam.processed_fps.toFixed(1);
    document.getElementById("live-backend").textContent = `${det.actual_backend} (${det.actual_precision})`;
    document.getElementById("live-dropped").textContent = cam.dropped_frames;
    document.getElementById("live-reconnects").textContent = cam.reconnect_count;
    document.getElementById("live-error").textContent = cam.last_error || "";
    document.getElementById("gallery-summary").textContent =
      `${st.gallery.identity_count} enrolled identities (${st.gallery.embedding_count} embeddings in FAISS IndexFlatIP)`;

    const img = document.getElementById("live-stream-img");
    const ph = document.getElementById("live-placeholder");
    if (cam.camera_id !== null && cam.status !== "disconnected") {
      if (!img.dataset.streaming) {
        img.src = `/api/camera/stream?t=${Date.now()}`;
        img.dataset.streaming = "1";
      }
      img.classList.remove("hidden");
      ph.classList.add("hidden");
    } else {
      img.src = "";
      delete img.dataset.streaming;
      img.classList.add("hidden");
      ph.classList.remove("hidden");
    }

    const fl = document.getElementById("live-faces-list");
    if (!cam.latest_faces || cam.latest_faces.length === 0) {
      fl.innerHTML = `<p class="muted">No faces currently detected.</p>`;
    } else {
      fl.innerHTML = cam.latest_faces.map((f) => `
        <div class="list-item">
          <div>
            <strong>#${f.track_id ?? "-"} ${escapeHtml(f.label)}</strong>
            ${f.uncertain ? '<span class="pill pill-warn">uncertain</span>' : ""}
          </div>
          <span class="muted">det=${f.det_score} | sim=${f.match_score ?? "-"}</span>
        </div>
      `).join("");
    }
  } catch (e) {
    console.warn("status poll:", e);
  }
}

async function refreshPeople() {
  const data = await api("/api/people");
  const sel = document.getElementById("enroll-person-select");
  sel.innerHTML = data.people.map((p) => `<option value="${p.id}">${escapeHtml(p.name)} (${p.sample_count} samples)</option>`).join("");
  const isAdmin = state.user && state.user.role === "admin";
  const box = document.getElementById("people-list");
  if (!data.people.length) {
    box.innerHTML = `<p class="muted">No enrolled people yet.</p>`;
    return;
  }
  box.innerHTML = data.people.map((p) => `
    <div class="list-item">
      <div>
        <strong>${escapeHtml(p.name)}</strong>
        <span class="muted">(${p.sample_count} samples) ${escapeHtml(p.notes)}</span>
      </div>
      ${isAdmin ? `
        <div>
          <button class="btn btn-ghost btn-sm" onclick="renamePerson(${p.id}, '${escapeHtml(p.name)}')">Edit</button>
          <button class="btn btn-danger btn-sm" onclick="deletePerson(${p.id})">Delete</button>
        </div>` : ""}
    </div>
  `).join("");
}

async function renamePerson(id, oldName) {
  const name = prompt("New name:", oldName);
  if (!name || !name.trim()) return;
  await api(`/api/people/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: name.trim() }),
  });
  await refreshPeople();
}

async function deletePerson(id) {
  if (!confirm("Delete this person and remove all embeddings from FAISS?")) return;
  await api(`/api/people/${id}`, { method: "DELETE" });
  await refreshPeople();
  await refreshLiveStatus();
}

async function refreshEvents() {
  const params = new URLSearchParams();
  const src = document.getElementById("filter-source").value;
  const out = document.getElementById("filter-outcome").value;
  const rev = document.getElementById("filter-review").value;
  const st = document.getElementById("filter-start").value;
  const en = document.getElementById("filter-end").value;
  if (src) params.set("source_type", src);
  if (out) params.set("outcome", out);
  if (rev) params.set("review_status", rev);
  if (st) params.set("start_time", new Date(st).toISOString());
  if (en) params.set("end_time", new Date(en).toISOString());

  const data = await api(`/api/events?${params.toString()}`);
  const tbody = document.getElementById("events-tbody");
  if (!data.events.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">No events match current filters.</td></tr>`;
    return;
  }
  tbody.innerHTML = data.events.map((ev) => `
    <tr>
      <td>${escapeHtml(ev.occurred_at.replace("T", " ").slice(0, 19))}${ev.clip_timestamp_s != null ? `<br/><small class="muted">clip @ ${ev.clip_timestamp_s}s</small>` : ""}</td>
      <td>${escapeHtml(ev.source_type)}<br/><small class="muted">${escapeHtml(ev.source_name)}</small></td>
      <td><strong>${escapeHtml(ev.identity_label)}</strong> ${ev.uncertain ? '<span class="pill pill-warn">uncertain</span>' : ""}</td>
      <td>det=${ev.det_score ?? "-"}<br/>sim=${ev.match_score ?? "-"}</td>
      <td>${escapeHtml(ev.backend_used)} (${escapeHtml(ev.precision_used)})</td>
      <td><span class="pill ${ev.review_status === "confirmed" ? "pill-ok" : ev.review_status === "dismissed" ? "pill-err" : ""}">${escapeHtml(ev.review_status)}</span>${ev.reviewed_by ? `<br/><small class="muted">by ${escapeHtml(ev.reviewed_by)}</small>` : ""}</td>
      <td>
        <button class="btn btn-primary btn-sm" onclick="reviewEvent(${ev.id}, 'confirmed')">Confirm</button>
        <button class="btn btn-ghost btn-sm" onclick="reviewEvent(${ev.id}, 'dismissed')">Dismiss</button>
        ${ev.has_snapshot ? `<a class="btn btn-ghost btn-sm" href="/api/events/${ev.id}/snapshot" target="_blank">Snap</a>` : ""}
      </td>
    </tr>
  `).join("");
}

async function reviewEvent(id, statusVal) {
  await api(`/api/events/${id}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review_status: statusVal }),
  });
  await refreshEvents();
}

async function refreshSettingsAndCameras() {
  const camData = await api("/api/cameras");
  const qSel = document.getElementById("quick-camera-select");
  qSel.innerHTML = camData.cameras.map((c) => `<option value="${c.id}">${escapeHtml(c.name)} (${escapeHtml(c.protocol)})</option>`).join("");

  if (!state.user || state.user.role !== "admin") return;

  const cl = document.getElementById("camera-list");
  cl.innerHTML = camData.cameras.length ? camData.cameras.map((c) => `
    <div class="list-item">
      <div><strong>${escapeHtml(c.name)}</strong><br/><small class="muted">${escapeHtml(c.protocol)} | ${escapeHtml(c.url)}</small></div>
      <div>
        <button class="btn btn-primary btn-sm" onclick="startCamera(${c.id})">Start</button>
        <button class="btn btn-danger btn-sm" onclick="deleteCamera(${c.id})">Delete</button>
      </div>
    </div>
  `).join("") : `<p class="muted">No cameras configured.</p>`;

  const sData = await api("/api/settings");
  const s = sData.settings;
  document.getElementById("set-backend").value = s.detector_backend;
  document.getElementById("set-input-size").value = s.detector_input_size || "640x640";
  document.getElementById("set-cadence").value = String(s.live_embed_cadence || 1);
  document.getElementById("set-preset").value = s.preset;
  document.getElementById("set-det-thresh").value = s.det_conf_thresh;
  document.getElementById("set-match-thresh").value = s.match_thresh;
  document.getElementById("set-cooldown").value = s.event_cooldown_s;
  document.getElementById("set-max-dur").value = s.max_clip_duration_s;
  document.getElementById("set-store-snapshots").checked = !!s.store_snapshots;
  document.getElementById("set-ret-days").value = s.snapshot_retention_days;
  document.getElementById("set-max-snaps").value = s.max_snapshots;

  const uData = await api("/api/users");
  document.getElementById("users-list").innerHTML = uData.users.map((u) => `
    <div class="list-item"><strong>${escapeHtml(u.username)}</strong><span class="pill">${escapeHtml(u.role)}</span></div>
  `).join("");
}

async function startCamera(id) {
  await api(`/api/cameras/${id}/start`, { method: "POST" });
  await refreshLiveStatus();
}

async function deleteCamera(id) {
  if (!confirm("Delete this camera?")) return;
  await api(`/api/cameras/${id}`, { method: "DELETE" });
  await refreshSettingsAndCameras();
}

// --- Event Listeners ---
document.getElementById("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  document.getElementById("login-error").textContent = "";
  try {
    await api("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: document.getElementById("login-username").value,
        password: document.getElementById("login-password").value,
      }),
    });
    await initAuth();
  } catch (err) {
    document.getElementById("login-error").textContent = err.message;
  }
});

document.getElementById("logout-btn").addEventListener("click", async () => {
  await api("/api/auth/logout", { method: "POST" });
  state.user = null;
  state.csrfToken = null;
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
  await initAuth();
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.getElementById("quick-start-cam").addEventListener("click", async () => {
  const id = document.getElementById("quick-camera-select").value;
  if (id) await startCamera(Number(id));
});
document.getElementById("quick-stop-cam").addEventListener("click", async () => {
  await api("/api/cameras/stop", { method: "POST" });
  await refreshLiveStatus();
});

document.getElementById("photo-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = document.getElementById("photo-result");
  box.innerHTML = `<p class="muted">Running recognition pipeline...</p>`;
  try {
    const fd = new FormData();
    fd.append("file", document.getElementById("photo-file").files[0]);
    const res = await api("/api/analyze/photo", { method: "POST", body: fd });
    const facesHtml = res.faces.length
      ? res.faces.map((f) => `<li><strong>${escapeHtml(f.label)}</strong> (det=${f.det_score}, sim=${f.match_score ?? "-"})</li>`).join("")
      : "<li>No face detected</li>";
    box.innerHTML = `
      <p><strong>${escapeHtml(res.backend_used)} [${escapeHtml(res.precision_used)}]</strong> — ${res.total_ms} ms</p>
      <ul>${facesHtml}</ul>
      <img src="${res.annotated_preview}" alt="Annotated photo" />
    `;
    await refreshEvents();
  } catch (err) {
    box.innerHTML = `<p class="error-text">${escapeHtml(err.message)}</p>`;
  }
});

document.getElementById("video-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = document.getElementById("video-result");
  box.innerHTML = `<p class="muted">Processing clip offline (all frames by default)...</p>`;
  try {
    const fd = new FormData();
    fd.append("file", document.getElementById("video-file").files[0]);
    fd.append("frame_step", document.getElementById("video-frame-step").value);
    const res = await api("/api/analyze/video", { method: "POST", body: fd });
    const tl = res.timeline.slice(0, 25).map((t) =>
      `<li><code>${t.timestamp_s}s</code>: ${t.faces.map((f) => `${escapeHtml(f.label)} (sim=${f.match_score ?? "-"})`).join(", ")}</li>`
    ).join("");
    box.innerHTML = `
      <p><strong>${escapeHtml(res.backend_used)} [${escapeHtml(res.precision_used)}]</strong> — ${res.processed_frames} frames @ ${res.wall_clock_fps} FPS (e2e p95 ${res.e2e_p95_ms} ms)</p>
      <p><a class="btn btn-ghost btn-sm" href="${res.annotated_video_url}" target="_blank">Download Annotated MP4</a></p>
      ${res.preview_jpeg ? `<img src="${res.preview_jpeg}" alt="Clip preview" />` : ""}
      <ul>${tl || "<li>No faces detected in clip.</li>"}</ul>
    `;
    await refreshEvents();
  } catch (err) {
    box.innerHTML = `<p class="error-text">${escapeHtml(err.message)}</p>`;
  }
});

document.getElementById("apply-filters-btn").addEventListener("click", refreshEvents);
document.getElementById("refresh-events-btn").addEventListener("click", refreshEvents);
document.getElementById("refresh-people-btn").addEventListener("click", refreshPeople);

document.getElementById("create-person-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  await api("/api/people", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: document.getElementById("person-name").value,
      notes: document.getElementById("person-notes").value,
    }),
  });
  document.getElementById("person-name").value = "";
  document.getElementById("person-notes").value = "";
  await refreshPeople();
});

async function runEnrollPreview(source) {
  const fb = document.getElementById("enroll-feedback");
  try {
    const fd = new FormData();
    fd.append("source", source);
    if (source === "upload") {
      const f = document.getElementById("enroll-files").files[0];
      if (!f) throw new Error("Choose an image first.");
      fd.append("file", f);
    }
    const res = await api("/api/enroll/preview", { method: "POST", body: fd });
    fb.innerHTML = `<p class="muted">Single face verified (det=${res.det_score}). Ready to save.</p><img src="${res.preview_jpeg}" alt="Face preview" />`;
  } catch (err) {
    fb.innerHTML = `<p class="error-text">${escapeHtml(err.message)}</p>`;
  }
}

async function runEnrollSave(source) {
  const fb = document.getElementById("enroll-feedback");
  const pid = document.getElementById("enroll-person-select").value;
  if (!pid) { fb.innerHTML = `<p class="error-text">Create and select a person first.</p>`; return; }
  try {
    const fd = new FormData();
    fd.append("source", source);
    if (source === "upload") {
      const files = document.getElementById("enroll-files").files;
      if (!files.length) throw new Error("Choose at least one image.");
      for (const f of files) fd.append("files", f);
    }
    const res = await api(`/api/people/${pid}/samples`, { method: "POST", body: fd });
    fb.innerHTML = `<p>Saved ${res.added_samples.length} sample(s). Total FAISS embeddings: ${res.gallery_embeddings}.</p>`;
    await refreshPeople();
    await refreshLiveStatus();
  } catch (err) {
    fb.innerHTML = `<p class="error-text">${escapeHtml(err.message)}</p>`;
  }
}

document.getElementById("enroll-preview-btn").addEventListener("click", () => runEnrollPreview("upload"));
document.getElementById("enroll-preview-cam-btn").addEventListener("click", () => runEnrollPreview("live_camera"));
document.getElementById("enroll-save-files-btn").addEventListener("click", () => runEnrollSave("upload"));
document.getElementById("enroll-save-cam-btn").addEventListener("click", () => runEnrollSave("live_camera"));

document.getElementById("camera-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/cameras", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("cam-name").value,
        url: document.getElementById("cam-url").value,
        protocol: document.getElementById("cam-protocol").value,
      }),
    });
    document.getElementById("cam-name").value = "";
    document.getElementById("cam-url").value = "";
    await refreshSettingsAndCameras();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("set-preset").addEventListener("change", (e) => {
  if (e.target.value === "high_sensitivity") {
    document.getElementById("set-det-thresh").value = 0.28;
    document.getElementById("set-match-thresh").value = 0.52;
  } else {
    document.getElementById("set-det-thresh").value = 0.45;
    document.getElementById("set-match-thresh").value = 0.45;
  }
});

document.getElementById("settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fb = document.getElementById("settings-feedback");
  try {
    const res = await api("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        detector_backend: document.getElementById("set-backend").value,
        detector_input_size: document.getElementById("set-input-size").value,
        live_embed_cadence: Number(document.getElementById("set-cadence").value),
        preset: document.getElementById("set-preset").value,
        det_conf_thresh: Number(document.getElementById("set-det-thresh").value),
        match_thresh: Number(document.getElementById("set-match-thresh").value),
        event_cooldown_s: Number(document.getElementById("set-cooldown").value),
        max_clip_duration_s: Number(document.getElementById("set-max-dur").value),
        store_snapshots: document.getElementById("set-store-snapshots").checked,
        snapshot_retention_days: Number(document.getElementById("set-ret-days").value),
        max_snapshots: Number(document.getElementById("set-max-snaps").value),
      }),
    });
    fb.textContent = `Saved. Active detector: ${res.detector.detector_model || "scrfd_500m"} ${res.detector.actual_backend} [${res.detector.actual_precision}]`;
    await refreshLiveStatus();
  } catch (err) {
    fb.textContent = err.message;
  }
});

document.getElementById("user-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/users", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: document.getElementById("new-username").value,
        role: document.getElementById("new-role").value,
        password: document.getElementById("new-password").value,
      }),
    });
    document.getElementById("new-username").value = "";
    document.getElementById("new-password").value = "";
    await refreshSettingsAndCameras();
  } catch (err) {
    alert(err.message);
  }
});

window.renamePerson = renamePerson;
window.deletePerson = deletePerson;
window.reviewEvent = reviewEvent;
window.startCamera = startCamera;
window.deleteCamera = deleteCamera;

initAuth();
