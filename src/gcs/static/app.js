/* TEKNOFEST 2026 Savasan IHA Web GCS & Control Center Frontend */

let map = null;
let geofenceLayer = null;
let qrMarker = null;
let hssLayers = {};
let uavMarkers = {};
let uavTrails = {};
let trailHistory = {};
let followOwnship = false;
let mapInitializedBounds = false;
let latestHssZones = [];
let lastHssRenderKey = "";
let latestVideoUrl = null;
let latestVideoName = null;
let rivalSelectSynced = false;
let wsConn = null;

const TEAM_COLORS = {
  1: { color: "#38bdf8", prefix: "T1" },
  2: { color: "#ef4444", prefix: "R2" },
  3: { color: "#f59e0b", prefix: "R3" },
  4: { color: "#ec4899", prefix: "R4" },
  5: { color: "#f97316", prefix: "R5" },
  6: { color: "#a855f7", prefix: "R6" },
  7: { color: "#f43f5e", prefix: "R7" },
  8: { color: "#eab308", prefix: "R8" },
  9: { color: "#e11d48", prefix: "R9" },
};

function pad2(n) { return String(Math.floor(Number(n) || 0)).padStart(2, "0"); }
function pad3(n) { return String(Math.floor(Number(n) || 0)).padStart(3, "0"); }

function formatServerClock(st) {
  if (!st || st.saat === undefined) return "-- --:--:--.---";
  return `${pad2(st.gun)} ${pad2(st.saat)}:${pad2(st.dakika)}:${pad2(st.saniye)}.${pad3(st.milisaniye)}`;
}

function showToast(msg) {
  const el = document.getElementById("toast-banner");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

function createUavDivIcon(teamId, headingDeg, color, labelText) {
  const rot = Number(headingDeg) || 0;
  const html = `
    <div style="display:flex;flex-direction:column;align-items:center;pointer-events:auto;">
      <svg width="26" height="26" viewBox="0 0 28 28" style="transform:rotate(${rot}deg);filter:drop-shadow(0 0 4px rgba(0,0,0,0.85));">
        <polygon points="14,2 25,23 14,18 3,23" fill="${color}" stroke="#0f172a" stroke-width="1.5"/>
      </svg>
      <span style="margin-top:-2px;padding:1px 4px;border-radius:4px;background:rgba(7,11,20,0.85);color:#f8fafc;font-size:10px;font-weight:700;white-space:nowrap;border:1px solid ${color};">
        ${labelText}
      </span>
    </div>`;
  return L.divIcon({ className: "uav-icon-wrap", html, iconSize: [44, 40], iconAnchor: [22, 15] });
}

function initMap(centerLat = 37.9776, centerLon = 41.8417) {
  if (typeof L === "undefined") {
    document.getElementById("tactical-map").innerHTML =
      '<div style="padding:20px;color:#94a3b8;">Leaflet CDN erişilemedi — telemetri sayısal olarak aktif.</div>';
    return;
  }
  map = L.map("tactical-map", { center: [centerLat, centerLon], zoom: 16, zoomControl: true, attributionControl: false });
  L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19 }
  ).addTo(map);
}

function updateStaticArenaLayers(state) {
  if (!map) return;
  const polyPts = (state.geofence && state.geofence.polygon) || [];
  if (polyPts.length >= 3 && !geofenceLayer) {
    const latlngs = polyPts.map((p) => [p.lat, p.lon]);
    geofenceLayer = L.polygon(latlngs, {
      color: "#fbbf24", weight: 2, dashArray: "7, 6", fillColor: "#38bdf8", fillOpacity: 0.03,
    }).bindTooltip(`Uçuş Sınırı (${state.geofence.min_alt_m || 30}m – ${state.geofence.max_alt_m || 250}m AGL)`).addTo(map);
    if (!mapInitializedBounds) {
      map.fitBounds(geofenceLayer.getBounds(), { padding: [16, 16] });
      mapInitializedBounds = true;
    }
  }

  const qr = state.qr_target || {};
  if (qr.qrEnlem && qr.qrBoylam) {
    const pos = [qr.qrEnlem, qr.qrBoylam];
    if (!qrMarker) {
      const qrIcon = L.divIcon({
        className: "uav-icon-wrap",
        html: `<div style="display:flex;flex-direction:column;align-items:center;">
          <div style="width:14px;height:14px;background:#22c55e;border:2px solid #fff;transform:rotate(45deg);box-shadow:0 0 10px #22c55e;"></div>
          <span style="margin-top:3px;padding:1px 4px;border-radius:4px;background:rgba(7,11,20,0.88);color:#86efac;font-size:9.5px;font-weight:700;border:1px solid #22c55e;">QR HEDEF</span>
        </div>`,
        iconSize: [64, 34], iconAnchor: [32, 9],
      });
      qrMarker = L.marker(pos, { icon: qrIcon }).bindPopup("Kamikaze QR Hedefi (>=100m AGL dalış başlangıcı)").addTo(map);
    } else {
      qrMarker.setLatLng(pos);
    }
  }

  const zones = state.hss_zones || [];
  latestHssZones = zones;
  const seenHssIds = new Set();
  zones.forEach((z) => {
    const zid = String(z.id);
    seenHssIds.add(zid);
    const active = z.active !== false;
    const style = {
      color: active ? "#ef4444" : "#64748b",
      weight: active ? 2 : 1,
      dashArray: active ? null : "4, 4",
      fillColor: active ? "#ef4444" : "#64748b",
      fillOpacity: active ? 0.24 : 0.06,
    };
    const tip = `HSS #${zid} (r=${z.hssYaricap}m) ${active ? "AKTİF" : "PASİF"}`;
    if (!hssLayers[zid]) {
      hssLayers[zid] = L.circle([z.hssEnlem, z.hssBoylam], { radius: Number(z.hssYaricap), ...style })
        .bindTooltip(tip).addTo(map);
    } else {
      hssLayers[zid].setLatLng([z.hssEnlem, z.hssBoylam]);
      hssLayers[zid].setRadius(Number(z.hssYaricap));
      hssLayers[zid].setStyle(style);
      if (typeof hssLayers[zid].setTooltipContent === "function") {
        hssLayers[zid].setTooltipContent(tip);
      }
    }
  });
  Object.keys(hssLayers).forEach((zid) => {
    if (!seenHssIds.has(zid)) {
      map.removeLayer(hssLayers[zid]);
      delete hssLayers[zid];
    }
  });
}

function updateUavsOnMap(state) {
  if (!map) return;
  const teams = state.teams || [];
  const activeIds = new Set();

  teams.forEach((t) => {
    const tid = Number(t.takim_numarasi);
    const tel = t.last_telemetry;
    if (!tel || !tel.iha_enlem || !tel.iha_boylam) return;
    activeIds.add(tid);

    const lat = Number(tel.iha_enlem);
    const lon = Number(tel.iha_boylam);
    const alt = Number(tel.iha_irtifa || 0).toFixed(1);
    const spd = Number(tel.iha_hiz || 0).toFixed(1);
    const hdg = Number(tel.iha_yonelme || 0);
    const style = TEAM_COLORS[tid] || { color: "#a855f7", prefix: `R${tid}` };
    const tag = `${style.prefix} ${alt}m`;

    const icon = createUavDivIcon(tid, hdg, style.color, tag);
    const tipText = `${t.name} | Alt ${alt}m | Spd ${spd} m/s`;
    if (!uavMarkers[tid]) {
      uavMarkers[tid] = L.marker([lat, lon], { icon, zIndexOffset: tid === 1 ? 500 : 100 })
        .bindTooltip(tipText)
        .addTo(map);
    } else {
      uavMarkers[tid].setLatLng([lat, lon]);
      uavMarkers[tid].setIcon(icon);
      if (typeof uavMarkers[tid].setTooltipContent === "function") {
        uavMarkers[tid].setTooltipContent(tipText);
      }
    }

    if (!trailHistory[tid]) trailHistory[tid] = [];
    const trail = trailHistory[tid];
    const lastPt = trail[trail.length - 1];
    if (!lastPt || Math.hypot(lastPt[0] - lat, lastPt[1] - lon) > 0.000015) {
      trail.push([lat, lon]);
      if (trail.length > 140) trail.shift();
    }
    if (!uavTrails[tid]) {
      uavTrails[tid] = L.polyline(trail, { color: style.color, weight: tid === 1 ? 2.5 : 1.5, opacity: tid === 1 ? 0.85 : 0.55 }).addTo(map);
    } else {
      uavTrails[tid].setLatLngs(trail);
    }

    if (tid === 1 && followOwnship) map.panTo([lat, lon], { animate: false });
  });

  Object.keys(uavMarkers).forEach((k) => {
    const tid = Number(k);
    if (!activeIds.has(tid)) {
      map.removeLayer(uavMarkers[tid]);
      delete uavMarkers[tid];
      if (uavTrails[tid]) {
        map.removeLayer(uavTrails[tid]);
        delete uavTrails[tid];
      }
      delete trailHistory[tid];
    }
  });
}

function updateTelemetryAndHud(state) {
  document.getElementById("arena-name-label").textContent = `ARENA: ${state.arena_name || "---"}`;
  document.getElementById("server-clock").textContent = formatServerClock(state.server_time);

  const srvDot = document.getElementById("srv-dot");
  const srvLbl = document.getElementById("srv-label");
  if (state.connected) {
    srvDot.className = "dot dot-ok";
    srvLbl.textContent = "HAKEM BAĞLI";
  } else {
    srvDot.className = "dot dot-err";
    srvLbl.textContent = "HAKEM KAPALI";
  }

  const mission = state.mission || {};
  document.getElementById("bt-branch-label").textContent = mission.bt_branch || "Standby";
  document.getElementById("phase-chip").textContent = `FAZ: ${mission.mission_phase || "IDLE"}`;

  const recChip = document.getElementById("rec-chip");
  if (mission.recording_active) {
    recChip.textContent = "REC AKTİF";
    recChip.className = "chip chip-red";
  } else {
    recChip.textContent = "REC HAZIR";
    recChip.className = "chip";
  }

  const qrChip = document.getElementById("qr-chip");
  if (mission.kamikaze_qr_text) {
    qrChip.textContent = `QR OK: ${mission.kamikaze_qr_text.slice(0, 14)}`;
    qrChip.className = "chip chip-emerald";
  } else {
    qrChip.textContent = `KAMİKAZE: ${mission.kamikaze_phase || "IDLE"}`;
    qrChip.className = mission.kamikaze_phase === "DIVE" ? "chip chip-amber" : "chip chip-cyan";
  }

  const lockDur = Number(mission.lock_duration_s || 0);
  const lockReq = Number(mission.lock_required_s || 4.15);
  const pct = Math.max(0, Math.min(100, (lockDur / lockReq) * 100));
  document.getElementById("lock-progress-bar").style.width = `${pct.toFixed(1)}%`;
  const tgtTxt = mission.target_team_id ? `T${mission.target_team_id}` : "--";
  document.getElementById("lock-timer-text").textContent = `${lockDur.toFixed(2)} / ${lockReq.toFixed(2)} s (HEDEF: ${tgtTxt})`;

  const own = state.ownship;
  if (own && own.last_telemetry) {
    const tel = own.last_telemetry;
    const alt = Number(tel.iha_irtifa || 0);
    const spd = Number(tel.iha_hiz || 0);
    const hdg = Number(tel.iha_yonelme || 0);
    const pitch = Number(tel.iha_dikilme || 0);
    const roll = Number(tel.iha_yatis || 0);
    const bat = Number(tel.iha_batarya || 0);
    const autoPct = (Number(own.autonomous_ratio || 0) * 100).toFixed(0);
    const hssClr = own.min_hss_clearance_m != null ? `${own.min_hss_clearance_m} m` : "-- m";

    document.getElementById("mode-auto-label").textContent = `${tel.iha_otonom === 1 ? "OTONOM" : "MANUEL"} (${autoPct}%)`;
    document.getElementById("kpi-alt").textContent = `${alt.toFixed(1)} m`;
    document.getElementById("kpi-spd").textContent = `${spd.toFixed(1)} m/s`;
    document.getElementById("kpi-hdg").textContent = `${Math.round(hdg)}°`;
    document.getElementById("kpi-bat").textContent = `${bat}%`;
    document.getElementById("kpi-auto").textContent = `${autoPct}%`;
    document.getElementById("kpi-hss").textContent = hssClr;

    document.getElementById("map-coord").textContent = `${Number(tel.iha_enlem).toFixed(5)}, ${Number(tel.iha_boylam).toFixed(5)}`;
    document.getElementById("map-hss-clear").textContent = hssClr;

    const pitchPx = Math.max(-45, Math.min(45, pitch * 1.4));
    const horizonEl = document.getElementById("adi-horizon");
    if (horizonEl) {
      horizonEl.setAttribute("transform", `translate(70, 70) rotate(${-roll.toFixed(1)}) translate(0, ${pitchPx.toFixed(1)})`);
    }
    document.getElementById("att-angles").textContent = `P: ${pitch.toFixed(1)}° R: ${roll.toFixed(1)}°`;
  }

  const rivals = state.rivals || [];
  const dists = rivals.map((r) => r.distance_to_ownship_m).filter((d) => d != null);
  document.getElementById("map-tgt-dist").textContent = dists.length ? `${Math.min(...dists).toFixed(1)} m` : "-- m";

  const tbody = document.getElementById("scoreboard-body");
  const teams = (state.teams || []).filter((t) => Number(t.telemetry_count || 0) > 0 || Number(t.takim_numarasi) <= 3 || Number(t.total_score || 0) !== 0);
  if (teams.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">Takım telemetrisi bekleniyor...</td></tr>';
  } else {
    tbody.innerHTML = teams.map((t) => {
      const isOwn = Number(t.takim_numarasi) === 1;
      const fenceTxt = t.geofence_penalized ? '<span style="color:#ef4444">İHLAL</span>' : '<span style="color:#10b981">OK</span>';
      const kamiTxt = t.kamikaze_done ? '<span style="color:#10b981">OK (+300)</span>' : "--";
      return `<tr class="${isOwn ? "own-row" : ""}">
        <td><strong>#${t.takim_numarasi}</strong> ${isOwn ? "(BİZ)" : ""}</td>
        <td>${t.autonomous_lockons}</td>
        <td>${kamiTxt}</td>
        <td>${Number(t.hss_seconds || 0).toFixed(1)}</td>
        <td>${fenceTxt}</td>
        <td class="mono"><strong>${Number(t.total_score || 0).toFixed(0)}</strong></td>
      </tr>`;
    }).join("");
  }

  const hssDiv = document.getElementById("hss-controls-list");
  const hssKey = latestHssZones
    .map((z) => `${z.id}:${z.hssYaricap}:${z.active !== false ? 1 : 0}`)
    .join("|");
  if (hssKey !== lastHssRenderKey) {
    lastHssRenderKey = hssKey;
    hssDiv.innerHTML = latestHssZones.map((z) => {
      const active = z.active !== false;
      return `<div class="hss-row">
        <span>HSS #${z.id} (r=${z.hssYaricap}m)</span>
        <button class="btn-xs" onclick="toggleHss(${z.id}, ${!active})" style="border-color:${active ? "#ef4444" : "#10b981"};color:${active ? "#fca5a5" : "#6ee7b7"};">
          ${active ? "AKTİF (Kapat)" : "PASİF (Aç)"}
        </button>
      </div>`;
    }).join("");
  }

  const eventsEl = document.getElementById("event-log-list");
  const evs = (own && own.recent_events) || [];
  if (evs.length === 0) {
    eventsEl.innerHTML = '<li class="muted">Henüz hakem olayı yok</li>';
  } else {
    eventsEl.innerHTML = evs.slice().reverse().map((ev) => `<li>${ev.type} (${ev.pts >= 0 ? "+" : ""}${ev.pts}p)</li>`).join("");
  }
}

async function refreshSystemStatus() {
  try {
    const res = await fetch("/api/system/status");
    if (!res.ok) return;
    const data = await res.json();
    const env = data.environment || {};
    const cont = data.containers || {};
    const mproc = data.mission_process || {};

    document.getElementById("gpu-label").textContent = env.gpu_mode || "CPU";
    document.getElementById("gpu-dot").className = env.nvidia_docker ? "dot dot-ok" : "dot dot-warn";

    const simDot = document.getElementById("sim-dot");
    const simLbl = document.getElementById("sim-label");
    if (cont.sim_running) {
      simDot.className = "dot dot-ok";
      const gMode = cont.headless === true ? "HEADLESS" : cont.headless === false ? "3B GUI" : "AÇIK";
      simLbl.textContent = `SİM: ${gMode} (${cont.rival_count || 2} Rakip)`;
      if (!rivalSelectSynced && cont.rival_count) {
        const sel = document.getElementById("rival-count-select");
        if (sel) sel.value = String(cont.rival_count);
        rivalSelectSynced = true;
      }
    } else {
      simDot.className = "dot dot-err";
      simLbl.textContent = "SİM: KAPALI";
    }

    const mDot = document.getElementById("mission-dot");
    const mLbl = document.getElementById("mission-proc-label");
    if (mproc.running) {
      mDot.className = "dot dot-ok";
      mLbl.textContent = `GÖREV: ${String(mproc.mode || "competition").toUpperCase()}`;
    } else {
      mDot.className = "dot dot-warn";
      mLbl.textContent = "GÖREV: BEKLEMEDE";
    }

    const logs = data.logs || [];
    const pre = document.getElementById("mission-log-pre");
    if (logs.length > 0 && pre) {
      pre.textContent = logs.join("\n");
      pre.scrollTop = pre.scrollHeight;
    }

    const videos = data.videos || [];
    const btnVid = document.getElementById("btn-latest-mp4");
    if (videos.length > 0) {
      latestVideoUrl = videos[0].url;
      latestVideoName = `${videos[0].name} (${videos[0].size_mb} MB)`;
      btnVid.disabled = false;
    } else {
      latestVideoUrl = null;
      btnVid.disabled = true;
    }
  } catch (e) {
    // ignore transient poll error
  }
}

async function startSimulation(headless) {
  const rivalCount = Number(document.getElementById("rival-count-select").value || 2);
  showToast(headless ? `Hızlı simülasyon (${rivalCount} rakip) başlatılıyor...` : `3B Gazebo GUI (${rivalCount} rakip) başlatılıyor...`);
  try {
    const resp = await fetch("/api/system/sim/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ headless, rival_count: rivalCount }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Başlatılamadı");
    showToast(`Simülasyon başlatıldı (${data.gpu_mode}). 15s içinde SITL bağlanacak.`);
    refreshSystemStatus();
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

async function stopSimulation() {
  showToast("Simülasyon durduruluyor...");
  try {
    const resp = await fetch("/api/system/sim/stop", { method: "POST" });
    if (!resp.ok) throw new Error("Durdurulamadı");
    clearTrails();
    showToast("Simülasyon kapatıldı.");
    refreshSystemStatus();
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

async function startAutonomousMission(mode) {
  const rivalCount = Number(document.getElementById("rival-count-select").value || 2);
  try {
    const resp = await fetch("/api/system/mission/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, rival_count: rivalCount, detector: "auto" }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Görev başlatılamadı");
    showToast(mode === "competition"
      ? "Yarışma modu başladı: Uçak siz KAMİKAZE diyene kadar sürekli kilit avlayacak."
      : "Otomatik Demo başladı: Kalkış -> Kilit -> QR -> İniş.");
    refreshSystemStatus();
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

async function stopAutonomousMission() {
  try {
    await fetch("/api/system/mission/stop", { method: "POST" });
    showToast("Görev durduruldu ve MP4 kaydı kaydedildi.");
    refreshSystemStatus();
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

function toggleLogDrawer() {
  document.getElementById("log-drawer").classList.toggle("hidden");
}

function openLatestVideo() {
  if (!latestVideoUrl) return;
  document.getElementById("video-modal-title").textContent = latestVideoName || "Değerlendirme MP4";
  const player = document.getElementById("modal-video-player");
  player.src = `${latestVideoUrl}?t=${Date.now()}`;
  document.getElementById("video-modal").classList.remove("hidden");
}

function closeVideoModal() {
  const player = document.getElementById("modal-video-player");
  player.pause();
  player.src = "";
  document.getElementById("video-modal").classList.add("hidden");
}

function openCameraModal() {
  const modal = document.getElementById("camera-modal");
  const img = document.getElementById("modal-camera-img");
  if (!modal || !img) return;
  img.src = `/video_feed?t=${Date.now()}`;
  modal.classList.remove("hidden");
}

function closeCameraModal() {
  const modal = document.getElementById("camera-modal");
  const img = document.getElementById("modal-camera-img");
  if (img) img.src = "";
  if (modal) modal.classList.add("hidden");
}

function initPanelResizers() {
  const grid = document.getElementById("main-grid");
  const colResizer = document.getElementById("col-resizer");
  const rowResizer = document.getElementById("cam-height-resizer");
  const camWrap = document.getElementById("video-frame-wrap");

  if (camWrap) {
    camWrap.addEventListener("dblclick", openCameraModal);
  }

  window.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      closeCameraModal();
      closeVideoModal();
    }
  });

  if (grid && colResizer) {
    let draggingCol = false;
    colResizer.addEventListener("pointerdown", (evt) => {
      draggingCol = true;
      colResizer.classList.add("dragging");
      colResizer.setPointerCapture(evt.pointerId);
      evt.preventDefault();
    });
    colResizer.addEventListener("pointermove", (evt) => {
      if (!draggingCol) return;
      const rect = grid.getBoundingClientRect();
      const rel = Math.max(0.24, Math.min(0.78, (evt.clientX - rect.left) / Math.max(1, rect.width)));
      grid.style.setProperty("--left-col-fr", `${(rel * 2.45).toFixed(3)}fr`);
      grid.style.setProperty("--right-col-fr", `${((1 - rel) * 2.45).toFixed(3)}fr`);
      if (map) map.invalidateSize();
    });
    const endCol = () => {
      if (!draggingCol) return;
      draggingCol = false;
      colResizer.classList.remove("dragging");
      if (map) map.invalidateSize();
    };
    colResizer.addEventListener("pointerup", endCol);
    colResizer.addEventListener("pointercancel", endCol);
    colResizer.addEventListener("dblclick", () => {
      grid.style.setProperty("--left-col-fr", "1.45fr");
      grid.style.setProperty("--right-col-fr", "1fr");
      if (map) map.invalidateSize();
    });
  }

  if (rowResizer && camWrap) {
    let draggingRow = false;
    let startY = 0;
    let startH = 210;
    rowResizer.addEventListener("pointerdown", (evt) => {
      draggingRow = true;
      startY = evt.clientY;
      startH = camWrap.getBoundingClientRect().height;
      rowResizer.classList.add("dragging");
      rowResizer.setPointerCapture(evt.pointerId);
      evt.preventDefault();
    });
    rowResizer.addEventListener("pointermove", (evt) => {
      if (!draggingRow) return;
      const nextH = Math.round(Math.max(150, Math.min(580, startH + (evt.clientY - startY))));
      document.documentElement.style.setProperty("--cam-height", `${nextH}px`);
    });
    const endRow = () => {
      if (!draggingRow) return;
      draggingRow = false;
      rowResizer.classList.remove("dragging");
    };
    rowResizer.addEventListener("pointerup", endRow);
    rowResizer.addEventListener("pointercancel", endRow);
    rowResizer.addEventListener("dblclick", () => {
      document.documentElement.style.setProperty("--cam-height", "210px");
    });
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws/telemetry`;
  const wsDot = document.getElementById("ws-dot");
  const wsLbl = document.getElementById("ws-label");

  wsConn = new WebSocket(url);
  wsConn.onopen = () => { wsDot.className = "dot dot-ok"; wsLbl.textContent = "WS CANLI"; };
  wsConn.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data);
      updateStaticArenaLayers(data);
      updateUavsOnMap(data);
      updateTelemetryAndHud(data);
    } catch (err) {
      console.error("WS parse error", err);
    }
  };
  wsConn.onclose = () => {
    wsDot.className = "dot dot-warn";
    wsLbl.textContent = "YENİDEN BAĞLANIYOR";
    setTimeout(connectWebSocket, 1500);
  };
}

async function sendMissionCommand(cmd) {
  try {
    const resp = await fetch("/api/command/mission", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: cmd }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Komut başarısız");
    showToast(`Komut gönderildi: ${data.command}`);
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

async function toggleHss(zoneId, active) {
  try {
    const resp = await fetch("/api/command/hss", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ zone_id: zoneId, active }),
    });
    if (!resp.ok) throw new Error("HSS güncellenemedi");
    showToast(`HSS #${zoneId} -> ${active ? "AKTİF" : "PASİF"}`);
  } catch (err) {
    showToast(`HSS Hatası: ${err.message}`);
  }
}

async function resetMatch() {
  try {
    const resp = await fetch("/api/command/reset", { method: "POST" });
    if (!resp.ok) throw new Error("Sıfırlama başarısız");
    clearTrails();
    showToast("Yarışma skoru sıfırlandı");
  } catch (err) {
    showToast(`Hata: ${err.message}`);
  }
}

function centerArena() {
  if (!map) return;
  if (geofenceLayer) map.fitBounds(geofenceLayer.getBounds(), { padding: [16, 16] });
  else map.setView([37.9776, 41.8417], 16);
}

function toggleFollowOwnship() {
  followOwnship = !followOwnship;
  document.getElementById("btn-follow").textContent = `Takip: ${followOwnship ? "AÇIK" : "KAPALI"}`;
}

function clearTrails() {
  Object.keys(trailHistory).forEach((tid) => {
    trailHistory[tid] = [];
    if (uavTrails[tid]) uavTrails[tid].setLatLngs([]);
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  initMap();
  initPanelResizers();
  refreshSystemStatus();
  setInterval(refreshSystemStatus, 2000);
  try {
    const res = await fetch("/api/state");
    if (res.ok) {
      const data = await res.json();
      updateStaticArenaLayers(data);
      updateUavsOnMap(data);
      updateTelemetryAndHud(data);
    }
  } catch (e) { /* WS retry handles initial load */ }
  connectWebSocket();
});
