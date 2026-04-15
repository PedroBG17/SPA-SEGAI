import './style.css';
import { Chart, registerables } from 'chart.js';
Chart.register(...registerables);

/* ══════════════════════════════════════════════════════
   SEGAI — Real-Time Surveillance Dashboard
   WebSocket + REST API Integration
   ══════════════════════════════════════════════════════ */

const API_BASE = 'http://localhost:8900';
const WS_STREAM = 'ws://localhost:8900/ws/stream';

// ─── State ───────────────────────────────
interface CameraData {
  cam_id: string; name: string; location: string;
  is_online: boolean; fps: number; resolution: number[];
  frame_b64?: string; detections?: { persons: number; faces: number; known: number; unknown: number };
  processing_ms?: number;
}

interface AlertData {
  id: string; type: string; priority: string; icon: string;
  title: string; camera_id: string; camera_name: string;
  location: string; time: string; datetime: string;
  description: string; acknowledged: boolean;
}

let cameras: CameraData[] = [];
let alerts: AlertData[] = [];
let wsStream: WebSocket | null = null;
let isBackendConnected = false;
let totalDetections = 0;
let alertCounter = 0;
const startTime = Date.now();

// ─── Fallback Demo Data ──────────────────
const DEMO_CAMERAS: CameraData[] = [
  { cam_id: 'CAM-01', name: 'Cámara Sala', location: 'Casa - Sala Principal', is_online: false, fps: 0, resolution: [1280, 720] },
  { cam_id: 'CAM-02', name: 'Cámara Entrada', location: 'Casa - Entrada', is_online: false, fps: 0, resolution: [1280, 720] },
];

const ALERT_ICONS: Record<string, string> = {
  unknown_face: '👤', known_face: '✅', person_detected: '🚶',
  intrusion: '🚨', loitering: '🕐', crowd: '👥',
  camera_offline: '📷', camera_online: '📹', system: '⚙️',
};

// ─── WebSocket Connection ────────────────
function connectWebSocket() {
  // Stream WS (video frames + detections)
  wsStream = new WebSocket(WS_STREAM);

  wsStream.onopen = () => {
    isBackendConnected = true;
    updateConnectionStatus(true);
    console.log('✅ WebSocket Stream conectado');
  };

  wsStream.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === 'frame') {
        handleFrameUpdate(msg);
      } else if (msg.type === 'alert') {
        handleAlertEvent(msg.data);
      } else if (msg.type === 'heartbeat') {
        updatePipelineStats(msg.stats);
        updateAlertStats(msg.alerts);
      }
    } catch (e) { /* silent */ }
  };

  wsStream.onclose = () => {
    isBackendConnected = false;
    updateConnectionStatus(false);
    console.log('❌ WebSocket desconectado. Reintentando en 3s...');
    setTimeout(connectWebSocket, 3000);
  };

  wsStream.onerror = () => {
    isBackendConnected = false;
    updateConnectionStatus(false);
  };
}

function updateConnectionStatus(connected: boolean) {
  const dot = document.getElementById('connection-dot');
  const text = document.getElementById('connection-text');
  if (dot) {
    dot.className = connected ? 'status-dot online' : 'status-dot offline';
  }
  if (text) {
    text.textContent = connected ? 'Backend Conectado' : 'Sin conexión al backend';
  }
  // Update camera status
  const statOnline = document.getElementById('stat-cameras-count');
  if (statOnline && connected) {
    const online = cameras.filter(c => c.is_online).length;
    statOnline.textContent = String(online);
  }
}

// ─── Frame Updates ───────────────────────
function handleFrameUpdate(msg: any) {
  const camId = msg.cam_id;
  const frameB64 = msg.frame;
  const detections = msg.detections;
  const processingMs = msg.processing_ms;

  // Update camera data
  let cam = cameras.find(c => c.cam_id === camId);
  if (!cam) {
    cam = { cam_id: camId, name: camId, location: '', is_online: true, fps: 0, resolution: [1280, 720] };
    cameras.push(cam);
  }
  cam.frame_b64 = frameB64;
  cam.detections = detections;
  cam.processing_ms = processingMs;
  cam.is_online = true;

  // Update image in DOM
  const imgElements = document.querySelectorAll(`img[data-cam-feed="${camId}"]`);
  imgElements.forEach(img => {
    (img as HTMLImageElement).src = `data:image/jpeg;base64,${frameB64}`;
  });

  // Update detection overlay text
  const detOverlays = document.querySelectorAll(`[data-cam-detections="${camId}"]`);
  detOverlays.forEach(el => {
    if (detections) {
      (el as HTMLElement).textContent = `👤${detections.persons} 😐${detections.faces} ✅${detections.known} ❓${detections.unknown}`;
    }
  });

  // Update processing time
  const procElements = document.querySelectorAll(`[data-cam-proc="${camId}"]`);
  procElements.forEach(el => {
    (el as HTMLElement).textContent = `${processingMs?.toFixed(0) || 0}ms`;
  });

  // Update global counters
  if (detections) {
    totalDetections += detections.persons;
    const det = document.getElementById('stat-detections-count');
    if (det) det.textContent = String(totalDetections);
  }
}

// ─── Alert Events ────────────────────────
function handleAlertEvent(data: any) {
  const alert: AlertData = {
    id: data.id, type: data.type, priority: data.priority,
    icon: ALERT_ICONS[data.type] || '📋',
    title: data.title, camera_id: data.camera_id,
    camera_name: data.camera_name, location: data.location,
    time: data.time, datetime: data.datetime,
    description: data.description, acknowledged: data.acknowledged,
  };

  alerts.unshift(alert);
  if (alerts.length > 100) alerts.pop();
  alertCounter++;

  // Update feed
  const feed = document.getElementById('alerts-feed');
  if (feed) {
    feed.insertAdjacentHTML('afterbegin', renderAlertItem(alert));
    if (feed.children.length > 20) feed.lastElementChild?.remove();
  }

  // Update badge
  const badge = document.getElementById('nav-alert-badge');
  if (badge) badge.textContent = String(Math.min(alerts.length, 99));
  const notifBadge = document.getElementById('notification-badge');
  if (notifBadge) notifBadge.textContent = String(Math.min(alertCounter % 10 + 1, 9));

  // Update alert count stat
  const statAlerts = document.getElementById('stat-alerts-count');
  if (statAlerts) statAlerts.textContent = String(alerts.filter(a => a.priority === 'critical').length);

  // Toast for critical/warning
  if (alert.priority === 'critical' || alert.priority === 'warning') {
    showToast(alert);
  }
}

function updatePipelineStats(stats: any) {
  if (!stats) return;
  const det = document.getElementById('stat-detections-count');
  if (det && stats.total_persons_detected) det.textContent = String(stats.total_persons_detected);
}

function updateAlertStats(stats: any) {
  if (!stats) return;
  const el = document.getElementById('stat-alerts-count');
  if (el) el.textContent = String(stats.critical || 0);
}

// ─── Fetch Initial Data ──────────────────
async function fetchInitialData() {
  try {
    const res = await fetch(`${API_BASE}/api/status`);
    if (res.ok) {
      const data = await res.json();
      isBackendConnected = true;
      updateConnectionStatus(true);

      // Cameras
      if (data.cameras?.list) {
        cameras = data.cameras.list;
        renderCameraGrid();
        const statOnline = document.getElementById('stat-cameras-count');
        if (statOnline) statOnline.textContent = String(data.cameras.online);
      }

      // Storage
      if (data.pipeline?.storage) {
        const storageEl = document.getElementById('stat-storage-count');
        if (storageEl) storageEl.textContent = `${data.pipeline.storage.total_size_gb || 0}`;
      }
    }
  } catch {
    console.log('⚠️ Backend no disponible, usando modo demo');
    cameras = DEMO_CAMERAS;
    renderCameraGrid();
  }

  // Fetch alerts
  try {
    const res = await fetch(`${API_BASE}/api/alerts?limit=50`);
    if (res.ok) {
      alerts = await res.json();
      renderAlertsFeed();
    }
  } catch { /* use empty alerts */ }
}

// ─── Navigation ──────────────────────────
function initNavigation() {
  document.querySelectorAll('.nav-item[data-page]').forEach(item => {
    item.addEventListener('click', (e) => {
      e.preventDefault();
      const page = (item as HTMLElement).dataset.page!;
      document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
      item.classList.add('active');
      document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
      document.getElementById(`page-${page}`)?.classList.add('active');
      if (page === 'live') renderLiveGrid();
      if (page === 'analytics') initAnalyticsCharts();
      if (page === 'alerts') renderAlertsTable();
      if (page === 'map') renderMapMarkers();
    });
  });
}

function initSidebar() {
  const toggle = document.getElementById('sidebar-toggle')!;
  const sidebar = document.getElementById('sidebar')!;
  toggle.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
    sidebar.classList.toggle('open');
  });
}

// ─── Clock ───────────────────────────────
function initClock() {
  const update = () => {
    const now = new Date();
    const dateEl = document.querySelector('.datetime-date') as HTMLElement;
    const timeEl = document.querySelector('.datetime-time') as HTMLElement;
    if (dateEl) dateEl.textContent = now.toLocaleDateString('es-ES', { weekday: 'short', day: '2-digit', month: 'short', year: 'numeric' });
    if (timeEl) timeEl.textContent = now.toLocaleTimeString('es-ES');
    const uptimeEl = document.getElementById('uptime');
    if (uptimeEl) {
      const s = Math.floor((now.getTime() - startTime) / 1000);
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
      uptimeEl.textContent = `Uptime: ${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}`;
    }
  };
  update();
  setInterval(update, 1000);
}

// ─── Camera Feeds (Real-Time) ────────────
function renderCameraFeed(cam: CameraData): string {
  const isOnline = cam.is_online;
  const imgSrc = cam.frame_b64
    ? `data:image/jpeg;base64,${cam.frame_b64}`
    : (isOnline ? `${API_BASE}/api/cameras/${cam.cam_id}/snapshot` : '');

  const detText = cam.detections
    ? `👤${cam.detections.persons} 😐${cam.detections.faces} ✅${cam.detections.known}`
    : '';

  return `<div class="camera-feed ${isOnline ? '' : 'offline'}" data-cam="${cam.cam_id}">
    ${isOnline || cam.frame_b64
      ? `<img src="${imgSrc}" alt="${cam.name}" data-cam-feed="${cam.cam_id}" />`
      : `<div class="camera-offline-overlay"><span class="offline-icon">📷</span><span>Esperando conexión...</span><span class="offline-hint">${cam.cam_id}</span></div>`
    }
    <div class="camera-overlay">
      <div class="camera-top">
        <span class="camera-label"><span class="cam-dot ${isOnline ? 'online' : 'offline'}"></span>${cam.cam_id}</span>
        ${isOnline ? '<span class="camera-rec">● REC</span>' : '<span class="camera-offline-badge">OFFLINE</span>'}
      </div>
      <div class="camera-bottom">
        <span class="camera-time" data-cam-time="${cam.cam_id}">${new Date().toLocaleTimeString('es-ES')}</span>
        <span class="camera-detections" data-cam-detections="${cam.cam_id}">${detText}</span>
        <span class="camera-proc" data-cam-proc="${cam.cam_id}">${cam.processing_ms ? cam.processing_ms.toFixed(0) + 'ms' : ''}</span>
      </div>
    </div>
  </div>`;
}

function renderCameraGrid() {
  const grid = document.getElementById('camera-grid');
  if (!grid) return;
  const cams = cameras.length > 0 ? cameras : DEMO_CAMERAS;
  grid.innerHTML = cams.map(c => renderCameraFeed(c)).join('');
  // Update timestamps
  setInterval(() => {
    document.querySelectorAll('[data-cam-time]').forEach(el => {
      (el as HTMLElement).textContent = new Date().toLocaleTimeString('es-ES');
    });
  }, 1000);
}

function initGridToggle() {
  document.querySelectorAll('.grid-btn[data-grid]').forEach(btn => {
    btn.addEventListener('click', () => {
      const grid = document.getElementById('camera-grid')!;
      const size = (btn as HTMLElement).dataset.grid!;
      document.querySelectorAll('.grid-btn[data-grid]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      grid.className = `camera-grid grid-${size}`;
      const cams = cameras.length > 0 ? cameras : DEMO_CAMERAS;
      grid.innerHTML = cams.slice(0, size === '3' ? 6 : size === 'full' ? cams.length : cams.length).map(c => renderCameraFeed(c)).join('');
    });
  });
}

// ─── Live View Page ──────────────────────
function renderLiveGrid() {
  const grid = document.getElementById('live-full-grid');
  if (!grid) return;
  const cams = cameras.length > 0 ? cameras : DEMO_CAMERAS;
  grid.innerHTML = cams.map(c => renderCameraFeed(c)).join('');
  document.querySelectorAll('.grid-btn[data-livegrid]').forEach(btn => {
    btn.addEventListener('click', () => {
      const size = (btn as HTMLElement).dataset.livegrid!;
      document.querySelectorAll('.grid-btn[data-livegrid]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      grid.className = `live-full-grid grid-${size}`;
    });
  });
}

// ─── Alerts Feed ─────────────────────────
function renderAlertItem(a: AlertData): string {
  const icon = a.icon || ALERT_ICONS[a.type] || '📋';
  const priority = a.priority || 'info';
  return `<div class="alert-item ${priority}" data-alert-id="${a.id}">
    <div class="alert-icon">${icon}</div>
    <div class="alert-info">
      <div class="alert-title">${a.title}</div>
      <div class="alert-meta"><span>${a.camera_id || a.camera_name}</span><span>${a.location}</span></div>
    </div>
    <span class="alert-time">${a.time || ''}</span>
  </div>`;
}

function renderAlertsFeed() {
  const feed = document.getElementById('alerts-feed');
  if (!feed) return;
  feed.innerHTML = alerts.slice(0, 20).map(renderAlertItem).join('');
}

function initAlertFilters() {
  document.querySelectorAll('.filter-btn[data-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const filter = (btn as HTMLElement).dataset.filter!;
      const feed = document.getElementById('alerts-feed')!;
      const filtered = filter === 'all' ? alerts : alerts.filter(a => a.priority === filter);
      feed.innerHTML = filtered.slice(0, 20).map(renderAlertItem).join('');
    });
  });
}

// Demo alert engine (fallback when backend disconnected)
function startDemoAlertEngine() {
  const TEMPLATES = [
    { type: 'person_detected', priority: 'info', title: 'Persona detectada', cam: 'CAM-01' },
    { type: 'unknown_face', priority: 'warning', title: 'Rostro no identificado', cam: 'CAM-02' },
    { type: 'intrusion', priority: 'critical', title: 'Movimiento en zona restringida', cam: 'CAM-01' },
  ];
  setInterval(() => {
    if (isBackendConnected) return; // Backend provides real alerts
    const t = TEMPLATES[Math.floor(Math.random() * TEMPLATES.length)];
    const now = new Date();
    handleAlertEvent({
      id: String(++alertCounter),
      type: t.type, priority: t.priority, title: t.title,
      camera_id: t.cam, camera_name: t.cam, location: 'Demo',
      time: now.toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      datetime: now.toISOString(), description: '', acknowledged: false,
    });
  }, 10000 + Math.random() * 15000);
}

// ─── Alerts Table (Alerts Page) ──────────
function renderAlertsTable() {
  const tbody = document.getElementById('alerts-table-body');
  if (!tbody) return;
  tbody.innerHTML = alerts.map(a => `<tr>
    <td><span class="priority-badge ${a.priority}">${a.priority === 'critical' ? 'Crítica' : a.priority === 'warning' ? 'Alerta' : 'Info'}</span></td>
    <td>${a.icon || ALERT_ICONS[a.type] || '📋'} ${a.title}</td>
    <td><span style="font-family:var(--font-mono);font-size:0.78rem">${a.camera_id}</span></td>
    <td>${a.location}</td>
    <td style="font-family:var(--font-mono)">${a.time}</td>
    <td><span class="status-badge ${a.acknowledged ? 'resolved' : 'active'}">${a.acknowledged ? 'Resuelta' : 'Activa'}</span></td>
    <td><button class="btn-sm" onclick="acknowledgeAlert('${a.id}')">✓</button></td>
  </tr>`).join('');
}

// ─── Toast Notifications ─────────────────
function showToast(alert: AlertData) {
  const container = document.getElementById('toast-container')!;
  const toast = document.createElement('div');
  toast.className = `toast ${alert.priority}`;
  toast.innerHTML = `<span class="toast-icon">${alert.icon}</span>
    <div class="toast-content">
      <div class="toast-title">${alert.title}</div>
      <div class="toast-message">${alert.camera_id} — ${alert.location}</div>
    </div>`;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 5000);
}

// ─── Acknowledge Alert ───────────────────
async function acknowledgeAlert(alertId: string) {
  try {
    await fetch(`${API_BASE}/api/alerts/${alertId}/acknowledge`, { method: 'POST' });
    const a = alerts.find(x => x.id === alertId);
    if (a) a.acknowledged = true;
    renderAlertsTable();
  } catch { /* silent */ }
}
(window as any).acknowledgeAlert = acknowledgeAlert;

// ─── Charts ──────────────────────────────
function initDetectionsChart() {
  const ctx = (document.getElementById('detections-chart') as HTMLCanvasElement)?.getContext('2d');
  if (!ctx) return;
  const labels = Array.from({length: 24}, (_, i) => `${String(i).padStart(2,'0')}:00`);
  const data = [12,8,5,3,2,4,15,38,52,61,48,43,55,62,58,49,53,67,72,58,45,38,28,18];
  new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Detecciones', data,
        borderColor: '#00d4ff', backgroundColor: 'rgba(0,212,255,0.08)',
        fill: true, tension: 0.4, pointRadius: 0,
        pointHoverRadius: 5, pointHoverBackgroundColor: '#00d4ff', borderWidth: 2,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b', font: { size: 10 }, maxTicksLimit: 8 } },
        y: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b', font: { size: 10 } } }
      }
    }
  });
}

function initTypesChart() {
  const ctx = (document.getElementById('types-chart') as HTMLCanvasElement)?.getContext('2d');
  if (!ctx) return;
  const data = [142, 58, 23, 15, 9];
  const labels = ['Personas', 'Vehículos', 'Rostros', 'Animales', 'Paquetes'];
  const colors = ['#00d4ff', '#a855f7', '#00ff88', '#ffaa00', '#ff3366'];
  new Chart(ctx, {
    type: 'doughnut',
    data: { labels, datasets: [{ data, backgroundColor: colors, borderWidth: 0, hoverOffset: 8 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: '70%', plugins: { legend: { display: false } } }
  });
  const legend = document.getElementById('types-legend')!;
  legend.innerHTML = labels.map((l, i) => `<div class="legend-item"><span class="legend-dot" style="background:${colors[i]}"></span>${l}: ${data[i]}</div>`).join('');
}

function initHeatmapChart() {
  const ctx = (document.getElementById('heatmap-chart') as HTMLCanvasElement)?.getContext('2d');
  if (!ctx) return;
  const labels = Array.from({length: 24}, (_, i) => `${String(i).padStart(2,'0')}h`);
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Eventos',
        data: [5,3,2,1,1,2,8,22,35,42,38,30,28,35,40,32,28,18,12,8,6,4,3,2],
        backgroundColor: labels.map((_, i) => {
          const val = [5,3,2,1,1,2,8,22,35,42,38,30,28,35,40,32,28,18,12,8,6,4,3,2][i];
          return `rgba(0,212,255,${Math.max(0.15, val / 42)})`;
        }),
        borderRadius: 3, borderSkipped: false,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 9 }, maxTicksLimit: 12 } },
        y: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b', font: { size: 10 } } }
      }
    }
  });
}

// ─── System Gauges ───────────────────────
interface GaugeData { label: string; value: number; max: number; unit: string; color: string; }
const GAUGES: GaugeData[] = [
  { label: 'CPU', value: 34, max: 100, unit: '%', color: '#00d4ff' },
  { label: 'RAM', value: 62, max: 100, unit: '%', color: '#a855f7' },
  { label: 'GPU', value: 45, max: 100, unit: '%', color: '#00ff88' },
  { label: 'Disco', value: 342, max: 2048, unit: 'GB', color: '#ffaa00' },
  { label: 'Red', value: 48, max: 1000, unit: 'Mbps', color: '#3b82f6' },
  { label: 'IA FPS', value: 24, max: 30, unit: 'fps', color: '#ff3366' },
];

function renderGauges() {
  const grid = document.getElementById('gauges-grid')!;
  grid.innerHTML = GAUGES.map((g, i) => {
    const pct = (g.value / g.max) * 100;
    const circumference = 2 * Math.PI * 34;
    const offset = circumference - (pct / 100) * circumference;
    return `<div class="gauge-item">
      <svg class="gauge-svg" viewBox="0 0 80 80">
        <circle class="gauge-circle-bg" cx="40" cy="40" r="34"/>
        <circle class="gauge-circle-fill" cx="40" cy="40" r="34"
          stroke="${g.color}" stroke-dasharray="${circumference}" stroke-dashoffset="${offset}"
          transform="rotate(-90 40 40)" id="gauge-fill-${i}"/>
        <text x="40" y="37" text-anchor="middle" fill="${g.color}" font-size="14" font-weight="800" font-family="'JetBrains Mono'">${g.unit === 'GB' ? g.value : pct.toFixed(0)}</text>
        <text x="40" y="50" text-anchor="middle" fill="#64748b" font-size="9" font-family="Inter">${g.unit}</text>
      </svg>
      <span class="gauge-label">${g.label}</span>
    </div>`;
  }).join('');
}

function animateGauges() {
  setInterval(() => {
    GAUGES.forEach((g, i) => {
      const delta = (Math.random() - 0.5) * 8;
      if (g.label === 'Disco') return;
      g.value = Math.max(5, Math.min(g.max * 0.95, g.value + delta));
      const pct = (g.value / g.max) * 100;
      const circumference = 2 * Math.PI * 34;
      const offset = circumference - (pct / 100) * circumference;
      const fill = document.getElementById(`gauge-fill-${i}`);
      if (fill) {
        fill.setAttribute('stroke-dashoffset', String(offset));
        const textEl = fill.nextElementSibling;
        if (textEl) textEl.textContent = pct.toFixed(0);
      }
    });
  }, 3000);
}

// ─── Map Page ────────────────────────────
function renderMapMarkers() {
  const cams = cameras.length > 0 ? cameras : DEMO_CAMERAS;
  const positions = [
    { x: 20, y: 30 }, { x: 70, y: 60 }, { x: 45, y: 20 }, { x: 80, y: 40 },
  ];
  const markers = document.getElementById('camera-markers');
  if (!markers) return;
  markers.innerHTML = cams.map((c, i) => {
    const pos = positions[i % positions.length];
    return `<div class="camera-marker ${c.is_online ? '' : 'offline'}" style="left:${pos.x}%;top:${pos.y}%" data-cam="${c.cam_id}">
      <span class="camera-marker-label">${c.cam_id} — ${c.name}</span>
    </div>`;
  }).join('');

  const list = document.getElementById('map-camera-list');
  if (!list) return;
  list.innerHTML = cams.map(c =>
    `<div class="map-cam-item" data-cam="${c.cam_id}">
      <span class="map-cam-dot ${c.is_online ? 'online' : 'offline'}"></span>
      <div class="map-cam-info">
        <div class="map-cam-name">${c.cam_id} — ${c.name}</div>
        <div class="map-cam-location">${c.location}</div>
      </div>
    </div>`
  ).join('');
}

// ─── Analytics Charts ────────────────────
let analyticsInitialized = false;
function initAnalyticsCharts() {
  if (analyticsInitialized) return;
  analyticsInitialized = true;
  const cams = cameras.length > 0 ? cameras : DEMO_CAMERAS;

  const trendCtx = (document.getElementById('analytics-trend-chart') as HTMLCanvasElement)?.getContext('2d');
  if (trendCtx) {
    new Chart(trendCtx, {
      type: 'line',
      data: {
        labels: ['Lun','Mar','Mié','Jue','Vie','Sáb','Dom'],
        datasets: [
          { label: 'Personas', data: [180,210,195,240,220,90,65], borderColor: '#00d4ff', backgroundColor: 'rgba(0,212,255,0.05)', fill: true, tension: 0.4, borderWidth: 2, pointRadius: 3 },
          { label: 'Rostros', data: [60,75,82,70,88,45,30], borderColor: '#a855f7', backgroundColor: 'rgba(168,85,247,0.05)', fill: true, tension: 0.4, borderWidth: 2, pointRadius: 3 },
          { label: 'Alertas', data: [5,8,3,12,7,2,1], borderColor: '#ff3366', backgroundColor: 'rgba(255,51,102,0.05)', fill: true, tension: 0.4, borderWidth: 2, pointRadius: 3 },
        ]
      },
      options: { responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#94a3b8', usePointStyle: true, pointStyle: 'circle' } } },
        scales: { x: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b' } }, y: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b' } } }
      }
    });
  }

  const camCtx = (document.getElementById('analytics-camera-chart') as HTMLCanvasElement)?.getContext('2d');
  if (camCtx) {
    new Chart(camCtx, {
      type: 'bar',
      data: {
        labels: cams.map(c => c.cam_id),
        datasets: [{ label: 'Detecciones', data: cams.map(() => Math.floor(Math.random() * 80 + 20)), backgroundColor: '#00d4ff80', borderColor: '#00d4ff', borderWidth: 1, borderRadius: 4 }]
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
        scales: { x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 10 } } }, y: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b' } } }
      }
    });
  }

  const zoneCtx = (document.getElementById('analytics-zone-chart') as HTMLCanvasElement)?.getContext('2d');
  if (zoneCtx) {
    new Chart(zoneCtx, {
      type: 'polarArea',
      data: {
        labels: cams.map(c => c.name),
        datasets: [{ data: cams.map(() => Math.floor(Math.random() * 100 + 20)), backgroundColor: ['rgba(0,212,255,0.5)','rgba(168,85,247,0.5)','rgba(0,255,136,0.5)','rgba(255,170,0,0.5)'], borderWidth: 0 }]
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: '#94a3b8', font: { size: 11 } } } },
        scales: { r: { grid: { color: 'rgba(100,116,139,0.1)' }, ticks: { display: false } } }
      }
    });
  }

  const aiCtx = (document.getElementById('analytics-ai-chart') as HTMLCanvasElement)?.getContext('2d');
  if (aiCtx) {
    new Chart(aiCtx, {
      type: 'bar',
      data: {
        labels: ['Persona', 'Rostro Conocido', 'Rostro Desconocido', 'Merodeo', 'Intrusión'],
        datasets: [{
          label: 'Eventos', data: [142, 18, 5, 8, 2],
          backgroundColor: ['#00d4ff','#00ff88','#ff3366','#ffaa00','#a855f7'],
          borderRadius: 4, borderSkipped: false,
        }]
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { grid: { color: 'rgba(100,116,139,0.08)' }, ticks: { color: '#64748b' } }, y: { grid: { display: false }, ticks: { color: '#94a3b8', font: { size: 11 } } } }
      }
    });
  }
}

// ─── Frigate NVR Integration ─────────────
async function fetchFrigateData() {
  // Fetch Frigate status
  try {
    const res = await fetch(`${API_BASE}/api/frigate/status`);
    if (res.ok) {
      const info = await res.json();
      const connected = info.connected;

      // Update connection indicator
      const dot = document.getElementById('frigate-dot');
      const text = document.getElementById('frigate-conn-text');
      const statusDot = document.getElementById('frigate-status-dot');
      if (dot) dot.className = `status-dot ${connected ? 'online' : 'offline'}`;
      if (text) text.textContent = connected ? 'Frigate Conectado' : 'Frigate Desconectado';
      if (statusDot) statusDot.className = `svc-status-dot ${connected ? 'online' : 'offline'}`;

      if (connected) {
        // Version badge
        const vBadge = document.getElementById('frigate-version-badge');
        if (vBadge) {
          vBadge.textContent = `v${info.version || '?'}`;
          vBadge.className = 'ai-status-badge active';
        }

        // Stats
        const camCount = document.getElementById('frigate-cam-count');
        const camOnline = document.getElementById('frigate-cam-online');
        const detSpeed = document.getElementById('frigate-detector-speed');
        const uptime = document.getElementById('frigate-uptime');
        if (camCount) camCount.textContent = String(info.cameras_count || 0);
        if (camOnline) camOnline.textContent = String(info.cameras_online || 0);

        // Detector speed
        const detKey = Object.keys(info).find(k => k.startsWith('detector_'));
        if (detKey && detSpeed) {
          detSpeed.textContent = `${info[detKey].inference_speed_ms?.toFixed(0) || '?'}ms`;
        }

        // Uptime
        if (uptime && info.uptime) {
          const hrs = Math.floor(info.uptime / 3600);
          const mins = Math.floor((info.uptime % 3600) / 60);
          uptime.textContent = hrs > 24 ? `${Math.floor(hrs/24)}d ${hrs%24}h` : `${hrs}h ${mins}m`;
        }

        // Update cameras count in stat card
        const statOnline = document.getElementById('stat-cameras-online');
        if (statOnline) {
          const localOnline = cameras.filter(c => c.is_online).length;
          statOnline.textContent = String(localOnline + (info.cameras_online || 0));
        }
      }
    }
  } catch { /* Frigate not available */ }

  // Fetch Frigate cameras
  try {
    const res = await fetch(`${API_BASE}/api/frigate/cameras`);
    if (res.ok) {
      const frigCams = await res.json();
      const grid = document.getElementById('frigate-cameras-grid');
      if (grid && frigCams.length > 0) {
        grid.innerHTML = frigCams.map((cam: any) => `
          <div class="card infra-service-card">
            <div class="svc-header">
              <div class="svc-status-dot ${cam.is_online ? 'online' : 'offline'}"></div>
              <h3>${cam.name}</h3>
              <span class="svc-port">${cam.resolution}</span>
            </div>
            <div class="svc-stats">
              <span>FPS: <strong>${cam.fps}</strong></span>
              <span>Detect: <strong>${cam.detect ? '✅' : '❌'}</strong></span>
              <span>Record: <strong>${cam.record ? '✅' : '❌'}</strong></span>
            </div>
            <div style="margin-top:8px">
              <span style="font-size:0.7rem;color:var(--text-muted)">Objetos: </span>
              ${cam.objects.map((o: string) => `<span class="ai-class" style="font-size:0.65rem;padding:2px 6px">${o}</span>`).join(' ')}
            </div>
            ${cam.zones?.length ? `<div style="margin-top:6px">
              <span style="font-size:0.7rem;color:var(--text-muted)">Zonas: </span>
              ${cam.zones.map((z: string) => `<span class="ai-class" style="font-size:0.65rem;padding:2px 6px;background:rgba(168,85,247,0.15)">${z}</span>`).join(' ')}
            </div>` : ''}
            <div style="margin-top:8px;display:flex;gap:6px">
              <img src="${API_BASE}/api/frigate/cameras/${cam.name}/snapshot?quality=40" 
                   alt="${cam.name}" 
                   style="width:100%;border-radius:6px;aspect-ratio:16/9;object-fit:cover;opacity:0.9"
                   onerror="this.style.display='none'" />
            </div>
          </div>
        `).join('');
      } else if (grid) {
        grid.innerHTML = `<div class="card infra-service-card" style="text-align:center;padding:30px;grid-column:1/-1">
          <span style="color:var(--text-muted);font-size:0.82rem">⚠️ No se detectaron cámaras en Frigate. Verifica que Frigate esté corriendo y tenga cámaras configuradas.</span>
        </div>`;
      }
    }
  } catch { /* silent */ }

  // Fetch Frigate events for the alerts feed
  try {
    const res = await fetch(`${API_BASE}/api/frigate/events?limit=10&has_snapshot=true`);
    if (res.ok) {
      const events = await res.json();
      events.forEach((evt: any) => {
        if (evt.is_active) {
          handleAlertEvent({
            id: `frg-${evt.id}`,
            type: evt.label === 'person' ? 'person_detected' : 'system',
            priority: evt.label === 'person' ? 'warning' : 'info',
            title: `${evt.label} detectado (Frigate)`,
            camera_id: `FRG-${evt.camera}`,
            camera_name: evt.camera,
            location: `Frigate NVR`,
            time: new Date(evt.start_time * 1000).toLocaleTimeString('es-ES'),
            datetime: new Date(evt.start_time * 1000).toISOString(),
            description: `Score: ${(evt.score * 100).toFixed(0)}%`,
            acknowledged: false,
          });
        }
      });
    }
  } catch { /* silent */ }
}

// Refresh Frigate data periodically
function startFrigateRefresh() {
  fetchFrigateData();
  setInterval(fetchFrigateData, 30000); // Every 30 seconds
}

// ─── Camera Fullscreen Modal ─────────────
let expandedCamId: string | null = null;
let camModalInterval: ReturnType<typeof setInterval> | null = null;

function openCameraModal(camId: string) {
  const backdrop = document.getElementById('cam-modal-backdrop')!;
  const modalImg = document.getElementById('cam-modal-img') as HTMLImageElement;
  const modalLabel = document.getElementById('cam-modal-label')!;
  const modalName = document.getElementById('cam-modal-name')!;
  const modalDet = document.getElementById('cam-modal-detections')!;
  const modalProc = document.getElementById('cam-modal-proc')!;
  const modalTime = document.getElementById('cam-modal-time')!;

  expandedCamId = camId;

  // Find camera data
  const cam = cameras.find(c => c.cam_id === camId);
  const camName = cam?.name || camId;
  const camLocation = cam?.location || '';

  modalLabel.textContent = camId;
  modalName.textContent = `${camName}${camLocation ? ' — ' + camLocation : ''}`;

  // Set initial frame from existing feed image
  const feedImg = document.querySelector(`img[data-cam-feed="${camId}"]`) as HTMLImageElement;
  if (feedImg?.src) modalImg.src = feedImg.src;

  // Open with animation
  backdrop.classList.add('open');
  document.body.style.overflow = 'hidden';

  // Live update loop for the modal
  if (camModalInterval) clearInterval(camModalInterval);
  camModalInterval = setInterval(() => {
    if (!expandedCamId) return;
    // Sync frame from the background feed
    const srcImg = document.querySelector(`img[data-cam-feed="${expandedCamId}"]`) as HTMLImageElement;
    if (srcImg?.src && modalImg) modalImg.src = srcImg.src;
    // Sync detections overlay
    const detEl = document.querySelector(`[data-cam-detections="${expandedCamId}"]`);
    if (detEl && modalDet) modalDet.textContent = detEl.textContent || '';
    const procEl = document.querySelector(`[data-cam-proc="${expandedCamId}"]`);
    if (procEl && modalProc) modalProc.textContent = procEl.textContent || '';
    // Update time
    modalTime.textContent = new Date().toLocaleTimeString('es-ES');
  }, 60); // ~16fps sync
}

function closeCameraModal() {
  const backdrop = document.getElementById('cam-modal-backdrop')!;
  backdrop.classList.remove('open');
  document.body.style.overflow = '';
  expandedCamId = null;
  if (camModalInterval) { clearInterval(camModalInterval); camModalInterval = null; }
}

function initCameraModal() {
  // Clicking any camera feed opens the modal
  document.addEventListener('click', (e) => {
    const feed = (e.target as HTMLElement).closest('.camera-feed') as HTMLElement;
    if (feed && !expandedCamId) {
      const camId = feed.dataset.cam;
      if (camId) openCameraModal(camId);
    }
  });

  // Close button
  document.getElementById('cam-modal-close')?.addEventListener('click', (e) => {
    e.stopPropagation();
    closeCameraModal();
  });

  // Click on backdrop (outside modal) to close
  document.getElementById('cam-modal-backdrop')?.addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeCameraModal();
  });

  // Keyboard: Escape to close
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && expandedCamId) closeCameraModal();
  });
}

// ─── Settings Management ─────────────────
async function loadSettings() {
  try {
    const res = await fetch(`${API_BASE}/api/settings`);
    if (!res.ok) return;
    const data = await res.json();

    // Hardware info
    const hw = data.hardware || {};
    const hwDevice = document.getElementById('hw-device');
    const hwCpu = document.getElementById('hw-cpu');
    const hwRam = document.getElementById('hw-ram');
    const hwOs = document.getElementById('hw-os');
    if (hwDevice) hwDevice.textContent = `${hw.device_type || 'CPU'} (${hw.device || 'cpu'})`;
    if (hwCpu) hwCpu.textContent = hw.cpu || '—';
    if (hwRam) hwRam.textContent = hw.ram_total_gb ? `${hw.ram_total_gb} GB (${hw.ram_used_percent}% usado)` : '—';
    if (hwOs) hwOs.textContent = hw.os || '—';

    // AI settings
    const ai = data.ai || {};
    (document.getElementById('cfg-yolo-model') as HTMLSelectElement).value = ai.yolo_model || 'yolov8s.pt';
    (document.getElementById('cfg-yolo-conf') as HTMLInputElement).value = ai.yolo_confidence?.toString() || '0.35';
    (document.getElementById('cfg-detection-interval') as HTMLInputElement).value = ai.detection_interval?.toString() || '5';
    (document.getElementById('cfg-tracking') as HTMLInputElement).checked = ai.yolo_track_enabled !== false;
    (document.getElementById('cfg-multiclass') as HTMLInputElement).checked = ai.yolo_multi_class !== false;
    (document.getElementById('cfg-min-area') as HTMLInputElement).value = ai.yolo_min_box_area?.toString() || '2000';

    // Behavior
    const beh = data.behavior || {};
    (document.getElementById('cfg-loitering') as HTMLInputElement).checked = beh.loitering_enabled !== false;
    (document.getElementById('cfg-loiter-secs') as HTMLInputElement).value = beh.loitering_threshold_seconds?.toString() || '30';
    (document.getElementById('cfg-crowd') as HTMLInputElement).checked = beh.crowd_detection_enabled !== false;
    (document.getElementById('cfg-crowd-thresh') as HTMLInputElement).value = beh.crowd_threshold?.toString() || '5';
    (document.getElementById('cfg-intrusion') as HTMLInputElement).checked = beh.intrusion_zone_alert !== false;

    // Alerts
    const alerts = data.alerts || {};
    (document.getElementById('cfg-alert-cooldown') as HTMLInputElement).value = alerts.cooldown_seconds?.toString() || '30';
    (document.getElementById('cfg-unknown-face') as HTMLInputElement).checked = alerts.unknown_face_alert !== false;
    (document.getElementById('cfg-snap-quality') as HTMLInputElement).value = alerts.snapshot_quality?.toString() || '85';

    // Recording
    const rec = data.recording || {};
    (document.getElementById('cfg-recording') as HTMLInputElement).checked = rec.enabled !== false;
    (document.getElementById('cfg-segment-min') as HTMLInputElement).value = rec.segment_minutes?.toString() || '15';
    (document.getElementById('cfg-retention') as HTMLSelectElement).value = rec.retention_days?.toString() || '30';

    // Cameras list
    const camList = document.getElementById('cameras-config-list');
    if (camList) {
      const cams = data.cameras || [];
      if (cams.length === 0) {
        // Show cameras from status API instead
        try {
          const camRes = await fetch(`${API_BASE}/api/cameras`);
          const camData = await camRes.json();
          renderCameraConfigList(camData, camList);
        } catch {
          camList.innerHTML = '<div class="setting-row" style="opacity:0.5"><span>No hay cámaras configuradas</span></div>';
        }
      } else {
        renderCameraConfigList(cams, camList);
      }
    }

    const statusEl = document.getElementById('settings-status');
    if (statusEl) {
      statusEl.textContent = '✅ Configuración cargada';
      setTimeout(() => { statusEl.textContent = ''; }, 3000);
    }
  } catch (e) {
    console.warn('Settings load failed:', e);
  }
}

function renderCameraConfigList(cams: any[], container: HTMLElement) {
  container.innerHTML = cams.map((c: any) => `
    <div class="setting-row" style="border-left:3px solid ${c.is_online ? 'var(--accent-green)' : 'var(--accent-red)'};padding-left:12px;">
      <div class="setting-info">
        <span class="setting-name">${c.cam_id || c.name} ${c.is_online ? '🟢' : '🔴'}</span>
        <span class="setting-desc">${c.name || ''} — ${c.location || c.source || ''} ${c.fps ? `(${Math.round(c.fps)} fps)` : ''}</span>
      </div>
    </div>
  `).join('');
}

async function saveAllSettings() {
  const statusEl = document.getElementById('settings-status');
  if (statusEl) statusEl.textContent = '⏳ Guardando...';

  try {
    // Save AI
    await fetch(`${API_BASE}/api/settings/ai`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        yolo_model: (document.getElementById('cfg-yolo-model') as HTMLSelectElement).value,
        yolo_confidence: parseFloat((document.getElementById('cfg-yolo-conf') as HTMLInputElement).value),
        detection_interval: parseInt((document.getElementById('cfg-detection-interval') as HTMLInputElement).value),
        yolo_track_enabled: (document.getElementById('cfg-tracking') as HTMLInputElement).checked,
        yolo_multi_class: (document.getElementById('cfg-multiclass') as HTMLInputElement).checked,
        yolo_min_box_area: parseInt((document.getElementById('cfg-min-area') as HTMLInputElement).value),
      }),
    });

    // Save Behavior
    await fetch(`${API_BASE}/api/settings/behavior`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        loitering_enabled: (document.getElementById('cfg-loitering') as HTMLInputElement).checked,
        loitering_threshold_seconds: parseInt((document.getElementById('cfg-loiter-secs') as HTMLInputElement).value),
        crowd_detection_enabled: (document.getElementById('cfg-crowd') as HTMLInputElement).checked,
        crowd_threshold: parseInt((document.getElementById('cfg-crowd-thresh') as HTMLInputElement).value),
        intrusion_zone_alert: (document.getElementById('cfg-intrusion') as HTMLInputElement).checked,
      }),
    });

    // Save Alerts
    await fetch(`${API_BASE}/api/settings/alerts`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        cooldown_seconds: parseInt((document.getElementById('cfg-alert-cooldown') as HTMLInputElement).value),
        unknown_face_alert: (document.getElementById('cfg-unknown-face') as HTMLInputElement).checked,
        snapshot_quality: parseInt((document.getElementById('cfg-snap-quality') as HTMLInputElement).value),
      }),
    });

    // Save Recording
    await fetch(`${API_BASE}/api/settings/recording`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        enabled: (document.getElementById('cfg-recording') as HTMLInputElement).checked,
        segment_minutes: parseInt((document.getElementById('cfg-segment-min') as HTMLInputElement).value),
        retention_days: parseInt((document.getElementById('cfg-retention') as HTMLSelectElement).value),
      }),
    });

    if (statusEl) {
      statusEl.textContent = '✅ Guardado exitosamente (hot-reload)';
      statusEl.style.color = 'var(--accent-green)';
      setTimeout(() => { statusEl.textContent = ''; statusEl.style.color = ''; }, 4000);
    }
  } catch (e) {
    if (statusEl) {
      statusEl.textContent = '❌ Error al guardar';
      statusEl.style.color = 'var(--accent-red)';
    }
    console.error('Save settings error:', e);
  }
}

function showAddCameraForm() {
  const container = document.getElementById('cameras-config-list');
  if (!container) return;
  const form = document.createElement('div');
  form.className = 'setting-row';
  form.style.cssText = 'flex-wrap:wrap;gap:8px;border:1px solid var(--accent-cyan);padding:12px;border-radius:8px;';
  form.innerHTML = `
    <input type="text" placeholder="CAM-03" class="setting-input" style="width:80px" id="new-cam-id" />
    <input type="text" placeholder="Nombre" class="setting-input" style="width:120px" id="new-cam-name" />
    <input type="text" placeholder="http://192.168.1.XX:8080/video" class="setting-input" style="flex:1;min-width:200px" id="new-cam-source" />
    <input type="text" placeholder="Ubicación" class="setting-input" style="width:140px" id="new-cam-location" />
    <button class="btn btn-sm" style="background:var(--accent-green);color:#000;font-weight:700;" onclick="addNewCamera()">✓</button>
    <button class="btn btn-sm" style="background:var(--accent-red);color:#fff;" onclick="this.closest('.setting-row').remove()">✕</button>
  `;
  container.appendChild(form);
}

async function addNewCamera() {
  const camId = (document.getElementById('new-cam-id') as HTMLInputElement)?.value;
  const name = (document.getElementById('new-cam-name') as HTMLInputElement)?.value;
  const source = (document.getElementById('new-cam-source') as HTMLInputElement)?.value;
  const location = (document.getElementById('new-cam-location') as HTMLInputElement)?.value;

  if (!camId || !name || !source) { alert('Completa ID, Nombre y Source'); return; }

  try {
    const res = await fetch(`${API_BASE}/api/settings/cameras/add`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ cam_id: camId, name, source, location, fps_target: 30, resolution: [1920, 1080] }),
    });
    if (res.ok) {
      loadSettings(); // Reload cameras list
    } else {
      const err = await res.json();
      alert(err.detail || 'Error al agregar cámara');
    }
  } catch (e) {
    alert('Error de conexión');
  }
}

// Expose to window for onclick handlers
(window as any).saveAllSettings = saveAllSettings;
(window as any).showAddCameraForm = showAddCameraForm;
(window as any).addNewCamera = addNewCamera;

// ─── Camera Discovery ────────────────────
let scanPollInterval: any = null;

async function startQuickScan() {
  const btn = document.getElementById('btn-quick-scan') as HTMLButtonElement;
  const status = document.getElementById('scan-status')!;
  btn.disabled = true;
  btn.textContent = '⏳ Escaneando...';
  status.textContent = 'Escaneo rápido en progreso...';

  try {
    const res = await fetch(`${API_BASE}/api/discovery/quick`, { method: 'POST' });
    const data = await res.json();
    renderDiscoveredCameras(data.cameras || []);
    status.textContent = `✅ ${(data.cameras || []).length} cámara(s) encontrada(s)`;
  } catch (e) {
    status.textContent = '❌ Error al escanear';
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ Escaneo Rápido';
  }
}

async function startFullScan() {
  const btn = document.getElementById('btn-full-scan') as HTMLButtonElement;
  const status = document.getElementById('scan-status')!;
  const progressBar = document.getElementById('scan-progress-bar')!;
  btn.disabled = true;
  btn.textContent = '⏳ Escaneando red...';
  status.textContent = 'Iniciando escaneo completo...';
  progressBar.style.display = 'block';

  try {
    await fetch(`${API_BASE}/api/discovery/scan`, { method: 'POST' });
    // Poll progress
    scanPollInterval = setInterval(() => pollScanProgress(), 1500);
  } catch (e) {
    status.textContent = '❌ Error al iniciar escaneo';
    btn.disabled = false;
    btn.textContent = '🌐 Escaneo Completo';
  }
}

async function pollScanProgress() {
  try {
    const res = await fetch(`${API_BASE}/api/discovery/results`);
    const data = await res.json();
    const progress = data.progress || {};

    const fill = document.getElementById('scan-progress-fill')!;
    const text = document.getElementById('scan-progress-text')!;
    const status = document.getElementById('scan-status')!;

    if (progress.total > 0) {
      const pct = Math.round((progress.progress / progress.total) * 100);
      fill.style.width = `${pct}%`;
      text.textContent = `${progress.progress}/${progress.total} hosts — ${progress.found} encontrada(s) — ${progress.current_ip || ''}`;
    }

    if (progress.status === 'complete' || progress.status === 'error') {
      clearInterval(scanPollInterval);
      scanPollInterval = null;

      const btn = document.getElementById('btn-full-scan') as HTMLButtonElement;
      btn.disabled = false;
      btn.textContent = '🌐 Escaneo Completo';
      fill.style.width = '100%';

      const cameras = data.cameras || [];
      renderDiscoveredCameras(cameras);
      status.textContent = `✅ Escaneo completo: ${cameras.length} cámara(s) encontrada(s)`;

      setTimeout(() => {
        document.getElementById('scan-progress-bar')!.style.display = 'none';
      }, 3000);
    }
  } catch (e) {
    // Ignore polling errors
  }
}

function renderDiscoveredCameras(cameras: any[]) {
  const container = document.getElementById('discovered-cameras-list');
  if (!container) return;

  if (cameras.length === 0) {
    container.innerHTML = '<div class="setting-row" style="opacity:0.5"><span>No se encontraron cámaras en la red</span></div>';
    return;
  }

  const protocolIcons: Record<string, string> = {
    rtsp: '📹', mjpeg: '📷', onvif: '🏢', http: '🌐', usb: '💻',
    hikvision: '🔵', dahua: '🟢', https: '🔒',
  };

  container.innerHTML = cameras.map((c: any, i: number) => {
    const icon = protocolIcons[c.protocol] || '📷';
    return `
      <div class="setting-row" style="border-left:3px solid var(--accent-cyan);padding-left:12px;">
        <div class="setting-info" style="flex:1;">
          <span class="setting-name">${icon} ${c.name || c.ip}</span>
          <span class="setting-desc">${c.protocol.toUpperCase()} — ${c.ip}:${c.port} — ${c.manufacturer || ''} ${c.model || ''}</span>
          <span class="setting-desc" style="font-family:monospace;font-size:0.7rem;color:var(--accent-cyan);">${c.source_url}</span>
        </div>
        <button class="btn btn-sm" style="background:var(--accent-green);color:#000;font-weight:700;white-space:nowrap;"
          onclick="addDiscoveredCamera(${i})">+ Agregar</button>
      </div>
    `;
  }).join('');

  // Store in window for later reference
  (window as any)._discoveredCameras = cameras;
}

async function addDiscoveredCamera(index: number) {
  const cameras = (window as any)._discoveredCameras || [];
  const cam = cameras[index];
  if (!cam) return;

  const camId = `CAM-${cam.ip.split('.').pop()}`;
  try {
    const res = await fetch(`${API_BASE}/api/discovery/add`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cam_id: camId,
        name: cam.name,
        source_url: cam.source_url,
        ip: cam.ip,
        location: `${cam.manufacturer || cam.protocol} — ${cam.ip}`,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      alert(`✅ Cámara agregada: ${data.name} (${data.cam_id})`);
      loadSettings(); // Refresh cameras list
    } else {
      const err = await res.json();
      alert(`❌ ${err.detail || 'Error al agregar'}`);
    }
  } catch (e) {
    alert('❌ Error de conexión');
  }
}

(window as any).startQuickScan = startQuickScan;
(window as any).startFullScan = startFullScan;
(window as any).addDiscoveredCamera = addDiscoveredCamera;

// ─── Initialize App ──────────────────────
async function init() {
  initNavigation();
  initSidebar();
  initClock();

  // Fetch data from backend (or use demo mode)
  await fetchInitialData();

  renderCameraGrid();
  initGridToggle();
  initCameraModal();
  renderAlertsFeed();
  initAlertFilters();
  initDetectionsChart();
  initTypesChart();
  initHeatmapChart();
  renderGauges();
  animateGauges();
  renderMapMarkers();

  // Load settings panel data
  loadSettings();

  // Connect WebSocket for real-time updates
  connectWebSocket();

  // Frigate NVR data
  startFrigateRefresh();

  // Fallback demo alerts if backend not available
  startDemoAlertEngine();
}

// ─── Auth / Login ────────────────────────
let currentUser: any = null;

async function handleLogin(e: Event) {
  e.preventDefault();
  const btn = document.getElementById('login-btn') as HTMLButtonElement;
  const errorEl = document.getElementById('login-error')!;
  const username = (document.getElementById('login-user') as HTMLInputElement).value;
  const password = (document.getElementById('login-pass') as HTMLInputElement).value;

  btn.disabled = true;
  btn.textContent = '⏳ Autenticando...';
  errorEl.style.display = 'none';

  try {
    const res = await fetch(`${API_BASE}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });

    if (res.ok) {
      const data = await res.json();
      localStorage.setItem('segai_token', data.token);
      localStorage.setItem('segai_user', JSON.stringify(data.user));
      currentUser = data.user;
      showDashboard();
    } else {
      const err = await res.json();
      errorEl.textContent = err.detail || 'Credenciales incorrectas';
      errorEl.style.display = 'block';
    }
  } catch (e) {
    // Backend not available — allow offline access
    if (username === 'admin' && password === 'admin123') {
      currentUser = { username: 'admin', role: 'admin', full_name: 'Administrador' };
      localStorage.setItem('segai_user', JSON.stringify(currentUser));
      showDashboard();
    } else {
      errorEl.textContent = 'Error de conexión. Usa admin/admin123 para modo offline.';
      errorEl.style.display = 'block';
    }
  } finally {
    btn.disabled = false;
    btn.textContent = 'Iniciar Sesión';
  }
}

function showDashboard() {
  const loginScreen = document.getElementById('login-screen')!;
  const app = document.getElementById('app')!;

  loginScreen.classList.add('hidden');
  app.style.display = '';

  setTimeout(() => {
    loginScreen.style.display = 'none';
  }, 500);

  init();

  // Add user info to sidebar
  const sidebar = document.getElementById('sidebar');
  if (sidebar && currentUser) {
    let userBlock = document.getElementById('sidebar-user-block');
    if (!userBlock) {
      userBlock = document.createElement('div');
      userBlock.id = 'sidebar-user-block';
      userBlock.style.cssText = 'padding:12px 16px;border-top:1px solid var(--border-subtle);margin-top:auto;';
      userBlock.innerHTML = `
        <div style="display:flex;align-items:center;gap:10px;">
          <div style="width:32px;height:32px;border-radius:50%;background:linear-gradient(135deg,var(--accent-cyan),var(--accent-purple));display:flex;align-items:center;justify-content:center;font-size:0.8rem;font-weight:700;color:#fff;">${(currentUser.full_name || currentUser.username || '?')[0].toUpperCase()}</div>
          <div style="flex:1;min-width:0;">
            <div style="font-size:0.78rem;font-weight:600;color:var(--text-primary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${currentUser.full_name || currentUser.username}</div>
            <div style="font-size:0.65rem;color:var(--text-dim);text-transform:uppercase;">${currentUser.role || 'operator'}</div>
          </div>
          <button onclick="logout()" style="background:none;border:none;cursor:pointer;color:var(--text-muted);font-size:1.1rem;" title="Cerrar sesión">⏻</button>
        </div>
      `;
      sidebar.appendChild(userBlock);
    }
  }
}

function logout() {
  localStorage.removeItem('segai_token');
  localStorage.removeItem('segai_user');
  currentUser = null;
  location.reload();
}

(window as any).handleLogin = handleLogin;
(window as any).logout = logout;

// ─── Bootstrap ───────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Check for saved session
  const savedUser = localStorage.getItem('segai_user');
  const savedToken = localStorage.getItem('segai_token');

  if (savedUser && savedToken) {
    try {
      currentUser = JSON.parse(savedUser);
      showDashboard();
    } catch {
      // Invalid saved data, show login
    }
  }
});
