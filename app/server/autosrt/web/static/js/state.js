// Shared frontend formatting utilities and reactive store

export const store = {
  route: 'dashboard',
  system: null,
  settings: null,
  fnosAccessiblePaths: [],
  tasks: [],
  taskFilter: 'all',
  taskSearch: '',
  modelsData: null,
  selectedLibraryDir: '',
  libraryInspect: null,
  settingsTab: 'asr',
  llmDraft: null,
  editingProviderId: null,
  providerModels: {},
  activeDrawerTaskId: null,
  activeDrawerTab: 'logs',
  drawerDetail: null,
  drawerSubtitles: null,
};

export function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function fmtBytes(bytes) {
  const b = Number(bytes || 0);
  if (b <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
  return `${(b / Math.pow(1024, i)).toFixed(i >= 2 ? 1 : 0)} ${units[i]}`;
}

export function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds || 0)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

export function fmtSrtTime(sec) {
  const totalMs = Math.max(0, Math.round(Number(sec || 0) * 1000));
  const ms = totalMs % 1000;
  const s = Math.floor(totalMs / 1000) % 60;
  const m = Math.floor(totalMs / 60000) % 60;
  const h = Math.floor(totalMs / 3600000);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

export function fmtTimeShort(iso) {
  if (!iso) return '--';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('zh-CN', { hour12: false, month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function statusMeta(status) {
  const map = {
    pending: { label: '排队中', cls: 'pill-gray' },
    probing: { label: '探针检查', cls: 'pill-blue-soft' },
    extracting: { label: '提取音频', cls: 'pill-blue-soft' },
    transcribing: { label: 'ASR 识别中', cls: 'pill-blue-soft' },
    glossary: { label: '全局建表', cls: 'pill-blue-soft' },
    translating: { label: '分块翻译', cls: 'pill-blue-soft' },
    writing: { label: '落盘字幕', cls: 'pill-blue-soft' },
    completed: { label: '已完成', cls: 'pill-green' },
    skipped: { label: '已跳过', cls: 'pill-amber' },
    failed: { label: '失败', cls: 'pill-red' },
    cancelled: { label: '已取消', cls: 'pill-gray' },
  };
  return map[status] || { label: status || '未知', cls: 'pill-gray' };
}

export function isRunningStatus(status) {
  return ['probing', 'extracting', 'transcribing', 'glossary', 'translating', 'writing'].includes(status);
}

export function toast(message, type = 'info') {
  const root = document.getElementById('toast-root');
  if (!root) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = message;
  root.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = 'all 0.2s ease';
    setTimeout(() => el.remove(), 220);
  }, 3400);
}
