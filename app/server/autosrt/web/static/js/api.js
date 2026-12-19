// Lightweight REST + SSE API client for AutoSRT (supports both fnOS Unified Gateway /app/autosrt and root /)

export const BASE_PATH =
  typeof window.__AUTOSRT_BASE__ === 'string' && window.__AUTOSRT_BASE__ !== '__AUTOSRT_BASE__'
    ? window.__AUTOSRT_BASE__
    : window.location.pathname.startsWith('/app/autosrt')
    ? '/app/autosrt'
    : '';

export function apiUrl(path) {
  return `${BASE_PATH}${path}`;
}

async function request(url, options = {}) {
  const opts = {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  };
  if (opts.body && typeof opts.body !== 'string') {
    opts.body = JSON.stringify(opts.body);
  }
  const resp = await fetch(apiUrl(url), opts);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!resp.ok) {
    throw new Error(data?.detail || data?.message || `HTTP ${resp.status}`);
  }
  return data;
}

export const api = {
  getSystemStatus: () => request('/api/system/status'),
  browseFs: (path = '') => request(`/api/system/fs?path=${encodeURIComponent(path)}`),

  listTasks: ({ status = 'all', search = '', limit = 80, offset = 0 } = {}) =>
    request(`/api/tasks?status=${encodeURIComponent(status)}&search=${encodeURIComponent(search)}&limit=${limit}&offset=${offset}`),
  getTaskDetail: (id) => request(`/api/tasks/${encodeURIComponent(id)}`),
  enqueueTasks: (paths, forceOverwrite = false, priority = 5) =>
    request('/api/tasks', { method: 'POST', body: { paths, force_overwrite: forceOverwrite, priority } }),
  triggerScan: (directories = null, forceRecheck = false) =>
    request('/api/tasks/scan', { method: 'POST', body: { directories, force_recheck: forceRecheck } }),
  pauseWorker: () => request('/api/tasks/worker/pause', { method: 'POST' }),
  resumeWorker: () => request('/api/tasks/worker/resume', { method: 'POST' }),
  clearTasks: (statuses) => request('/api/tasks/clear', { method: 'POST', body: { statuses } }),
  cancelTask: (id) => request(`/api/tasks/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  retryTask: (id, { retranslateOnly = false, forceOverwrite = true, glossary = null } = {}) =>
    request(`/api/tasks/${encodeURIComponent(id)}/retry`, {
      method: 'POST',
      body: { retranslate_only: retranslateOnly, force_overwrite: forceOverwrite, glossary },
    }),
  deleteTask: (id) => request(`/api/tasks/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  saveGlossary: (id, glossary, retranslateNow = false) =>
    request(`/api/tasks/${encodeURIComponent(id)}/glossary`, {
      method: 'PUT',
      body: { glossary, retranslate_now: retranslateNow },
    }),
  getSubtitles: (id) => request(`/api/tasks/${encodeURIComponent(id)}/subtitles`),
  saveSubtitles: (id, cues) =>
    request(`/api/tasks/${encodeURIComponent(id)}/subtitles`, { method: 'PUT', body: { cues } }),

  getSettings: () => request('/api/settings'),
  updateSettings: (patch) => request('/api/settings', { method: 'PUT', body: patch }),
  testLlm: (payload) => request('/api/settings/test-llm', { method: 'POST', body: payload }),
  fetchLlmModels: (payload) => request('/api/settings/list-models', { method: 'POST', body: payload }),

  inspectLibrary: (directory, runFfprobe = false) =>
    request(`/api/libraries/inspect?directory=${encodeURIComponent(directory)}&run_ffprobe=${runFfprobe ? 'true' : 'false'}`),
  clearScanCache: () => request('/api/libraries/clear-cache', { method: 'POST' }),

  listModels: () => request('/api/models'),
  downloadModel: (modelId) => request(`/api/models/${encodeURIComponent(modelId)}/download`, { method: 'POST' }),
  deleteModel: (modelId) => request(`/api/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' }),
  installEnginePackage: (engine) => request(`/api/models/packages/${encodeURIComponent(engine)}/install`, { method: 'POST' }),
};

export function connectEvents(handlers) {
  let es = null;
  let reconnectTimer = null;

  const open = () => {
    es = new EventSource(apiUrl('/api/system/events'));
    es.onopen = () => handlers.onState?.(true);
    es.onerror = () => {
      handlers.onState?.(false);
      es.close();
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(open, 3000);
    };
    for (const evt of ['hello', 'task_update', 'task_log', 'worker_status', 'watcher_status']) {
      es.addEventListener(evt, (e) => {
        try {
          const data = JSON.parse(e.data);
          handlers[evt]?.(data);
        } catch {
          // ignore malformed event
        }
      });
    }
  };
  open();
  return () => {
    clearTimeout(reconnectTimer);
    es?.close();
  };
}
