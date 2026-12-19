import { api, apiUrl, connectEvents } from './api.js';
import { esc, fmtBytes, fmtSrtTime, isRunningStatus, statusMeta, store, toast } from './state.js';
import { renderDashboard } from './views/dashboard.js';
import { renderLibraries } from './views/libraries.js';
import { renderModels } from './views/models.js';
import { renderSettings, syncProviderModelPicker } from './views/settings.js';
import { renderTasks } from './views/tasks.js';

const PAGE_META = {
  dashboard: ['总览仪表盘', '本地离线 ASR 识别 · 两段式大模型字幕翻译'],
  tasks: ['任务队列', '实时进度监控、全局名词表编辑与双栏字幕微调'],
  libraries: ['监听与媒体库', 'watchdog 实时监听 · 飞牛授权目录与字幕健康体检'],
  models: ['引擎与模型', 'SenseVoiceSmall INT8 / faster-whisper 双引擎与国内镜像管理'],
  settings: ['系统设置', ''],
};

let modelPollTimer = null;

const actions = {
  navigate(route) {
    store.route = route;
    document.querySelectorAll('.nav-item').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.route === route);
    });
    const [title, sub] = PAGE_META[route] || PAGE_META.dashboard;
    document.getElementById('page-title').textContent = title;
    const subEl = document.getElementById('page-subtitle');
    subEl.textContent = sub || '';
    subEl.classList.toggle('hidden', !sub);

    if (route === 'models') {
      actions.refreshModels();
    } else if (route === 'settings' || route === 'libraries') {
      actions.refreshSettings();
    }
    renderCurrentView();
  },

  async refreshSystem() {
    try {
      store.system = await api.getSystemStatus();
      updateShellTelemetry();
      if (store.route === 'dashboard' || store.route === 'libraries') {
        renderCurrentView();
      }
    } catch {
      // ignore transient poll error
    }
  },

  async refreshTasks() {
    try {
      const res = await api.listTasks({ status: store.taskFilter, search: store.taskSearch, limit: 100 });
      store.tasks = res.items || [];
      if (store.system) {
        store.system.stats = res.stats;
        store.system.worker = res.worker;
      }
      updateShellTelemetry();
      if (store.route === 'tasks' || store.route === 'dashboard') {
        renderCurrentView();
      }
    } catch (err) {
      toast(`加载任务失败: ${err.message}`, 'error');
    }
  },

  async refreshSettings() {
    try {
      const res = await api.getSettings();
      store.settings = res.config;
      store.fnosAccessiblePaths = res.fnos_accessible_paths || [];
      if (store.route === 'settings' || store.route === 'libraries' || store.route === 'dashboard') {
        renderCurrentView();
      }
    } catch (err) {
      toast(`加载配置失败: ${err.message}`, 'error');
    }
  },

  async refreshModels() {
    try {
      store.modelsData = await api.listModels();
      if (store.route === 'models') renderCurrentView();

      const hasActiveDownload = (store.modelsData.models || []).some(
        (m) => m.download?.status === 'downloading'
      );
      const hasActivePkg = Object.values(store.modelsData.package_installs || {}).some(
        (p) => p.status === 'installing'
      );
      if (hasActiveDownload || hasActivePkg) {
        clearTimeout(modelPollTimer);
        modelPollTimer = setTimeout(() => actions.refreshModels(), 1800);
      }
    } catch (err) {
      toast(`加载模型列表失败: ${err.message}`, 'error');
    }
  },

  async triggerScan(directories = null, forceRecheck = false) {
    try {
      toast('正在扫描媒体目录...', 'info');
      const res = await api.triggerScan(directories, forceRecheck);
      toast(`扫描完成：发现 ${res.total_videos} 部视频，新入队 ${res.enqueued} 部，快速跳过 ${res.skipped_fast} 部`, 'success');
      await actions.refreshTasks();
      await actions.refreshSystem();
    } catch (err) {
      toast(`扫描失败: ${err.message}`, 'error');
    }
  },

  async toggleWorker() {
    try {
      if (store.system?.worker?.paused) {
        await api.resumeWorker();
        toast('已恢复后台任务队列', 'success');
      } else {
        await api.pauseWorker();
        toast('已暂停后台任务队列', 'warn');
      }
      await actions.refreshSystem();
    } catch (err) {
      toast(`切换队列状态失败: ${err.message}`, 'error');
    }
  },

  async cancelTask(id) {
    try {
      await api.cancelTask(id);
      toast('已发送取消指令', 'warn');
      await actions.refreshTasks();
    } catch (err) {
      toast(`取消失败: ${err.message}`, 'error');
    }
  },

  async retryTask(id, retranslateOnly = false) {
    try {
      await api.retryTask(id, { retranslateOnly, forceOverwrite: true });
      toast(retranslateOnly ? '已加入仅重译队列（复用 .orig.srt）' : '任务已重新加入队列', 'success');
      await actions.refreshTasks();
    } catch (err) {
      toast(`操作失败: ${err.message}`, 'error');
    }
  },

  async deleteTask(id) {
    try {
      await api.deleteTask(id);
      toast('已删除任务记录', 'success');
      await actions.refreshTasks();
    } catch (err) {
      toast(`删除失败: ${err.message}`, 'error');
    }
  },

  async clearHistory() {
    try {
      const res = await api.clearTasks(['completed', 'skipped', 'failed', 'cancelled']);
      toast(`已清理 ${res.deleted} 条历史记录`, 'success');
      await actions.refreshTasks();
    } catch (err) {
      toast(`清理失败: ${err.message}`, 'error');
    }
  },

  async addWatchDir(path) {
    if (!path) return;
    const dirs = Array.from(new Set([...(store.settings?.watcher?.watch_dirs || []), path]));
    await actions.saveSettings({ watcher: { watch_dirs: dirs } });
    await actions.refreshSystem();
  },

  async removeWatchDir(path) {
    const dirs = (store.settings?.watcher?.watch_dirs || []).filter((d) => d !== path);
    await actions.saveSettings({ watcher: { watch_dirs: dirs } });
    await actions.refreshSystem();
  },

  async inspectLibrary(directory, runFfprobe = false) {
    try {
      store.selectedLibraryDir = directory;
      toast(runFfprobe ? '正在执行 ffprobe 深度检测...' : '正在快速体检目录字幕状态...', 'info');
      store.libraryInspect = await api.inspectLibrary(directory, runFfprobe);
      renderCurrentView();
    } catch (err) {
      toast(`体检失败: ${err.message}`, 'error');
    }
  },

  async clearScanCache() {
    try {
      const res = await api.clearScanCache();
      toast(`已清空 ${res.cleared} 条扫描跳过缓存`, 'success');
    } catch (err) {
      toast(`清空缓存失败: ${err.message}`, 'error');
    }
  },

  async enqueueManualPaths(paths, forceOverwrite = false) {
    if (!paths?.length) {
      toast('请先勾选至少一个视频文件', 'warn');
      return;
    }
    try {
      const res = await api.enqueueTasks(paths, forceOverwrite, 6);
      toast(`已提交 ${res.created.length} 项任务至高优先级队列`, 'success');
      await actions.refreshTasks();
    } catch (err) {
      toast(`提交任务失败: ${err.message}`, 'error');
    }
  },

  async downloadModel(modelId) {
    try {
      await api.downloadModel(modelId);
      toast(`开始下载模型 ${modelId}...`, 'info');
      await actions.refreshModels();
    } catch (err) {
      toast(`下载启动失败: ${err.message}`, 'error');
    }
  },

  async deleteModel(modelId) {
    try {
      await api.deleteModel(modelId);
      toast(`已删除模型 ${modelId}`, 'success');
      await actions.refreshModels();
      await actions.refreshSystem();
    } catch (err) {
      toast(`删除失败: ${err.message}`, 'error');
    }
  },

  async installPackage(engine) {
    try {
      await api.installEnginePackage(engine);
      toast(`正在后台安装 ${engine} 引擎依赖...`, 'info');
      await actions.refreshModels();
    } catch (err) {
      toast(`启动安装失败: ${err.message}`, 'error');
    }
  },

  async switchEngine(engine) {
    await actions.saveSettings({ asr: { engine } });
    await actions.refreshModels();
    await actions.refreshSystem();
  },

  async saveSettings(patch) {
    try {
      const res = await api.updateSettings(patch);
      store.settings = res.config;
      if (patch?.llm) {
        store.llmDraft = null;
      }
      if (store.system) {
        store.system.watcher = res.watcher;
        store.system.worker = res.worker;
      }
      toast('配置已保存并立即生效', 'success');
      updateShellTelemetry();
      renderCurrentView();
    } catch (err) {
      toast(`保存失败: ${err.message}`, 'error');
    }
  },

  async testLlm(payload) {
    try {
      const tag = payload?._label ? `「${payload._label}」` : '';
      toast(`正在测试${tag}接口连通性与 JSON 输出...`, 'info');
      const body = { ...payload };
      delete body._label;
      const res = await api.testLlm(body);
      const who = res.provider_name || payload?._label || res.provider;
      toast(`连接成功！${who} (${res.model}) · 延迟 ${res.latency_ms}ms · 回复：${res.reply}`, 'success');
    } catch (err) {
      toast(`连通性测试失败: ${err.message}`, 'error');
    }
  },

  async fetchLlmModels(providerId, payload, { silent = false } = {}) {
    if (!providerId) return;
    const prev = store.providerModels[providerId] || { models: [], filter: '' };
    const fp = payload?._fingerprint || '';
    store.providerModels[providerId] = {
      ...prev,
      loading: true,
      error: '',
      fingerprint: fp,
    };
    const root = document.getElementById('view-container');
    if (store.route === 'settings' && root) {
      syncProviderModelPicker(root, providerId);
    }

    try {
      const body = { ...payload };
      delete body._label;
      delete body._fingerprint;
      const res = await api.fetchLlmModels(body);
      const list = Array.isArray(res?.models) ? res.models : [];
      store.providerModels[providerId] = {
        ...store.providerModels[providerId],
        loading: false,
        models: list,
        error: '',
        fingerprint: fp,
      };
      if (!silent) {
        if (list.length > 0) {
          toast(`已拉取 ${list.length} 个可用模型`, 'success');
        } else {
          toast('接口连通，但返回的模型列表为空，请手动输入模型 ID', 'warn');
        }
      }
    } catch (err) {
      store.providerModels[providerId] = {
        ...store.providerModels[providerId],
        loading: false,
        error: err.message || '请求失败',
        fingerprint: '',
      };
      if (!silent) {
        toast(`拉取模型列表失败: ${err.message}`, 'error');
      }
    } finally {
      if (store.route === 'settings' && root) {
        syncProviderModelPicker(root, providerId);
      }
    }
  },

  async openTaskDrawer(taskId, initialTab = 'logs') {
    store.activeDrawerTaskId = taskId;
    store.activeDrawerTab = initialTab;
    store.drawerDetail = null;
    store.drawerSubtitles = null;

    document.getElementById('drawer-backdrop').classList.remove('hidden');
    const drawer = document.getElementById('task-drawer');
    drawer.classList.remove('hidden');
    drawer.setAttribute('aria-hidden', 'false');
    document.querySelectorAll('[data-drawer-tab]').forEach((b) => {
      b.classList.toggle('active', b.dataset.drawerTab === initialTab);
    });

    await loadDrawerData();
  },

  openFolderPicker({ title = '选择 NAS 目录', selectFiles = false, onConfirm }) {
    openFsModal({ title, selectFiles, onConfirm });
  },
};

function renderCurrentView() {
  const root = document.getElementById('view-container');
  if (!root) return;
  if (store.route === 'dashboard') renderDashboard(root, actions);
  else if (store.route === 'tasks') renderTasks(root, actions);
  else if (store.route === 'libraries') renderLibraries(root, actions);
  else if (store.route === 'models') renderModels(root, actions);
  else if (store.route === 'settings') renderSettings(root, actions);
}

function updateShellTelemetry() {
  const sys = store.system;
  if (!sys) return;

  document.getElementById('version-text').textContent = `v${sys.app?.version || '1.0.0'}`;
  document.getElementById('env-badge').textContent = sys.app?.is_fnos ? 'fnOS Native' : 'Local Mode';

  const cpu = Math.round(sys.hardware?.cpu_percent || 0);
  const mem = Math.round(sys.hardware?.mem_percent || 0);
  document.getElementById('sb-cpu-val').textContent = `${cpu}%`;
  document.getElementById('sb-cpu-bar').style.width = `${cpu}%`;
  document.getElementById('sb-mem-val').textContent = `${mem}%`;
  document.getElementById('sb-mem-bar').style.width = `${mem}%`;

  const watcher = sys.watcher || {};
  const dot = document.getElementById('sb-watcher-dot');
  const txt = document.getElementById('sb-watcher-text');
  if (watcher.enabled && watcher.watched_dirs?.length) {
    dot.className = 'status-dot dot-success';
    txt.textContent = `监听中 (${watcher.watched_dirs.length} 目录 · ${watcher.mode})`;
  } else if (watcher.enabled) {
    dot.className = 'status-dot dot-warning';
    txt.textContent = '监听待添加目录';
  } else {
    dot.className = 'status-dot dot-muted';
    txt.textContent = '实时监听已关闭';
  }

  const activeCnt = (sys.stats?.counts?.running || 0) + (sys.stats?.counts?.pending || 0);
  const badge = document.getElementById('nav-tasks-badge');
  if (activeCnt > 0) {
    badge.textContent = String(activeCnt);
    badge.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
  }

  const toggleBtn = document.getElementById('btn-toggle-worker');
  if (toggleBtn) {
    toggleBtn.textContent = sys.worker?.paused ? '恢复队列' : '暂停队列';
  }
}

/* ==================== Slide-over Task Inspector Drawer ==================== */

function closeDrawer() {
  store.activeDrawerTaskId = null;
  document.getElementById('drawer-backdrop').classList.add('hidden');
  const drawer = document.getElementById('task-drawer');
  drawer.classList.add('hidden');
  drawer.setAttribute('aria-hidden', 'true');
}

async function loadDrawerData() {
  if (!store.activeDrawerTaskId) return;
  const body = document.getElementById('drawer-body');
  body.innerHTML = '<div class="empty-state">加载任务详情...</div>';
  try {
    store.drawerDetail = await api.getTaskDetail(store.activeDrawerTaskId);
    const task = store.drawerDetail.task;
    document.getElementById('drawer-title').textContent = task.file_name;
    document.getElementById('drawer-subtitle').textContent = task.video_path;
    if (store.activeDrawerTab === 'subtitles') {
      store.drawerSubtitles = await api.getSubtitles(store.activeDrawerTaskId);
    }
    renderDrawerContent();
  } catch (err) {
    body.innerHTML = `<div class="empty-state">加载失败：${esc(err.message)}</div>`;
  }
}

function renderDrawerContent() {
  const detail = store.drawerDetail;
  const body = document.getElementById('drawer-body');
  if (!detail || !body) return;
  const task = detail.task;
  const tab = store.activeDrawerTab;

  if (tab === 'logs') {
    const sm = statusMeta(task.status);
    const logs = detail.logs || [];
    body.innerHTML = `
      <div class="stack">
        <div class="card" style="padding:14px 16px">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap">
            <div style="display:flex;align-items:center;gap:8px">
              <span class="pill ${sm.cls}">${sm.label}</span>
              <span class="small muted">${esc(task.stage_label || '')}</span>
            </div>
            <div style="display:flex;gap:6px">
              ${
                task.output_srt_paths?.length
                  ? `<a class="btn btn-sm btn-secondary" href="${apiUrl(`/api/tasks/${encodeURIComponent(task.id)}/download?kind=output`)}" target="_blank">下载中文字幕</a>`
                  : ''
              }
              ${
                task.orig_srt_path
                  ? `<a class="btn btn-sm btn-ghost" href="${apiUrl(`/api/tasks/${encodeURIComponent(task.id)}/download?kind=orig`)}" target="_blank">下载 .orig.srt</a>`
                  : ''
              }
            </div>
          </div>
          <div class="progress-track" style="margin-top:10px"><div class="progress-fill" style="width:${task.progress || 0}%"></div></div>
          <div style="display:flex;flex-wrap:wrap;gap:14px;margin-top:10px" class="small muted">
            <span>引擎：${esc(task.asr_engine || '--')}</span>
            <span>源语言：${esc(task.detected_language || '--')}</span>
            <span>字幕句数：${task.segment_count || 0}</span>
            <span>Tokens：${task.prompt_tokens || 0} + ${task.completion_tokens || 0}</span>
            <span>耗时：${task.elapsed_sec ? `${task.elapsed_sec.toFixed(1)}s` : '--'}</span>
          </div>
          ${task.error_message ? `<div class="alert alert-warn" style="margin-top:10px">${esc(task.error_message)}</div>` : ''}
        </div>

        <div class="log-console" id="drawer-log-console">
          ${
            logs.length
              ? logs
                  .map(
                    (l) => `
                    <div class="log-line">
                      <span class="log-time">${esc((l.created_at || '').slice(11, 19))}</span>
                      <span class="log-stage">[${esc(l.stage)}]</span>
                      <span class="log-level-${esc(l.level)}">${esc(l.message)}</span>
                    </div>`
                  )
                  .join('')
              : '<div class="muted">暂无日志输出</div>'
          }
        </div>
      </div>
    `;
    const logEl = document.getElementById('drawer-log-console');
    if (logEl) logEl.scrollTop = logEl.scrollHeight;
    return;
  }

  if (tab === 'glossary') {
    const g = task.glossary || { title_guess: '', genre: '', synopsis: '', tone_guide: '', glossary: [] };
    const entries = g.glossary || [];
    body.innerHTML = `
      <div class="stack">
        <div class="alert alert-info">
          <span>Pass 1 全局建表结果：修改下方人名或专有名词译法后，可点击「保存并基于此表一键重译」，无需重新跑 ASR。</span>
        </div>

        <div class="form-grid">
          <div class="form-field">
            <label>作品名判断</label>
            <input type="text" id="gl-title" value="${esc(g.title_guess)}" />
          </div>
          <div class="form-field">
            <label>题材风格</label>
            <input type="text" id="gl-genre" value="${esc(g.genre)}" />
          </div>
          <div class="form-field full">
            <label>全片剧情梗概</label>
            <textarea id="gl-synopsis">${esc(g.synopsis)}</textarea>
          </div>
          <div class="form-field full">
            <label>语气与译法指导</label>
            <input type="text" id="gl-tone" value="${esc(g.tone_guide)}" />
          </div>
        </div>

        <div style="display:flex;align-items:center;justify-content:space-between">
          <strong>角色名与专有名词对照表（${entries.length} 项）</strong>
          <button type="button" id="btn-add-gl-row" class="btn btn-sm btn-secondary">+ 添加词条</button>
        </div>

        <div class="table-wrap">
          <table class="fnos-table mobile-cards" id="gl-table">
            <thead>
              <tr>
                <th>原文</th>
                <th>统一译名</th>
                <th style="width:110px">类别</th>
                <th>备注</th>
                <th style="width:46px"></th>
              </tr>
            </thead>
            <tbody id="gl-tbody">
              ${entries
                .map(
                  (e) => `
                  <tr>
                    <td data-label="原文"><input type="text" class="gl-src" value="${esc(e.source)}" /></td>
                    <td data-label="统一译名"><input type="text" class="gl-tgt" value="${esc(e.target)}" /></td>
                    <td data-label="类别">
                      <select class="gl-cat">
                        ${['character', 'location', 'organization', 'title', 'term']
                          .map((c) => `<option value="${c}" ${e.category === c ? 'selected' : ''}>${c}</option>`)
                          .join('')}
                      </select>
                    </td>
                    <td data-label="备注"><input type="text" class="gl-note" value="${esc(e.notes || '')}" /></td>
                    <td class="mobile-actions"><button type="button" class="btn btn-sm btn-ghost gl-del">✕ 删除词条</button></td>
                  </tr>`
                )
                .join('')}
            </tbody>
          </table>
        </div>

        <div style="display:flex;justify-content:flex-end;gap:8px;padding-top:8px">
          <button type="button" id="btn-save-gl" class="btn btn-secondary">仅保存术语表</button>
          <button type="button" id="btn-save-retranslate" class="btn btn-primary" ${task.orig_srt_path ? '' : 'disabled'}>保存并基于此表一键重译</button>
        </div>
      </div>
    `;

    const bindDel = () => {
      body.querySelectorAll('.gl-del').forEach((b) => {
        b.onclick = () => b.closest('tr')?.remove();
      });
    };
    bindDel();

    body.querySelector('#btn-add-gl-row')?.addEventListener('click', () => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td data-label="原文"><input type="text" class="gl-src" placeholder="原文名" /></td>
        <td data-label="统一译名"><input type="text" class="gl-tgt" placeholder="中文译名" /></td>
        <td data-label="类别"><select class="gl-cat"><option value="character">character</option><option value="location">location</option><option value="organization">organization</option><option value="title">title</option><option value="term">term</option></select></td>
        <td data-label="备注"><input type="text" class="gl-note" placeholder="说明" /></td>
        <td class="mobile-actions"><button type="button" class="btn btn-sm btn-ghost gl-del">✕ 删除词条</button></td>
      `;
      body.querySelector('#gl-tbody').appendChild(tr);
      bindDel();
    });

    const collectGlossary = () => {
      const rows = Array.from(body.querySelectorAll('#gl-tbody tr')).map((tr) => ({
        source: tr.querySelector('.gl-src').value.trim(),
        target: tr.querySelector('.gl-tgt').value.trim(),
        category: tr.querySelector('.gl-cat').value,
        notes: tr.querySelector('.gl-note').value.trim(),
      })).filter((r) => r.source && r.target);
      return {
        title_guess: body.querySelector('#gl-title').value.trim(),
        genre: body.querySelector('#gl-genre').value.trim(),
        synopsis: body.querySelector('#gl-synopsis').value.trim(),
        tone_guide: body.querySelector('#gl-tone').value.trim(),
        glossary: rows,
      };
    };

    const doSave = async (retranslateNow) => {
      try {
        await api.saveGlossary(task.id, collectGlossary(), retranslateNow);
        toast(retranslateNow ? '术语表已保存，正在按新表重译...' : '术语表已保存', 'success');
        await actions.refreshTasks();
        if (retranslateNow) {
          store.activeDrawerTab = 'logs';
          await loadDrawerData();
        }
      } catch (err) {
        toast(`保存失败: ${err.message}`, 'error');
      }
    };

    body.querySelector('#btn-save-gl')?.addEventListener('click', () => doSave(false));
    body.querySelector('#btn-save-retranslate')?.addEventListener('click', () => doSave(true));
    return;
  }

  if (tab === 'subtitles') {
    const subData = store.drawerSubtitles;
    if (!subData) {
      body.innerHTML = '<div class="empty-state">正在加载字幕文件...</div>';
      return;
    }
    const cues = subData.cues || [];
    if (!cues.length) {
      body.innerHTML = '<div class="empty-state">尚未生成可校对的字幕文件，请等待任务完成。</div>';
      return;
    }

    body.innerHTML = `
      <div class="stack">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap">
          <input id="sub-filter-input" type="search" placeholder="筛选原文或译文关键词（共 ${cues.length} 条）..." style="max-width:300px" />
          <div style="display:flex;gap:8px">
            <button id="btn-save-subtitles" class="btn btn-primary btn-sm">保存微调并写回 NAS 字幕文件</button>
          </div>
        </div>
        <div id="sub-list-container">
          ${cues
            .map(
              (c, idx) => `
              <div class="sub-row" data-sub-idx="${idx}" data-sub-search="${esc(((c.speaker || '') + ' ' + c.text + ' ' + c.translated).toLowerCase())}">
                <div class="sub-time">
                  <div>#${c.index}${c.speaker ? ` <span class="pill pill-blue-soft" style="padding:1px 5px;font-size:10px">${esc(c.speaker)}</span>` : ''}</div>
                  <div>${fmtSrtTime(c.start)}</div>
                  <div>${fmtSrtTime(c.end)}</div>
                </div>
                <div class="small" style="padding-top:6px;white-space:pre-wrap">${esc(c.text)}</div>
                <div>
                  <textarea class="sub-trans-input" data-idx="${idx}" style="min-height:46px;padding:6px 8px;font-size:13px">${esc(c.translated || c.text)}</textarea>
                </div>
              </div>`
            )
            .join('')}
        </div>
      </div>
    `;

    body.querySelector('#sub-filter-input')?.addEventListener('input', (e) => {
      const q = e.target.value.trim().toLowerCase();
      body.querySelectorAll('.sub-row').forEach((row) => {
        row.classList.toggle('hidden', Boolean(q) && !row.dataset.subSearch.includes(q));
      });
    });

    body.querySelector('#btn-save-subtitles')?.addEventListener('click', async () => {
      const updated = cues.map((c, idx) => ({
        ...c,
        translated: body.querySelector(`.sub-trans-input[data-idx="${idx}"]`)?.value ?? c.translated,
      }));
      try {
        const res = await api.saveSubtitles(task.id, updated);
        toast(`已原子保存 ${res.count} 条字幕回写至视频目录`, 'success');
      } catch (err) {
        toast(`保存字幕失败: ${err.message}`, 'error');
      }
    });
  }
}

/* ==================== NAS Folder / Video Picker Modal ==================== */

function closeModal() {
  document.getElementById('modal-backdrop').classList.add('hidden');
}

async function openFsModal({ title, selectFiles = false, onConfirm }) {
  const backdrop = document.getElementById('modal-backdrop');
  const mTitle = document.getElementById('modal-title');
  const mBody = document.getElementById('modal-body');
  const mFooter = document.getElementById('modal-footer');
  mTitle.textContent = title;
  backdrop.classList.remove('hidden');

  let currentPath = '';
  let selectedVideoPaths = new Set();

  const loadDir = async (path = '') => {
    mBody.innerHTML = '<div class="empty-state">正在读取 NAS 目录...</div>';
    try {
      const res = await api.browseFs(path);
      currentPath = res.current_path;
      selectedVideoPaths = new Set();

      mBody.innerHTML = `
        <div class="stack" style="gap:10px">
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            ${(res.shortcuts || [])
              .map(
                (s) => `<button type="button" class="btn btn-sm ${s.kind === 'fnos_authorized' ? 'btn-primary' : 'btn-secondary'}" data-jump-fs="${esc(s.path)}" title="${esc(s.path)}">${esc(s.label)}</button>`
              )
              .join('')}
          </div>

          <div style="display:flex;gap:8px">
            <input type="text" id="fs-path-input" value="${esc(res.current_path)}" class="mono" />
            <button type="button" id="fs-go-btn" class="btn btn-secondary">跳转</button>
            ${res.parent_path ? `<button type="button" id="fs-up-btn" class="btn btn-secondary">上级</button>` : ''}
          </div>

          <div style="display:flex;align-items:center;gap:8px" class="small">
            <span>当前目录权限：</span>
            <span class="pill ${res.readable ? 'pill-green' : 'pill-red'}">${res.readable ? '可读' : '不可读'}</span>
            <span class="pill ${res.writable ? 'pill-green' : 'pill-amber'}">${res.writable ? '可写（可生成字幕）' : '只读（无法写入字幕）'}</span>
          </div>

          ${res.error ? `<div class="alert alert-warn">${esc(res.error)}</div>` : ''}

          <div class="fs-list">
            ${(res.dirs || [])
              .map(
                (d) => `
                <div class="fs-item" data-open-dir="${esc(d.path)}">
                  <div class="truncate">📁 <strong>${esc(d.name)}</strong> ${d.authorized ? '<span class="pill pill-green" style="margin-left:6px">飞牛已授权</span>' : d.virtual_ancestor ? '<span class="pill pill-blue-soft" style="margin-left:6px">含已授权子目录</span>' : ''}</div>
                  <span class="small muted">${d.writable ? '读写' : d.readable ? '只读' : '受限'}</span>
                </div>`
              )
              .join('')}
            ${
              selectFiles
                ? (res.videos || [])
                    .map(
                      (v) => `
                      <label class="fs-item">
                        <div style="display:flex;align-items:center;gap:8px;min-width:0">
                          <input type="checkbox" class="fs-video-cb" value="${esc(v.path)}" />
                          <span class="truncate">🎬 ${esc(v.name)}</span>
                        </div>
                        <span class="small mono muted">${fmtBytes(v.size)}</span>
                      </label>`
                    )
                    .join('')
                : (res.videos?.length
                    ? `<div class="fs-item" style="cursor:default;color:var(--text-muted)">🎬 本目录包含 ${res.videos.length} 个视频文件</div>`
                    : '')
            }
            ${!res.dirs?.length && !res.videos?.length ? '<div class="empty-state" style="padding:20px">空目录</div>' : ''}
          </div>

          ${
            selectFiles
              ? `<label style="display:flex;align-items:center;gap:8px;font-size:13px"><input type="checkbox" id="fs-force-overwrite" /> 强制重新生成（即使已有中文字幕也不跳过）</label>`
              : ''
          }
        </div>
      `;

      mBody.querySelectorAll('[data-jump-fs]').forEach((b) => {
        b.addEventListener('click', () => loadDir(b.dataset.jumpFs));
      });
      mBody.querySelectorAll('[data-open-dir]').forEach((el) => {
        el.addEventListener('click', () => loadDir(el.dataset.openDir));
      });
      mBody.querySelector('#fs-go-btn')?.addEventListener('click', () => {
        loadDir(mBody.querySelector('#fs-path-input').value.trim());
      });
      mBody.querySelector('#fs-up-btn')?.addEventListener('click', () => loadDir(res.parent_path));
      mBody.querySelectorAll('.fs-video-cb').forEach((cb) => {
        cb.addEventListener('change', () => {
          if (cb.checked) selectedVideoPaths.add(cb.value);
          else selectedVideoPaths.delete(cb.value);
        });
      });

      mFooter.innerHTML = `
        <button type="button" id="fs-cancel-btn" class="btn btn-secondary">取消</button>
        ${
          selectFiles
            ? `<button type="button" id="fs-confirm-dir-btn" class="btn btn-secondary">扫描整个当前目录</button>
               <button type="button" id="fs-confirm-btn" class="btn btn-primary">提交已勾选视频</button>`
            : `<button type="button" id="fs-confirm-btn" class="btn btn-primary">选择当前目录</button>`
        }
      `;

      mFooter.querySelector('#fs-cancel-btn').onclick = closeModal;
      if (selectFiles) {
        mFooter.querySelector('#fs-confirm-dir-btn').onclick = () => {
          const force = Boolean(mBody.querySelector('#fs-force-overwrite')?.checked);
          closeModal();
          onConfirm([currentPath], force);
        };
        mFooter.querySelector('#fs-confirm-btn').onclick = () => {
          const force = Boolean(mBody.querySelector('#fs-force-overwrite')?.checked);
          const list = Array.from(selectedVideoPaths);
          if (!list.length) {
            toast('请勾选视频，或点击「扫描整个当前目录」', 'warn');
            return;
          }
          closeModal();
          onConfirm(list, force);
        };
      } else {
        mFooter.querySelector('#fs-confirm-btn').onclick = () => {
          const manual = mBody.querySelector('#fs-path-input')?.value.trim() || currentPath;
          closeModal();
          onConfirm(manual);
        };
      }
    } catch (err) {
      mBody.innerHTML = `<div class="empty-state">读取目录失败：${esc(err.message)}</div>`;
    }
  };

  loadDir('');
}

/* ==================== Bootstrap & Event Wiring ==================== */

function initTheme() {
  const saved = localStorage.getItem('autosrt_theme');
  const preferDark = window.matchMedia?.('(prefers-color-scheme: dark)').matches;
  const theme = saved || (preferDark ? 'dark' : 'light');
  document.documentElement.setAttribute('data-theme', theme);
  document.getElementById('btn-theme')?.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('autosrt_theme', next);
  });
}

async function bootstrap() {
  initTheme();

  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => actions.navigate(btn.dataset.route));
  });
  document.getElementById('btn-quick-scan')?.addEventListener('click', () => actions.triggerScan());
  document.getElementById('btn-toggle-worker')?.addEventListener('click', () => actions.toggleWorker());
  document.getElementById('btn-add-video')?.addEventListener('click', () => {
    openFsModal({
      title: '手动选择视频文件或目录加入生成队列',
      selectFiles: true,
      onConfirm: (paths, force) => actions.enqueueManualPaths(paths, force),
    });
  });

  document.getElementById('drawer-close')?.addEventListener('click', closeDrawer);
  document.getElementById('drawer-backdrop')?.addEventListener('click', closeDrawer);
  document.getElementById('modal-close')?.addEventListener('click', closeModal);
  document.getElementById('modal-backdrop')?.addEventListener('click', (e) => {
    if (e.target.id === 'modal-backdrop') closeModal();
  });

  document.querySelectorAll('[data-drawer-tab]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      store.activeDrawerTab = btn.dataset.drawerTab;
      document.querySelectorAll('[data-drawer-tab]').forEach((b) => {
        b.classList.toggle('active', b.dataset.drawerTab === store.activeDrawerTab);
      });
      if (store.activeDrawerTab === 'subtitles' && store.activeDrawerTaskId) {
        store.drawerSubtitles = await api.getSubtitles(store.activeDrawerTaskId);
      }
      renderDrawerContent();
    });
  });

  await Promise.all([actions.refreshSettings(), actions.refreshSystem(), actions.refreshTasks()]);
  renderCurrentView();

  // Live SSE real-time stream
  connectEvents({
    onState(ok) {
      const el = document.getElementById('sse-indicator');
      if (!el) return;
      el.innerHTML = ok
        ? '<span class="status-dot dot-success"></span><span>实时同步</span>'
        : '<span class="status-dot dot-warning"></span><span>重连中...</span>';
    },
    task_update(task) {
      const idx = store.tasks.findIndex((t) => t.id === task.id);
      if (idx >= 0) store.tasks[idx] = task;
      else store.tasks.unshift(task);

      if (store.activeDrawerTaskId === task.id && store.drawerDetail) {
        store.drawerDetail.task = task;
        if (store.activeDrawerTab === 'logs') renderDrawerContent();
      }
      if (store.route === 'dashboard' || store.route === 'tasks') {
        // Avoid stealing keyboard focus while user is typing in task search box
        if (document.activeElement?.id !== 'task-search-input') {
          renderCurrentView();
        }
      }
      if (!isRunningStatus(task.status)) {
        actions.refreshSystem();
      }
    },
    task_log(entry) {
      if (store.activeDrawerTaskId === entry.task_id && store.drawerDetail) {
        store.drawerDetail.logs.push(entry);
        if (store.activeDrawerTab === 'logs') {
          const consoleEl = document.getElementById('drawer-log-console');
          if (consoleEl) {
            const line = document.createElement('div');
            line.className = 'log-line';
            line.innerHTML = `
              <span class="log-time">${esc((entry.created_at || '').slice(11, 19))}</span>
              <span class="log-stage">[${esc(entry.stage)}]</span>
              <span class="log-level-${esc(entry.level)}">${esc(entry.message)}</span>`;
            consoleEl.appendChild(line);
            consoleEl.scrollTop = consoleEl.scrollHeight;
          }
        }
      }
    },
    worker_status(ws) {
      if (store.system) store.system.worker = ws;
      updateShellTelemetry();
    },
    watcher_status(ws) {
      if (store.system) store.system.watcher = ws;
      updateShellTelemetry();
      if (store.route === 'libraries') renderCurrentView();
    },
  });

  // Periodic N100 hardware telemetry poll (5s)
  setInterval(() => actions.refreshSystem(), 5000);
}

bootstrap();
