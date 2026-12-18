import { esc, fmtDuration, fmtTimeShort, isRunningStatus, statusMeta, store } from '../state.js';

const FILTERS = [
  { key: 'all', label: '全部' },
  { key: 'running', label: '进行中' },
  { key: 'pending', label: '排队中' },
  { key: 'completed', label: '已完成' },
  { key: 'skipped', label: '已跳过' },
  { key: 'failed', label: '失败' },
];

export function renderTasks(container, actions) {
  const tasks = store.tasks || [];
  const counts = store.system?.stats?.counts || {};

  container.innerHTML = `
    <div class="card">
      <div class="toolbar-row">
        <div class="filter-pills">
          ${FILTERS.map((f) => {
            const cnt = f.key === 'all' ? counts.total : counts[f.key];
            return `
              <button class="filter-pill ${store.taskFilter === f.key ? 'active' : ''}" data-filter="${f.key}">
                ${f.label}${cnt != null ? ` (${cnt})` : ''}
              </button>`;
          }).join('')}
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <input id="task-search-input" type="search" placeholder="搜索文件名或路径..." value="${esc(store.taskSearch)}" style="width:220px" />
          <button id="btn-clear-history" class="btn btn-secondary btn-sm">清理已完成/跳过</button>
        </div>
      </div>

      ${
        tasks.length
          ? `
          <div class="table-wrap">
            <table class="fnos-table mobile-cards">
              <thead>
                <tr>
                  <th style="min-width:240px">视频文件</th>
                  <th>状态与阶段进度</th>
                  <th>引擎 / 语种</th>
                  <th>输出字幕与术语</th>
                  <th>耗时 / 更新</th>
                  <th style="text-align:right">操作</th>
                </tr>
              </thead>
              <tbody>
                ${tasks
                  .map((t) => {
                    const sm = statusMeta(t.status);
                    const running = isRunningStatus(t.status);
                    const outputs = t.output_srt_paths || [];
                    const glossCount = t.glossary?.glossary?.length || 0;
                    return `
                      <tr>
                        <td>
                          <div class="truncate" style="max-width:300px;font-weight:600;cursor:pointer" data-open-task="${esc(t.id)}" title="${esc(t.video_path)}">
                            ${esc(t.file_name)}
                          </div>
                          <div class="small muted truncate" style="max-width:300px">${esc(t.video_path)}</div>
                        </td>
                        <td style="min-width:220px" data-label="状态与进度">
                          <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px">
                            <span class="pill ${sm.cls}">${sm.label}</span>
                            ${running ? `<span class="mono small">${Math.round(t.progress || 0)}%</span>` : ''}
                          </div>
                          ${
                            running
                              ? `<div class="progress-track" style="height:6px;margin-bottom:4px"><div class="progress-fill" style="width:${t.progress || 0}%"></div></div>`
                              : ''
                          }
                          <div class="small muted truncate" style="max-width:260px" title="${esc(t.error_message || t.skip_reason || t.stage_label || '')}">
                            ${esc(t.error_message || t.skip_reason || t.stage_label || '')}
                          </div>
                        </td>
                        <td data-label="引擎与时长">
                          <div class="small">${esc(t.asr_engine || '--')} · ${esc(t.detected_language || '--')} · ${t.duration_sec ? fmtDuration(t.duration_sec) : '--'}</div>
                        </td>
                        <td data-label="输出与术语">
                          <div style="display:flex;flex-wrap:wrap;gap:4px">
                            ${outputs
                              .map((p) => `<span class="pill pill-green">${esc(p.split(/[/\\]/).pop())}</span>`)
                              .join('')}
                            ${glossCount ? `<span class="pill pill-blue-soft">术语 ${glossCount}</span>` : ''}
                            ${!outputs.length && !glossCount ? '<span class="small muted">--</span>' : ''}
                          </div>
                        </td>
                        <td data-label="耗时与更新">
                          <div class="small">${t.elapsed_sec ? `${t.elapsed_sec.toFixed(1)}s` : '--'} · <span class="muted">${fmtTimeShort(t.updated_at)}</span></div>
                        </td>
                        <td class="mobile-actions" style="text-align:right;white-space:nowrap">
                          <button class="btn btn-sm btn-secondary" data-open-task="${esc(t.id)}">详情</button>
                          ${
                            t.orig_srt_path && !running
                              ? `<button class="btn btn-sm btn-ghost" data-retranslate-task="${esc(t.id)}" title="复用 .orig.srt 仅重新翻译">重译</button>`
                              : ''
                          }
                          ${
                            running || t.status === 'pending'
                              ? `<button class="btn btn-sm btn-danger" data-cancel-task="${esc(t.id)}">取消</button>`
                              : `<button class="btn btn-sm btn-ghost" data-retry-task="${esc(t.id)}">重跑</button>
                                 <button class="btn btn-sm btn-ghost" data-delete-task="${esc(t.id)}">删除</button>`
                          }
                        </td>
                      </tr>`;
                  })
                  .join('')}
              </tbody>
            </table>
          </div>`
          : '<div class="empty-state">当前筛选条件下没有任务记录。</div>'
      }
    </div>
  `;

  container.querySelectorAll('[data-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      store.taskFilter = btn.dataset.filter;
      actions.refreshTasks();
    });
  });

  const searchInput = container.querySelector('#task-search-input');
  let timer = null;
  searchInput?.addEventListener('input', (e) => {
    store.taskSearch = e.target.value;
    clearTimeout(timer);
    timer = setTimeout(() => actions.refreshTasks(), 260);
  });

  container.querySelector('#btn-clear-history')?.addEventListener('click', () => actions.clearHistory());
  container.querySelectorAll('[data-open-task]').forEach((el) => {
    el.addEventListener('click', () => actions.openTaskDrawer(el.dataset.openTask));
  });
  container.querySelectorAll('[data-cancel-task]').forEach((el) => {
    el.addEventListener('click', () => actions.cancelTask(el.dataset.cancelTask));
  });
  container.querySelectorAll('[data-retry-task]').forEach((el) => {
    el.addEventListener('click', () => actions.retryTask(el.dataset.retryTask, false));
  });
  container.querySelectorAll('[data-retranslate-task]').forEach((el) => {
    el.addEventListener('click', () => actions.retryTask(el.dataset.retranslateTask, true));
  });
  container.querySelectorAll('[data-delete-task]').forEach((el) => {
    el.addEventListener('click', () => actions.deleteTask(el.dataset.deleteTask));
  });
}
