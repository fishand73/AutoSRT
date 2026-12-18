import { esc, fmtBytes, store } from '../state.js';

export function renderLibraries(container, actions) {
  const cfg = store.settings;
  const watcher = store.system?.watcher || {};
  const watchDirs = cfg?.watcher?.watch_dirs || [];
  const fnosPaths = store.fnosAccessiblePaths || [];
  const inspect = store.libraryInspect;

  const missingAuthorized = fnosPaths.filter((p) => !watchDirs.includes(p));

  container.innerHTML = `
    <div class="stack">
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">实时监听目录 (watchdog)</h3>
            <div class="card-desc">
              状态：<span class="pill ${watcher.mode === 'inotify' || watcher.mode === 'polling' ? 'pill-green' : 'pill-gray'}">${esc(watcher.mode || 'stopped')}</span>
              · 稳定防抖中：${watcher.debouncing_files || 0} 个文件
              ${watcher.last_scan_at ? ` · 上次扫描：${esc(watcher.last_scan_at)}` : ''}
            </div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <button id="btn-refresh-auth" class="btn btn-secondary btn-sm">刷新飞牛授权目录</button>
            <button id="btn-clear-cache" class="btn btn-secondary btn-sm">重置跳过缓存</button>
            <button id="btn-add-watch-dir" class="btn btn-primary btn-sm">+ 添加监听目录</button>
          </div>
        </div>

        ${
          missingAuthorized.length
            ? `
            <div class="alert alert-info" style="margin-bottom:14px">
              <div>
                <strong>⭐ 检测到飞牛 NAS 已授权文件夹：</strong>
                <span class="small muted">以下目录已在飞牛应用设置中授权访问，可直接加入自动监听：</span>
                <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px">
                  ${missingAuthorized
                    .map(
                      (p) => `<button class="btn btn-sm btn-secondary" data-quick-add-dir="${esc(p)}">+ 监听 ${esc(p)}</button>`
                    )
                    .join('')}
                </div>
              </div>
            </div>`
            : fnosPaths.length === 0
            ? `
            <div class="alert alert-warn" style="margin-bottom:14px">
              <span class="small">暂未检测到飞牛系统注入的授权目录。如刚在飞牛「应用中心 -> AutoSRT -> 应用设置」中添加了个人文件目录，请先在飞牛应用中心<strong>重启一次 AutoSRT</strong>，再点击「刷新飞牛授权目录」。</span>
            </div>`
            : ''
        }

        ${
          watchDirs.length
            ? `<div class="stack" style="gap:8px">
                ${watchDirs
                  .map(
                    (dir) => `
                    <div class="fs-item watch-dir-row" style="border:1px solid var(--border-subtle);border-radius:10px;cursor:default">
                      <div style="min-width:0;flex:1">
                        <div class="mono truncate" style="font-weight:600">${esc(dir)}</div>
                        <div class="small muted">递归监听新增视频 · 自动跳过已有 .zh.srt/.ass 或内封中文字幕</div>
                      </div>
                      <div style="display:flex;gap:6px;flex-shrink:0">
                        <button class="btn btn-sm btn-secondary" data-inspect-dir="${esc(dir)}">字幕体检</button>
                        <button class="btn btn-sm btn-secondary" data-scan-dir="${esc(dir)}">扫描入队</button>
                        <button class="btn btn-sm btn-danger" data-remove-dir="${esc(dir)}">移除</button>
                      </div>
                    </div>`
                  )
                  .join('')}
              </div>`
            : '<div class="empty-state">尚未添加监听目录。点击右上角「+ 添加监听目录」从飞牛存储空间选择影视文件夹。</div>'
        }
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">媒体库字幕健康度体检</h3>
            <div class="card-desc">快速查看目录下哪些电影/剧集缺少中文字幕，支持勾选手动批量生成</div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            ${
              store.selectedLibraryDir
                ? `<button id="btn-deep-probe" class="btn btn-secondary btn-sm">ffprobe 深度检测内封</button>
                   <button id="btn-queue-selected" class="btn btn-primary btn-sm">将勾选视频加入队列</button>`
                : ''
            }
          </div>
        </div>

        ${
          inspect
            ? `
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px">
              <span class="mono small">${esc(inspect.directory)}</span>
              <div style="display:flex;gap:6px;flex-wrap:wrap">
                <span class="pill pill-gray">共 ${inspect.summary.total} 部</span>
                <span class="pill pill-amber">待生成 ${inspect.summary.needs_subtitle}</span>
                <span class="pill pill-green">已有外挂中字 ${inspect.summary.has_external_zh}</span>
                <span class="pill pill-blue-soft">已内封中字 ${inspect.summary.has_embedded_zh}</span>
              </div>
            </div>
            ${
              inspect.items.length
                ? `
                <div class="table-wrap">
                  <table class="fnos-table mobile-cards">
                    <thead>
                      <tr>
                        <th style="width:36px"><input type="checkbox" id="lib-check-all" /></th>
                        <th>视频文件</th>
                        <th>大小</th>
                        <th>字幕状态</th>
                        <th>说明</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${inspect.items
                        .map((item) => {
                          const badge =
                            item.status === 'needs_subtitle'
                              ? '<span class="pill pill-amber">待生成中字</span>'
                              : item.status === 'has_external_zh'
                              ? '<span class="pill pill-green">已有外挂中字</span>'
                              : item.status === 'has_embedded_zh'
                              ? '<span class="pill pill-blue-soft">已内封中字</span>'
                              : '<span class="pill pill-gray">处理/排队中</span>';
                          return `
                            <tr>
                              <td>
                                <label style="display:flex;align-items:center;gap:8px">
                                  <input type="checkbox" class="lib-item-cb" value="${esc(item.video_path)}" ${item.status === 'needs_subtitle' ? 'checked' : ''} />
                                  <span class="small muted">选择</span>
                                </label>
                              </td>
                              <td data-label="视频文件">
                                <div class="truncate" style="max-width:340px;font-weight:600">${esc(item.file_name)}</div>
                                <div class="small muted truncate" style="max-width:340px">${esc(item.relative_dir)}</div>
                              </td>
                              <td class="small mono" data-label="文件大小">${fmtBytes(item.file_size)}</td>
                              <td data-label="字幕状态">${badge}</td>
                              <td class="small muted" data-label="说明">
                                ${
                                  item.external_zh_files?.length
                                    ? esc(item.external_zh_files.join(', '))
                                    : item.has_orig_srt
                                    ? '已有 .orig.srt 原文字幕'
                                    : esc(item.cache_reason || '可加入离线生成队列')
                                }
                              </td>
                            </tr>`;
                        })
                        .join('')}
                    </tbody>
                  </table>
                </div>`
                : '<div class="empty-state">该目录下未扫描到支持的视频文件。</div>'
            }`
            : '<div class="empty-state">请点击上方任意监听目录的「字幕体检」按钮查看媒体库字幕覆盖率。</div>'
        }
      </section>
    </div>
  `;

  container.querySelector('#btn-add-watch-dir')?.addEventListener('click', () => {
    actions.openFolderPicker({
      title: '选择要自动监听的 NAS 影视目录',
      selectFiles: false,
      onConfirm: (selectedPath) => actions.addWatchDir(selectedPath),
    });
  });

  container.querySelector('#btn-refresh-auth')?.addEventListener('click', () => actions.refreshSettings());
  container.querySelector('#btn-clear-cache')?.addEventListener('click', () => actions.clearScanCache());
  container.querySelectorAll('[data-quick-add-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.addWatchDir(btn.dataset.quickAddDir));
  });
  container.querySelectorAll('[data-remove-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.removeWatchDir(btn.dataset.removeDir));
  });
  container.querySelectorAll('[data-scan-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.triggerScan([btn.dataset.scanDir], false));
  });
  container.querySelectorAll('[data-inspect-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.inspectLibrary(btn.dataset.inspectDir, false));
  });
  container.querySelector('#btn-deep-probe')?.addEventListener('click', () => {
    if (store.selectedLibraryDir) actions.inspectLibrary(store.selectedLibraryDir, true);
  });

  const checkAll = container.querySelector('#lib-check-all');
  checkAll?.addEventListener('change', (e) => {
    container.querySelectorAll('.lib-item-cb').forEach((cb) => {
      cb.checked = e.target.checked;
    });
  });

  container.querySelector('#btn-queue-selected')?.addEventListener('click', () => {
    const picked = Array.from(container.querySelectorAll('.lib-item-cb:checked')).map((cb) => cb.value);
    actions.enqueueManualPaths(picked, false);
  });
}
