import { esc, fmtBytes, store } from '../state.js';

export function renderModels(container, actions) {
  const data = store.modelsData;
  if (!data) {
    container.innerHTML = '<div class="empty-state">正在加载 ASR 模型与引擎信息...</div>';
    return;
  }

  const pkgs = data.packages || {};
  const installs = data.package_installs || {};
  const models = data.models || [];
  const svModels = models.filter((m) => m.engine === 'sensevoice');
  const fwModels = models.filter((m) => m.engine === 'faster_whisper');
  const diarModels = models.filter((m) => m.engine === 'diarization');

  const renderPkgBadge = (engine) => {
    const inst = installs[engine];
    if (inst?.status === 'installing') {
      return '<span class="pill pill-blue-soft">正在 pip 安装依赖...</span>';
    }
    if (pkgs[engine]) {
      return '<span class="pill pill-green">Python 引擎已安装</span>';
    }
    return `<button class="btn btn-sm btn-primary" data-install-pkg="${engine}">一键安装引擎依赖</button>`;
  };

  const renderModelCard = (m) => {
    const dl = m.download;
    const isDl = dl && dl.status === 'downloading';
    return `
      <div class="card" style="padding:15px 16px;display:flex;flex-direction:column;gap:10px">
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px">
          <div>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <strong>${esc(m.name)}</strong>
              ${m.recommended_n100 ? '<span class="pill pill-blue-soft">N100 推荐</span>' : ''}
              ${m.installed ? '<span class="pill pill-green">已就绪</span>' : '<span class="pill pill-gray">未下载</span>'}
            </div>
            <div class="small muted" style="margin-top:4px">${esc(m.description)}</div>
          </div>
          <span class="mono small muted" style="flex-shrink:0">~${m.size_mb} MB</span>
        </div>

        ${
          isDl
            ? `
            <div>
              <div class="mini-row">
                <span class="small muted">${esc(dl.message || '下载中...')}</span>
                <span class="mono small">${dl.progress || 0}% ${dl.total_bytes ? `(${fmtBytes(dl.downloaded_bytes)} / ${fmtBytes(dl.total_bytes)})` : ''}</span>
              </div>
              <div class="progress-track"><div class="progress-fill" style="width:${dl.progress || 0}%"></div></div>
            </div>`
            : dl?.status === 'failed'
            ? `<div class="small" style="color:var(--danger)">上次下载失败：${esc(dl.error || dl.message)}</div>`
            : ''
        }

        <div style="display:flex;align-items:center;justify-content:space-between;margin-top:auto;padding-top:4px">
          <span class="small muted">${m.installed ? `磁盘占用 ${fmtBytes(m.disk_bytes)}` : '支持国内镜像加速'}</span>
          <div style="display:flex;gap:6px">
            ${
              m.installed
                ? `<button class="btn btn-sm btn-danger" data-delete-model="${esc(m.id)}">删除权重</button>`
                : `<button class="btn btn-sm btn-primary" data-download-model="${esc(m.id)}" ${isDl ? 'disabled' : ''}>${isDl ? '下载中...' : '下载模型'}</button>`
            }
          </div>
        </div>
      </div>`;
  };

  container.innerHTML = `
    <div class="stack">
      <section class="grid-2">
        <div class="card" style="${data.active_engine === 'sensevoice' ? 'border-color:var(--primary);box-shadow:0 0 0 1px var(--primary-soft)' : ''}">
          <div class="card-header" style="margin-bottom:8px">
            <div>
              <h3 class="card-title">SenseVoiceSmall (sherpa-onnx)</h3>
              <div class="card-desc">Intel N100 主力推荐 · 非自回归 INT8 约 10x~17x 实时 · ~1GB 内存</div>
            </div>
            ${data.active_engine === 'sensevoice' ? '<span class="pill pill-blue-soft">当前启用</span>' : `<button class="btn btn-sm btn-secondary" data-use-engine="sensevoice">切换为此引擎</button>`}
          </div>
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
            <span class="small muted">擅长中/日/韩/粤/英多语种，搭配 Silero-VAD 精准切句</span>
            ${renderPkgBadge('sensevoice')}
          </div>
        </div>

        <div class="card" style="${data.active_engine === 'faster_whisper' ? 'border-color:var(--primary);box-shadow:0 0 0 1px var(--primary-soft)' : ''}">
          <div class="card-header" style="margin-bottom:8px">
            <div>
              <h3 class="card-title">faster-whisper (CTranslate2)</h3>
              <div class="card-desc">欧美影视与小语种备选 · INT8 量化 · 内置 Silero-VAD 防幻觉</div>
            </div>
            ${data.active_engine === 'faster_whisper' ? '<span class="pill pill-blue-soft">当前启用</span>' : `<button class="btn btn-sm btn-secondary" data-use-engine="faster_whisper">切换为此引擎</button>`}
          </div>
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
            <span class="small muted">Small 模型在 N100 约 1.5x~3x 实时，欧美剧长难句精度高</span>
            ${renderPkgBadge('faster_whisper')}
          </div>
        </div>
      </section>

      <section class="stack" style="gap:10px">
        <div style="display:flex;align-items:center;justify-content:space-between">
          <h3 style="margin:0;font-size:15px">SenseVoiceSmall & Silero-VAD 模型（需同时下载 VAD + 识别模型）</h3>
          <span class="small muted mono">目录：${esc(data.models_dir)}</span>
        </div>
        <div class="grid-3">${svModels.map(renderModelCard).join('')}</div>
      </section>

      <section class="stack" style="gap:10px">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
          <h3 style="margin:0;font-size:15px">说话人声纹分离模型（可选增强 · SenseVoice / Whisper 通用）</h3>
          <span class="small muted">开启「系统设置 → 本地 ASR → 声纹说话人分离」后生效</span>
        </div>
        <div class="grid-3">${diarModels.map(renderModelCard).join('')}</div>
      </section>

      <section class="stack" style="gap:10px">
        <h3 style="margin:0;font-size:15px">faster-whisper CTranslate2 模型库</h3>
        <div class="grid-3">${fwModels.map(renderModelCard).join('')}</div>
      </section>
    </div>
  `;

  container.querySelectorAll('[data-download-model]').forEach((btn) => {
    btn.addEventListener('click', () => actions.downloadModel(btn.dataset.downloadModel));
  });
  container.querySelectorAll('[data-delete-model]').forEach((btn) => {
    btn.addEventListener('click', () => actions.deleteModel(btn.dataset.deleteModel));
  });
  container.querySelectorAll('[data-install-pkg]').forEach((btn) => {
    btn.addEventListener('click', () => actions.installPackage(btn.dataset.installPkg));
  });
  container.querySelectorAll('[data-use-engine]').forEach((btn) => {
    btn.addEventListener('click', () => actions.switchEngine(btn.dataset.useEngine));
  });
}
