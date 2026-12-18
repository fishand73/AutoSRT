import { esc, fmtBytes, fmtDuration, fmtTimeShort, isRunningStatus, statusMeta, store } from '../state.js';

const PIPELINE_STEPS = [
  { key: 'probing', label: '1. 探针检查' },
  { key: 'extracting', label: '2. 抽 16k 音轨' },
  { key: 'transcribing', label: '3. 本地 ASR' },
  { key: 'glossary', label: '4. 全局建表' },
  { key: 'translating', label: '5. 带表分块译' },
  { key: 'writing', label: '6. 原子落盘' },
];

export function renderDashboard(container, actions) {
  const sys = store.system;
  if (!sys) {
    container.innerHTML = '<div class="empty-state">正在连接 AutoSRT 服务...</div>';
    return;
  }

  const stats = sys.stats || { counts: {} };
  const counts = stats.counts || {};
  const hw = sys.hardware || {};
  const deps = sys.dependencies || {};
  const cfg = store.settings;
  const activeTasks = store.tasks.filter((t) => isRunningStatus(t.status));
  const recentTasks = store.tasks.slice(0, 6);
  const workerInfo = sys.worker || {};

  function laneBadge(status) {
    if (status === 'probing' || status === 'extracting') {
      return '<span class="pill pill-amber">预抽音通道</span>';
    }
    if (status === 'transcribing') {
      return '<span class="pill pill-blue-soft">本地 ASR 通道</span>';
    }
    return '<span class="pill pill-green">云端翻译通道</span>';
  }

  const alerts = [];
  if (!deps.ffmpeg?.ok || !deps.ffprobe?.ok) {
    alerts.push({
      cls: 'alert-warn',
      msg: '未检测到宿主机 ffmpeg / ffprobe，请前往「系统设置 -> 字幕与跳过」确认可执行文件路径。',
      btn: '去配置路径',
      route: 'settings',
    });
  }
  if (!deps.active_engine_ready) {
    alerts.push({
      cls: 'alert-warn',
      msg: `当前选用的 ASR 引擎 (${deps.active_engine}) 尚未完成依赖或模型下载，请先前往「引擎与模型」一键下载。`,
      btn: '下载模型',
      route: 'models',
    });
  }
  if (cfg && cfg.llm?.enabled && !cfg.llm?.has_any_ready_provider) {
    alerts.push({
      cls: 'alert-info',
      msg: '尚未配置可用的翻译大模型 Provider：当前仅会生成 .orig.srt 原文字幕。前往「系统设置」添加一个或多个免费/低价模型即可解锁两段式精准翻译。',
      btn: '配置大模型',
      route: 'settings',
    });
  }

  container.innerHTML = `
    <div class="stack">
      ${alerts
        .map(
          (a) => `
          <div class="alert ${a.cls}">
            <span>${esc(a.msg)}</span>
            <button class="btn btn-sm btn-primary" data-jump-route="${a.route}">${esc(a.btn)}</button>
          </div>`
        )
        .join('')}

      ${
        activeTasks.length
          ? activeTasks
              .map((activeTask) => {
                const stepIndex = PIPELINE_STEPS.findIndex((s) => s.key === activeTask.status);
                return `
                  <section class="pipeline-hero">
                    <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
                      <div style="min-width:0;flex:1">
                        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                          ${laneBadge(activeTask.status)}
                          <strong class="truncate" style="font-size:15px">${esc(activeTask.file_name)}</strong>
                        </div>
                        <div class="small muted" style="margin-top:4px">${esc(activeTask.stage_label || '')}</div>
                      </div>
                      <div style="display:flex;align-items:center;gap:10px">
                        <span class="mono" style="font-weight:700;font-size:15px">${Math.round(activeTask.progress || 0)}%</span>
                        <button class="btn btn-sm btn-secondary" data-open-task="${esc(activeTask.id)}">查看实时日志</button>
                        <button class="btn btn-sm btn-danger" data-cancel-task="${esc(activeTask.id)}">取消</button>
                      </div>
                    </div>
                    <div class="progress-track" style="margin-top:12px">
                      <div class="progress-fill" style="width:${Math.min(100, Math.max(0, activeTask.progress || 0))}%"></div>
                    </div>
                    <div class="stepper">
                      ${PIPELINE_STEPS.map((st, idx) => {
                        const cls = idx < stepIndex ? 'done' : idx === stepIndex ? 'active' : '';
                        return `<div class="step-chip ${cls}">${esc(st.label)}</div>`;
                      }).join('')}
                    </div>
                  </section>`;
              })
              .join('')
          : `
          <section class="card" style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap">
            <div>
              <div style="display:flex;align-items:center;gap:8px">
                <span class="status-dot ${sys.worker?.paused ? 'dot-warning' : 'dot-success'}"></span>
                <strong style="font-size:15px">${sys.worker?.paused ? '后台队列已暂停' : '后台异步流水线待命中'}</strong>
              </div>
              <div class="card-desc">
                ${
                  sys.watcher?.watched_dirs?.length
                    ? `正在通过 ${esc(sys.watcher.mode)} 监听 ${sys.watcher.watched_dirs.length} 个 NAS 媒体目录，新入库视频将在文件写入稳定后自动检测并生成字幕。`
                    : '尚未配置监听目录，请前往「监听与媒体库」添加飞牛媒体文件夹，或点击右上角「添加视频」手动生成。'
                }
              </div>
            </div>
            <div style="display:flex;gap:8px">
              <button class="btn btn-secondary" data-jump-route="libraries">管理监听目录</button>
              <button class="btn btn-primary" id="dash-scan-btn">立即扫描媒体库</button>
            </div>
          </section>`
      }

      <section class="grid-4">
        <div class="kpi-card">
          <div class="kpi-label">已完成影片</div>
          <div class="kpi-value">${counts.completed || 0}</div>
          <div class="kpi-foot">累计转写 ${fmtDuration(stats.total_duration_sec)} · ${stats.total_segments || 0} 句</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">排队 / 进行中</div>
          <div class="kpi-value">${(counts.pending || 0) + (counts.running || 0)}</div>
          <div class="kpi-foot">进行中 ${counts.running || 0}（ASR ${(workerInfo.asr_active_ids || []).length}/${workerInfo.asr_concurrency || 1} · 翻译 ${(workerInfo.llm_active_ids || []).length}/${workerInfo.llm_task_concurrency || 2}）· 等待 ${counts.pending || 0}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">智能跳过已有中字</div>
          <div class="kpi-value">${counts.skipped || 0}</div>
          <div class="kpi-foot">ffprobe 内封 + 外挂自动去重</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">累计 LLM Tokens</div>
          <div class="kpi-value">${(((stats.total_prompt_tokens || 0) + (stats.total_completion_tokens || 0)) / 1000).toFixed(1)}k</div>
          <div class="kpi-foot">输入 ${((stats.total_prompt_tokens || 0) / 1000).toFixed(1)}k · 输出 ${((stats.total_completion_tokens || 0) / 1000).toFixed(1)}k</div>
        </div>
      </section>

      <section class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">NAS 硬件与依赖自检</h3>
              <div class="card-desc truncate">${esc(hw.cpu_model || 'x86_64 Processor')} (${hw.cpu_cores || 4} 核 / ${hw.cpu_threads || 4} 线程)</div>
            </div>
            ${hw.cpu_temp_c != null ? `<span class="pill ${hw.cpu_temp_c > 78 ? 'pill-amber' : 'pill-green'}">${hw.cpu_temp_c}°C</span>` : ''}
          </div>
          <div class="stack" style="gap:10px">
            <div>
              <div class="mini-row">
                <span class="mini-label">CPU 总负载</span>
                <span class="mini-val">${hw.cpu_percent ?? 0}%</span>
              </div>
              <div class="progress-track"><div class="progress-fill" style="width:${hw.cpu_percent ?? 0}%"></div></div>
              ${
                hw.cpu_per_core?.length
                  ? `<div class="cores-grid">${hw.cpu_per_core
                      .slice(0, 8)
                      .map(
                        (v, i) => `
                        <div class="core-box">
                          <div class="small muted">Core ${i}</div>
                          <div class="mono" style="font-weight:700">${v}%</div>
                        </div>`
                      )
                      .join('')}</div>`
                  : ''
              }
            </div>
            <div>
              <div class="mini-row">
                <span class="mini-label">内存使用</span>
                <span class="mini-val">${fmtBytes(hw.mem_used_bytes)} / ${fmtBytes(hw.mem_total_bytes)} (${hw.mem_percent ?? 0}%)</span>
              </div>
              <div class="progress-track"><div class="progress-fill" style="width:${hw.mem_percent ?? 0}%;background:linear-gradient(90deg,#6366f1,#8b5cf6)"></div></div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:4px">
              <span class="pill ${deps.ffmpeg?.ok ? 'pill-green' : 'pill-red'}">ffmpeg ${deps.ffmpeg?.ok ? '✓' : '缺失'}</span>
              <span class="pill ${deps.ffprobe?.ok ? 'pill-green' : 'pill-red'}">ffprobe ${deps.ffprobe?.ok ? '✓' : '缺失'}</span>
              <span class="pill ${deps.packages?.sensevoice ? 'pill-green' : 'pill-gray'}">SenseVoice (sherpa-onnx) ${deps.packages?.sensevoice ? '✓' : '未装'}</span>
              <span class="pill ${deps.packages?.faster_whisper ? 'pill-green' : 'pill-gray'}">faster-whisper ${deps.packages?.faster_whisper ? '✓' : '未装'}</span>
              <span class="pill pill-gray">数据盘剩余 ${fmtBytes(hw.disk_free_bytes)}</span>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">近期任务动态</h3>
              <div class="card-desc">点击任意任务可查看实时日志、编辑术语表与校对双语字幕</div>
            </div>
            <button class="btn btn-sm btn-ghost" data-jump-route="tasks">查看全部 →</button>
          </div>
          ${
            recentTasks.length
              ? `<div class="stack" style="gap:8px">
                  ${recentTasks
                    .map((t) => {
                      const sm = statusMeta(t.status);
                      return `
                        <div class="fs-item" style="border:1px solid var(--border-subtle);border-radius:10px" data-open-task="${esc(t.id)}">
                          <div style="min-width:0;flex:1">
                            <div class="truncate" style="font-weight:600">${esc(t.file_name)}</div>
                            <div class="small muted truncate">${esc(t.stage_label || t.skip_reason || t.error_message || '')}</div>
                          </div>
                          <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
                            <span class="small muted">${fmtTimeShort(t.updated_at)}</span>
                            <span class="pill ${sm.cls}">${sm.label}</span>
                          </div>
                        </div>`;
                    })
                    .join('')}
                </div>`
              : '<div class="empty-state">暂无字幕任务记录，点击「立即扫描」或「添加视频」开始体验。</div>'
          }
        </div>
      </section>
    </div>
  `;

  container.querySelectorAll('[data-jump-route]').forEach((el) => {
    el.addEventListener('click', () => actions.navigate(el.dataset.jumpRoute));
  });
  container.querySelectorAll('[data-open-task]').forEach((el) => {
    el.addEventListener('click', () => actions.openTaskDrawer(el.dataset.openTask));
  });
  container.querySelectorAll('[data-cancel-task]').forEach((el) => {
    el.addEventListener('click', () => actions.cancelTask(el.dataset.cancelTask));
  });
  container.querySelector('#dash-scan-btn')?.addEventListener('click', () => actions.triggerScan());
}
