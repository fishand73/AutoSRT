import { esc, store, toast } from '../state.js';

const TABS = [
  { key: 'asr', label: '本地 ASR 引擎' },
  { key: 'llm', label: '两段式 AI 翻译' },
  { key: 'output', label: '字幕输出与跳过规则' },
  { key: 'schedule', label: '监听与 N100 性能调度' },
];

const LLM_PRESETS = {
  gemini: {
    provider: 'gemini',
    base_url: '',
    glossary_model: 'gemini-4-hydrogen',
    translate_model: 'gemini-4-hydrogen',
  },
  gemini_lite: {
    provider: 'gemini',
    base_url: '',
    glossary_model: 'gemini-4-hydrogen',
    translate_model: 'gemini-3.5-flash-lite',
  },
  glm_free: {
    label: '智谱 GLM-4.7-Flash（免费）',
    provider: 'openai_compatible',
    base_url: 'https://open.bigmodel.cn/api/paas/v4',
    glossary_model: 'glm-4.7-flash',
    translate_model: 'glm-4.7-flash',
    chunk_size: 50,
    max_concurrency: 1,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  glm_flash: {
    label: '智谱 GLM-5.3-Flash（低价高配）',
    provider: 'openai_compatible',
    base_url: 'https://open.bigmodel.cn/api/paas/v4',
    glossary_model: 'glm-5.3-flash',
    translate_model: 'glm-5.3-flash',
    chunk_size: 60,
    max_concurrency: 4,
    request_timeout_s: 120,
  },
  deepseek: {
    label: 'DeepSeek 官方（deepseek-flash）',
    provider: 'openai_compatible',
    base_url: 'https://api.deepseek.com/v1',
    glossary_model: 'deepseek-flash',
    translate_model: 'deepseek-flash',
    chunk_size: 60,
    max_concurrency: 4,
    request_timeout_s: 120,
  },
  siliconflow: {
    label: '硅基流动（Qwen3.5-4B 免费）',
    provider: 'openai_compatible',
    base_url: 'https://api.siliconflow.cn/v1',
    glossary_model: 'Qwen/Qwen3.5-4B',
    translate_model: 'Qwen/Qwen3.5-4B',
    chunk_size: 40,
    max_concurrency: 2,
    request_timeout_s: 150,
  },
  modelscope: {
    label: '魔搭 ModelScope（Qwen3.5-27B 免费）',
    provider: 'openai_compatible',
    base_url: 'https://api-inference.modelscope.cn/v1',
    glossary_model: 'Qwen/Qwen3.5-27B',
    translate_model: 'Qwen/Qwen3.5-27B',
    chunk_size: 50,
    max_concurrency: 2,
    request_timeout_s: 150,
  },
  openrouter: {
    label: 'OpenRouter（免费路由）',
    provider: 'openai_compatible',
    base_url: 'https://openrouter.ai/api/v1',
    glossary_model: 'openrouter/free',
    translate_model: 'openrouter/free',
    chunk_size: 50,
    max_concurrency: 2,
    request_timeout_s: 150,
  },
  ollama: {
    provider: 'openai_compatible',
    base_url: 'http://127.0.0.1:11434/v1',
    glossary_model: 'qwen2.5:14b',
    translate_model: 'qwen2.5:14b',
  },
};

export function renderSettings(container, actions) {
  const cfg = store.settings;
  if (!cfg) {
    container.innerHTML = '<div class="empty-state">正在加载配置...</div>';
    return;
  }

  const tab = store.settingsTab || 'asr';

  container.innerHTML = `
    <div class="card">
      <div class="subtabs">
        ${TABS.map(
          (t) => `<button class="subtab ${tab === t.key ? 'active' : ''}" data-stab="${t.key}">${t.label}</button>`
        ).join('')}
      </div>

      <form id="settings-form" class="stack">
        ${tab === 'asr' ? renderAsrTab(cfg) : ''}
        ${tab === 'llm' ? renderLlmTab(cfg) : ''}
        ${tab === 'output' ? renderOutputTab(cfg) : ''}
        ${tab === 'schedule' ? renderScheduleTab(cfg) : ''}

        <div style="display:flex;align-items:center;justify-content:flex-end;gap:10px;padding-top:12px;border-top:1px solid var(--border-subtle)">
          ${tab === 'llm' ? '<button type="button" id="btn-test-llm" class="btn btn-secondary">一键测试 LLM 连通性</button>' : ''}
          <button type="submit" class="btn btn-primary">保存当前配置</button>
        </div>
      </form>
    </div>
  `;

  container.querySelectorAll('[data-stab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      store.settingsTab = btn.dataset.stab;
      renderSettings(container, actions);
    });
  });

  // Preset quick fill in LLM tab
  container.querySelectorAll('[data-llm-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = LLM_PRESETS[btn.dataset.llmPreset];
      if (!p) return;
      const form = container.querySelector('#settings-form');
      form.querySelector('[name="llm.provider"]').value = p.provider;
      form.querySelector('[name="llm.base_url"]').value = p.base_url;
      form.querySelector('[name="llm.glossary_model"]').value = p.glossary_model;
      form.querySelector('[name="llm.translate_model"]').value = p.translate_model;
      if (p.chunk_size != null) form.querySelector('[name="llm.chunk_size"]').value = p.chunk_size;
      if (p.max_concurrency != null) form.querySelector('[name="llm.max_concurrency"]').value = p.max_concurrency;
      if (p.request_timeout_s != null) form.querySelector('[name="llm.request_timeout_s"]').value = p.request_timeout_s;
      if (p.disable_thinking != null) {
        const dtEl = form.querySelector('[name="llm.disable_thinking"]');
        if (dtEl) dtEl.checked = Boolean(p.disable_thinking);
      }
      toast(`已填充「${p.label || btn.textContent.trim()}」预设，请填入 API Key 后测试并保存`, 'info');
    });
  });

  container.querySelector('#btn-test-llm')?.addEventListener('click', () => {
    const form = container.querySelector('#settings-form');
    const payload = {
      provider: form.querySelector('[name="llm.provider"]')?.value,
      api_key: form.querySelector('[name="llm.api_key"]')?.value || undefined,
      base_url: form.querySelector('[name="llm.base_url"]')?.value,
      translate_model: form.querySelector('[name="llm.translate_model"]')?.value,
      request_timeout_s: Number(form.querySelector('[name="llm.request_timeout_s"]')?.value || 120),
      disable_thinking: Boolean(form.querySelector('[name="llm.disable_thinking"]')?.checked),
    };
    actions.testLlm(payload);
  });

  container.querySelector('#settings-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const patch = collectTabPatch(tab, e.currentTarget);
    actions.saveSettings(patch);
  });

  // Watch dir & fnOS authorized folder actions inside schedule tab
  container.querySelector('#btn-set-refresh-auth')?.addEventListener('click', () => actions.refreshSettings());
  container.querySelector('#btn-set-browse-dir')?.addEventListener('click', () => {
    actions.openFolderPicker({
      title: '选择要自动监听的 NAS 影视目录',
      selectFiles: false,
      onConfirm: (selectedPath) => actions.addWatchDir(selectedPath),
    });
  });
  container.querySelector('#btn-set-add-manual')?.addEventListener('click', () => {
    const val = container.querySelector('#set-manual-dir')?.value?.trim();
    if (val) actions.addWatchDir(val);
  });
  container.querySelectorAll('[data-set-add-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.addWatchDir(btn.dataset.setAddDir));
  });
  container.querySelectorAll('[data-set-remove-dir]').forEach((btn) => {
    btn.addEventListener('click', () => actions.removeWatchDir(btn.dataset.setRemoveDir));
  });
}

function renderAsrTab(cfg) {
  const a = cfg.asr;
  return `
    <div class="form-grid">
      <div class="form-field">
        <label>首选本地 ASR 引擎</label>
        <select name="asr.engine">
          <option value="sensevoice" ${a.engine === 'sensevoice' ? 'selected' : ''}>SenseVoiceSmall (sherpa-onnx INT8 · N100 极速推荐)</option>
          <option value="faster_whisper" ${a.engine === 'faster_whisper' ? 'selected' : ''}>faster-whisper (CTranslate2 INT8 · 欧美剧优先)</option>
        </select>
        <span class="form-hint">切换引擎后请在「引擎与模型」确保已下载对应权重</span>
      </div>
      <div class="form-field">
        <label>CPU 推理线程数（N100 推荐 4）</label>
        <input type="number" name="asr.cpu_threads" min="1" max="32" value="${a.cpu_threads}" />
        <span class="form-hint">Intel N100 为 4 物理核，设为 3~4 兼顾速度与系统流畅度</span>
      </div>
      <div class="form-field">
        <label>源语音识别语种</label>
        <select name="asr.language">
          <option value="auto" ${a.language === 'auto' ? 'selected' : ''}>自动检测 (Auto)</option>
          <option value="en" ${a.language === 'en' ? 'selected' : ''}>英语 (en)</option>
          <option value="ja" ${a.language === 'ja' ? 'selected' : ''}>日语 (ja)</option>
          <option value="ko" ${a.language === 'ko' ? 'selected' : ''}>韩语 (ko)</option>
          <option value="zh" ${a.language === 'zh' ? 'selected' : ''}>中文普通话 (zh)</option>
          <option value="yue" ${a.language === 'yue' ? 'selected' : ''}>粤语 (yue)</option>
        </select>
      </div>
      <div class="form-field">
        <label>模型空闲自动卸载时间（秒）</label>
        <input type="number" name="asr.unload_model_after_idle_s" min="0" max="86400" value="${a.unload_model_after_idle_s}" />
        <span class="form-hint">无任务时自动释放内存（8GB N100 建议 300 秒，0 表示常驻）</span>
      </div>

      <div class="form-field">
        <label>SenseVoiceSmall 精度版本</label>
        <select name="asr.sensevoice_model">
          <option value="sensevoice-int8" ${a.sensevoice_model === 'sensevoice-int8' ? 'selected' : ''}>INT8 量化（约 160MB · 强烈推荐）</option>
          <option value="sensevoice-fp32" ${a.sensevoice_model === 'sensevoice-fp32' ? 'selected' : ''}>FP32 全精度（约 890MB）</option>
        </select>
      </div>
      <div class="form-field">
        <label>faster-whisper 模型规模</label>
        <select name="asr.whisper_model">
          <option value="tiny" ${a.whisper_model === 'tiny' ? 'selected' : ''}>tiny (75MB)</option>
          <option value="base" ${a.whisper_model === 'base' ? 'selected' : ''}>base (145MB)</option>
          <option value="small" ${a.whisper_model === 'small' ? 'selected' : ''}>small (480MB · N100 均衡推荐)</option>
          <option value="medium" ${a.whisper_model === 'medium' ? 'selected' : ''}>medium (1.5GB · 夜间挂机)</option>
          <option value="large-v3-turbo" ${a.whisper_model === 'large-v3-turbo' ? 'selected' : ''}>large-v3-turbo (1.6GB · 极致精度)</option>
        </select>
      </div>

      <div class="form-field">
        <label>Silero-VAD 语音检测阈值 (0.1 ~ 0.95)</label>
        <input type="number" step="0.05" name="asr.vad_threshold" min="0.1" max="0.95" value="${a.vad_threshold}" />
        <span class="form-hint">默认 0.5；背景音/BGM 嘈杂影片可调高至 0.6</span>
      </div>
      <div class="form-field">
        <label>Silero-VAD 最大单句切分时长（秒）</label>
        <input type="number" step="0.5" name="asr.vad_max_speech_s" min="2" max="25" value="${a.vad_max_speech_s}" />
        <span class="form-hint">防止长对白合成一整条超长字幕，影视推荐 6~10 秒</span>
      </div>
      <div class="form-field">
        <label>静音断句时长 (ms)</label>
        <input type="number" name="asr.vad_min_silence_ms" min="100" max="3000" value="${a.vad_min_silence_ms}" />
      </div>
      <div class="form-field">
        <label>faster-whisper Beam Size</label>
        <input type="number" name="asr.whisper_beam_size" min="1" max="10" value="${a.whisper_beam_size}" />
      </div>

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>SenseVoice 逆文本正则化 (ITN)</strong>
            <div class="small muted">自动规范标点符号、数字与日期格式，提升后续 LLM 翻译质量</div>
          </div>
          <input type="checkbox" name="asr.sensevoice_use_itn" ${a.sensevoice_use_itn ? 'checked' : ''} />
        </div>
      </div>
    </div>
  `;
}

function renderLlmTab(cfg) {
  const l = cfg.llm;
  return `
    <div class="stack">
      <div class="switch-row">
        <div>
          <strong>启用两段式 AI 大模型翻译</strong>
          <div class="small muted">Pass 1 全局提取剧情梗概与角色/专有名词表 → Pass 2 带表+前 5 句上下文分块并发输出 JSON</div>
        </div>
        <input type="checkbox" name="llm.enabled" ${l.enabled ? 'checked' : ''} />
      </div>

      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span class="small muted">一键填充预设：</span>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="glm_free">智谱 GLM-4.7-Flash（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="glm_flash">智谱 GLM-5.3-Flash</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="modelscope">魔搭 ModelScope（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="deepseek">DeepSeek Flash</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="gemini">Gemini 4 Hydrogen</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="gemini_lite">Gemini 建表 + 3.5 Lite 译</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="siliconflow">硅基流动（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-llm-preset="ollama">本地 Ollama</button>
      </div>

      <div class="form-grid">
        <div class="form-field">
          <label>LLM 协议类型</label>
          <select name="llm.provider">
            <option value="gemini" ${l.provider === 'gemini' ? 'selected' : ''}>Google Gemini (官方 google-genai Interactions API)</option>
            <option value="openai_compatible" ${l.provider === 'openai_compatible' ? 'selected' : ''}>OpenAI 兼容协议 (智谱 GLM / DeepSeek / 硅基流动 / Ollama)</option>
          </select>
        </div>
        <div class="form-field">
          <label>API Base URL（可选）</label>
          <input type="text" name="llm.base_url" value="${esc(l.base_url)}" placeholder="Gemini 官方留空；DeepSeek 填 https://api.deepseek.com/v1" />
        </div>
        <div class="form-field full">
          <label>API Key ${l.has_api_key ? `<span class="pill pill-green" style="margin-left:6px">已保存 ${esc(l.api_key_masked)}</span>` : '<span class="pill pill-amber" style="margin-left:6px">未配置</span>'}</label>
          <input type="password" name="llm.api_key" value="" placeholder="${l.has_api_key ? '留空保持当前已保存的 API Key 不变，输入新值即覆盖' : '粘贴 Gemini / DeepSeek API Key'}" autocomplete="new-password" />
        </div>

        <div class="form-field">
          <label>Pass 1 全局建表模型</label>
          <input type="text" name="llm.glossary_model" value="${esc(l.glossary_model)}" />
          <span class="form-hint">通读全片原文字幕生成剧情梗概+人名专词表（推荐长上下文强模型如 gemini-4-hydrogen）</span>
        </div>
        <div class="form-field">
          <label>Pass 2 分块翻译模型</label>
          <input type="text" name="llm.translate_model" value="${esc(l.translate_model)}" />
          <span class="form-hint">可与 Pass 1 相同，或换用高速低价/免费模型（如 gemini-3.5-flash-lite / deepseek-flash / glm-4.7-flash）</span>
        </div>

        <div class="form-field">
          <label>目标翻译语言</label>
          <input type="text" name="llm.target_language" value="${esc(l.target_language)}" />
        </div>
        <div class="form-field">
          <label>字幕风格预设</label>
          <select name="llm.style_preset">
            <option value="film_natural" ${l.style_preset === 'film_natural' ? 'selected' : ''}>影视自然口语（电影/美剧推荐，去翻译腔）</option>
            <option value="anime" ${l.style_preset === 'anime' ? 'selected' : ''}>二次元日漫风格（贴合称谓与吐槽节奏）</option>
            <option value="documentary" ${l.style_preset === 'documentary' ? 'selected' : ''}>纪录片 / 科普严谨风格</option>
            <option value="literal" ${l.style_preset === 'literal' ? 'selected' : ''}>高保真直译（适合双语学习）</option>
          </select>
        </div>

        <div class="form-field">
          <label>分块大小（每块句数，建议 50~80）</label>
          <input type="number" name="llm.chunk_size" min="20" max="120" value="${l.chunk_size}" />
        </div>
        <div class="form-field">
          <label>历史上下文句数（默认前 5 句）</label>
          <input type="number" name="llm.context_lines" min="0" max="15" value="${l.context_lines}" />
        </div>
        <div class="form-field">
          <label>Pass 2 并发 API 请求数</label>
          <input type="number" name="llm.max_concurrency" min="1" max="16" value="${l.max_concurrency}" />
          <span class="form-hint">智谱免费 glm-4.7-flash 限 1 并发请设为 1；魔搭/Gemini 免费层建议 1~2；付费层可设 4~8</span>
        </div>
        <div class="form-field">
          <label>温度 (Temperature) & 超时 (秒)</label>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
            <input type="number" step="0.05" name="llm.temperature" min="0" max="1.5" value="${l.temperature}" />
            <input type="number" name="llm.request_timeout_s" min="15" max="600" value="${l.request_timeout_s}" />
          </div>
        </div>

        <div class="form-field full">
          <label>自定义附加翻译要求（可选）</label>
          <textarea name="llm.custom_prompt" placeholder="例如：脏话适度口语化；保留英文专业缩写如 API、GPU；不使用网络烂梗...">${esc(l.custom_prompt)}</textarea>
        </div>

        <div class="form-field full">
          <div class="switch-row">
            <div>
              <strong>翻译时关闭模型深度思考模式（强烈推荐）</strong>
              <div class="small muted">自动向 GLM-4.7-Flash / Qwen3.5 等混合推理模型关闭思考输出，提速数倍并防止 180s 超时与 429 连锁限流</div>
            </div>
            <input type="checkbox" name="llm.disable_thinking" ${l.disable_thinking !== false ? 'checked' : ''} />
          </div>
        </div>

        <div class="form-field full">
          <div class="switch-row">
            <div>
              <strong>检测到源语音已是中文时跳过 LLM 翻译</strong>
              <div class="small muted">国语/粤语视频直接落盘 .zh.srt，节省 API Token 开销</div>
            </div>
            <input type="checkbox" name="llm.skip_translation_if_source_is_zh" ${l.skip_translation_if_source_is_zh ? 'checked' : ''} />
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderOutputTab(cfg) {
  const o = cfg.output;
  const p = cfg.probe;
  return `
    <div class="form-grid">
      <div class="form-field">
        <label>落盘字幕格式模式（同级目录，兼容飞牛影视 / Emby / Jellyfin）</label>
        <select name="output.format_mode">
          <option value="zh" ${o.format_mode === 'zh' ? 'selected' : ''}>纯中文字幕 (.zh.srt)</option>
          <option value="bilingual_zh_top" ${o.format_mode === 'bilingual_zh_top' ? 'selected' : ''}>双语字幕：中上原下 (.zh-en.srt)</option>
          <option value="bilingual_orig_top" ${o.format_mode === 'bilingual_orig_top' ? 'selected' : ''}>双语字幕：原上中下 (.zh-en.srt)</option>
          <option value="both" ${o.format_mode === 'both' ? 'selected' : ''}>同时生成 .zh.srt 与双语 .zh-en.srt</option>
        </select>
      </div>
      <div class="form-field">
        <label>输出后缀命名</label>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <input type="text" name="output.zh_suffix" value="${esc(o.zh_suffix)}" title="纯中文后缀" />
          <input type="text" name="output.bilingual_suffix" value="${esc(o.bilingual_suffix)}" title="双语后缀" />
        </div>
      </div>

      <div class="form-field">
        <label>译文自动折行宽度（单行最大字数，0 为不折行）</label>
        <input type="number" name="output.wrap_line_chars" min="0" max="80" value="${o.wrap_line_chars ?? 22}" />
        <span class="form-hint">中文字幕推荐 22 字：超长台词自动在中间标点处折成两行，并清理句末多余句号与杂音行</span>
      </div>

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>保留原文字幕 (.orig.srt)</strong>
            <div class="small muted">强烈推荐开启：便于日后调整术语表或更换大模型时一键「仅重译」，无需再跑 ASR</div>
          </div>
          <input type="checkbox" name="output.keep_orig_srt" ${o.keep_orig_srt ? 'checked' : ''} />
        </div>
      </div>
      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>读取同目录 .nfo 刮削信息辅助全局建表</strong>
            <div class="small muted">自动提取 Emby/Jellyfin/飞牛影视的片名、简介与演员表注入 Pass 1，人名译法更准</div>
          </div>
          <input type="checkbox" name="output.use_nfo_metadata" ${o.use_nfo_metadata ? 'checked' : ''} />
        </div>
      </div>
      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>自动跳过同目录已有外挂中文字幕 (.zh.srt / .ass 等)</strong>
            <div class="small muted">发现同目录已存在中文外挂字幕时直接跳过</div>
          </div>
          <input type="checkbox" name="probe.skip_if_external_zh" ${p.skip_if_external_zh ? 'checked' : ''} />
        </div>
      </div>
      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>ffprobe 检测到视频内封中文字幕时直接跳过</strong>
            <div class="small muted">检查内封字幕流语言标签 (chi/zho/zh) 及轨道标题（简中/繁中/双语）</div>
          </div>
          <input type="checkbox" name="probe.skip_if_embedded_zh" ${p.skip_if_embedded_zh ? 'checked' : ''} />
        </div>
      </div>

      <div class="form-field">
        <label>ffmpeg 自定义路径（留空自动查找）</label>
        <input type="text" name="probe.ffmpeg_path" value="${esc(p.ffmpeg_path)}" placeholder="留空自动搜索 /usr/trim/bin 与 PATH" />
      </div>
      <div class="form-field">
        <label>ffprobe 自定义路径（留空自动查找）</label>
        <input type="text" name="probe.ffprobe_path" value="${esc(p.ffprobe_path)}" placeholder="留空自动搜索 /usr/trim/bin 与 PATH" />
      </div>
    </div>
  `;
}

function renderScheduleTab(cfg) {
  const w = cfg.watcher;
  const s = cfg.schedule;
  const n = cfg.network;
  const watchDirs = w.watch_dirs || [];
  const authPaths = store.fnosAccessiblePaths || [];
  return `
    <div class="stack">
      <div class="card" style="padding:14px 16px;background:var(--bg-surface-subtle)">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:8px">
          <div>
            <strong>监听目录与飞牛授权文件夹</strong>
            <div class="small muted">在飞牛「应用设置 -> 文件夹权限」中添加个人文件/团队文件夹后，可在此一键加入监听（若未同步，请重启一次 AutoSRT 应用）</div>
          </div>
          <div style="display:flex;gap:6px">
            <button type="button" id="btn-set-refresh-auth" class="btn btn-sm btn-secondary">刷新授权目录</button>
            <button type="button" id="btn-set-browse-dir" class="btn btn-sm btn-primary">+ 浏览添加目录</button>
          </div>
        </div>
        ${
          authPaths.length
            ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px">
                ${authPaths
                  .map((p) => {
                    const added = watchDirs.includes(p);
                    return added
                      ? `<span class="pill pill-green">✓ 已监听 ${esc(p)}</span>`
                      : `<button type="button" class="btn btn-sm btn-secondary" data-set-add-dir="${esc(p)}">⭐ 加入监听：${esc(p)}</button>`;
                  })
                  .join('')}
              </div>`
            : `<div class="small muted" style="margin-bottom:10px">当前未检测到飞牛系统传入的授权目录（TRIM_DATA_ACCESSIBLE_PATHS 为空）。若刚在飞牛应用设置中授权了个人文件夹，请在飞牛应用中心<strong>重启一次 AutoSRT</strong>。</div>`
        }
        <div style="display:flex;gap:8px">
          <input type="text" id="set-manual-dir" class="mono" placeholder="也可直接粘贴目录绝对路径，例如 /vol1/1000/Movies" />
          <button type="button" id="btn-set-add-manual" class="btn btn-secondary">添加路径</button>
        </div>
        ${
          watchDirs.length
            ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px">
                ${watchDirs
                  .map(
                    (d) => `<span class="pill pill-blue-soft">${esc(d)} <a href="javascript:void(0)" data-set-remove-dir="${esc(d)}" style="color:inherit;margin-left:4px;text-decoration:none">✕</a></span>`
                  )
                  .join('')}
              </div>`
            : ''
        }
      </div>

      <div class="form-grid">
      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>启用目录实时监听 (watchdog)</strong>
            <div class="small muted">新视频入库后自动防抖检测并加入后台离线生成队列</div>
          </div>
          <input type="checkbox" name="watcher.enabled" ${w.enabled ? 'checked' : ''} />
        </div>
      </div>

      <div class="form-field">
        <label>定时兜底扫描周期（分钟，0 为关闭）</label>
        <input type="number" name="watcher.scan_interval_minutes" min="0" max="1440" value="${w.scan_interval_minutes}" />
      </div>
      <div class="form-field">
        <label>新文件写入稳定防抖（秒）</label>
        <input type="number" name="watcher.stability_seconds" min="1" max="300" value="${w.stability_seconds}" />
        <span class="form-hint">防止 SMB 拷贝或 PT 下载未完成即触发抽音</span>
      </div>

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>仅在夜间空闲时段自动跑后台任务（N100 静音/低负载模式）</strong>
            <div class="small muted">开启后自动扫描的任务仅在指定时间窗运行；手动添加的高优先级任务不受限</div>
          </div>
          <input type="checkbox" name="schedule.idle_only_enabled" ${s.idle_only_enabled ? 'checked' : ''} />
        </div>
      </div>

      <div class="form-field">
        <label>空闲时间窗（开始 ~ 结束，HH:MM）</label>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <input type="text" name="schedule.quiet_hours_start" value="${esc(s.quiet_hours_start)}" placeholder="01:00" />
          <input type="text" name="schedule.quiet_hours_end" value="${esc(s.quiet_hours_end)}" placeholder="07:00" />
        </div>
      </div>
      <div class="form-field">
        <label>Linux 进程 Nice 低优先级 (0~19)</label>
        <input type="number" name="schedule.nice_level" min="0" max="19" value="${s.nice_level}" />
        <span class="form-hint">设为 10~15 可避免后台转写影响飞牛影视 4K 播放或 SMB 传输</span>
      </div>

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>启用国内下载镜像加速（模型与依赖下载）</strong>
            <div class="small muted">优先使用 HF-Mirror 与 GitHub 代理下载模型，失败时自动回退官方源</div>
          </div>
          <input type="checkbox" name="network.use_cn_mirror" ${n.use_cn_mirror ? 'checked' : ''} />
        </div>
      </div>
      <div class="form-field">
        <label>HuggingFace 镜像地址</label>
        <input type="text" name="network.hf_endpoint" value="${esc(n.hf_endpoint)}" />
      </div>
      <div class="form-field">
        <label>HTTP / SOCKS 代理（可选，作用于 LLM 与模型下载）</label>
        <input type="text" name="network.http_proxy" value="${esc(n.http_proxy)}" placeholder="例如 http://192.168.1.2:7890" />
      </div>
      </div>
    </div>
  `;
}

function collectTabPatch(tab, form) {
  const val = (name) => form.querySelector(`[name="${name}"]`)?.value ?? '';
  const num = (name, fallback = 0) => {
    const n = Number(val(name));
    return Number.isFinite(n) ? n : fallback;
  };
  const chk = (name) => Boolean(form.querySelector(`[name="${name}"]`)?.checked);

  if (tab === 'asr') {
    return {
      asr: {
        engine: val('asr.engine'),
        cpu_threads: num('asr.cpu_threads', 4),
        language: val('asr.language'),
        unload_model_after_idle_s: num('asr.unload_model_after_idle_s', 300),
        sensevoice_model: val('asr.sensevoice_model'),
        whisper_model: val('asr.whisper_model'),
        vad_threshold: num('asr.vad_threshold', 0.5),
        vad_max_speech_s: num('asr.vad_max_speech_s', 8.0),
        vad_min_silence_ms: num('asr.vad_min_silence_ms', 350),
        whisper_beam_size: num('asr.whisper_beam_size', 5),
        sensevoice_use_itn: chk('asr.sensevoice_use_itn'),
      },
    };
  }
  if (tab === 'llm') {
    const patch = {
      llm: {
        enabled: chk('llm.enabled'),
        provider: val('llm.provider'),
        base_url: val('llm.base_url').trim(),
        glossary_model: val('llm.glossary_model').trim(),
        translate_model: val('llm.translate_model').trim(),
        target_language: val('llm.target_language').trim() || '简体中文',
        style_preset: val('llm.style_preset'),
        chunk_size: num('llm.chunk_size', 60),
        context_lines: num('llm.context_lines', 5),
        max_concurrency: num('llm.max_concurrency', 4),
        temperature: num('llm.temperature', 0.25),
        request_timeout_s: num('llm.request_timeout_s', 120),
        custom_prompt: val('llm.custom_prompt'),
        disable_thinking: chk('llm.disable_thinking'),
        skip_translation_if_source_is_zh: chk('llm.skip_translation_if_source_is_zh'),
      },
    };
    const keyInput = val('llm.api_key').trim();
    if (keyInput) patch.llm.api_key = keyInput;
    return patch;
  }
  if (tab === 'output') {
    return {
      output: {
        format_mode: val('output.format_mode'),
        zh_suffix: val('output.zh_suffix').trim() || '.zh.srt',
        bilingual_suffix: val('output.bilingual_suffix').trim() || '.zh-en.srt',
        wrap_line_chars: num('output.wrap_line_chars', 22),
        keep_orig_srt: chk('output.keep_orig_srt'),
        use_nfo_metadata: chk('output.use_nfo_metadata'),
      },
      probe: {
        skip_if_external_zh: chk('probe.skip_if_external_zh'),
        skip_if_embedded_zh: chk('probe.skip_if_embedded_zh'),
        ffmpeg_path: val('probe.ffmpeg_path').trim(),
        ffprobe_path: val('probe.ffprobe_path').trim(),
      },
    };
  }
  return {
    watcher: {
      enabled: chk('watcher.enabled'),
      scan_interval_minutes: num('watcher.scan_interval_minutes', 15),
      stability_seconds: num('watcher.stability_seconds', 10),
    },
    schedule: {
      idle_only_enabled: chk('schedule.idle_only_enabled'),
      quiet_hours_start: val('schedule.quiet_hours_start').trim() || '01:00',
      quiet_hours_end: val('schedule.quiet_hours_end').trim() || '07:00',
      nice_level: num('schedule.nice_level', 10),
    },
    network: {
      use_cn_mirror: chk('network.use_cn_mirror'),
      hf_endpoint: val('network.hf_endpoint').trim() || 'https://hf-mirror.com',
      http_proxy: val('network.http_proxy').trim(),
    },
  };
}
