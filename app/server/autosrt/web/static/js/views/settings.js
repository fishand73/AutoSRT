import { esc, store, toast } from '../state.js';

const TABS = [
  { key: 'asr', label: '本地 ASR 引擎' },
  { key: 'llm', label: '两段式 AI 翻译' },
  { key: 'output', label: '字幕输出与跳过规则' },
  { key: 'schedule', label: '监听与性能调度' },
];

const LLM_PRESETS = {
  glm_free: {
    name: '智谱 GLM-4.7-Flash（免费）',
    provider: 'openai_compatible',
    base_url: 'https://open.bigmodel.cn/api/paas/v4',
    glossary_model: 'glm-4.7-flash',
    translate_model: 'glm-4.7-flash',
    max_concurrency: 1,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  glm_flash: {
    name: '智谱 GLM-5.3-Flash',
    provider: 'openai_compatible',
    base_url: 'https://open.bigmodel.cn/api/paas/v4',
    glossary_model: 'glm-5.3-flash',
    translate_model: 'glm-5.3-flash',
    max_concurrency: 4,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  modelscope: {
    name: '魔搭 ModelScope（免费）',
    provider: 'openai_compatible',
    base_url: 'https://api-inference.modelscope.cn/v1',
    glossary_model: 'Qwen/Qwen3.5-27B',
    translate_model: 'Qwen/Qwen3.5-27B',
    max_concurrency: 2,
    request_timeout_s: 150,
    disable_thinking: true,
  },
  doubao_mini: {
    name: '豆包 Seed 2.0 Mini',
    provider: 'openai_compatible',
    base_url: 'https://ark.cn-beijing.volces.com/api/v3',
    glossary_model: 'doubao-seed-2.0-mini',
    translate_model: 'doubao-seed-2.0-mini',
    max_concurrency: 4,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  deepseek: {
    name: 'DeepSeek Flash',
    provider: 'openai_compatible',
    base_url: 'https://api.deepseek.com/v1',
    glossary_model: 'deepseek-flash',
    translate_model: 'deepseek-flash',
    max_concurrency: 4,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  gemini: {
    name: 'Gemini 4 Hydrogen',
    provider: 'gemini',
    base_url: '',
    glossary_model: 'gemini-4-hydrogen',
    translate_model: 'gemini-4-hydrogen',
    max_concurrency: 2,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  gemini_lite: {
    name: 'Gemini 建表 + 3.5 Lite 译',
    provider: 'gemini',
    base_url: '',
    glossary_model: 'gemini-4-hydrogen',
    translate_model: 'gemini-3.5-flash-lite',
    max_concurrency: 3,
    request_timeout_s: 120,
    disable_thinking: true,
  },
  siliconflow: {
    name: '硅基流动（Qwen3.5-4B 免费）',
    provider: 'openai_compatible',
    base_url: 'https://api.siliconflow.cn/v1',
    glossary_model: 'Qwen/Qwen3.5-4B',
    translate_model: 'Qwen/Qwen3.5-4B',
    max_concurrency: 2,
    request_timeout_s: 150,
    disable_thinking: true,
  },
  openrouter: {
    name: 'OpenRouter（免费路由）',
    provider: 'openai_compatible',
    base_url: 'https://openrouter.ai/api/v1',
    glossary_model: 'openrouter/free',
    translate_model: 'openrouter/free',
    max_concurrency: 2,
    request_timeout_s: 150,
    disable_thinking: true,
  },
  ollama: {
    name: '本地 Ollama',
    provider: 'openai_compatible',
    base_url: 'http://127.0.0.1:11434/v1',
    glossary_model: 'qwen2.5:14b',
    translate_model: 'qwen2.5:14b',
    max_concurrency: 1,
    request_timeout_s: 180,
    disable_thinking: true,
  },
  custom: {
    name: '自定义 OpenAI 兼容服务',
    provider: 'openai_compatible',
    base_url: '',
    glossary_model: '',
    translate_model: '',
    max_concurrency: 2,
    request_timeout_s: 120,
    disable_thinking: true,
  },
};

function makeProviderId() {
  return `p_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

function modelFingerprint(item) {
  const keySig = item.api_key ? `new:${item.api_key.slice(0, 6)}:${item.api_key.length}` : item.has_api_key ? 'saved' : 'none';
  return `${item.provider || 'openai_compatible'}|${(item.base_url || '').trim()}|${keySig}`;
}

function canAutoFetchModels(item) {
  if (!item) return false;
  const hasKey = Boolean((item.api_key || '').trim() || item.has_api_key);
  if (item.provider === 'gemini') return hasKey;
  const url = (item.base_url || '').trim();
  if (!url) return false;
  if (hasKey) return true;
  return /127\.0\.0\.1|localhost|192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\./i.test(url);
}

function buildFetchModelsPayload(item) {
  return {
    _label: item.name,
    _fingerprint: modelFingerprint(item),
    provider_id: item.id,
    provider: item.provider,
    api_key: (item.api_key || '').trim() || undefined,
    base_url: (item.base_url || '').trim(),
    request_timeout_s: Number(item.request_timeout_s || 120),
  };
}

function renderModelOptionsHtml(models, filterText, preferredModel) {
  const q = (filterText || '').trim().toLowerCase();
  const filtered = q ? models.filter((m) => m.toLowerCase().includes(q)) : models;
  if (!filtered.length) {
    return '<option value="">无匹配模型，请修改筛选关键词</option>';
  }
  const selectedVal = filtered.includes(preferredModel) ? preferredModel : filtered[0];
  return filtered
    .map((m) => `<option value="${esc(m)}" ${m === selectedVal ? 'selected' : ''}>${esc(m)}</option>`)
    .join('');
}

function renderModelPickerInner(p) {
  const mState = store.providerModels?.[p.id] || { loading: false, models: [], error: '', filter: '' };
  const models = Array.isArray(mState.models) ? mState.models : [];
  const filterText = mState.filter || '';
  const preferred = p.translate_model || p.glossary_model || '';

  let statusHtml = '支持自动拉取上游可用模型列表（OpenAI 兼容 / 中转站 / Ollama / Gemini）';
  if (mState.loading) {
    statusHtml = '正在从上游接口拉取可用模型列表...';
  } else if (mState.error) {
    statusHtml = `<span style="color:var(--danger)">拉取失败：${esc(mState.error)}</span>`;
  } else if (models.length > 0) {
    statusHtml = `已拉取 <strong>${models.length}</strong> 个可用模型（可在下方筛选并一键填入，或直接在模型框联想输入）`;
  }

  return `
    <div class="model-picker-head">
      <div class="small muted" style="min-width:0;flex:1">${statusHtml}</div>
      <button type="button" class="btn btn-sm btn-secondary" data-p-fetch-models="${esc(p.id)}" ${mState.loading ? 'disabled' : ''}>
        ${mState.loading ? '拉取中...' : models.length ? '刷新模型列表' : '拉取模型列表'}
      </button>
    </div>
    ${
      models.length > 0
        ? `
          <div class="model-picker-controls">
            <input type="search" class="model-filter-input" data-p-model-filter="${esc(p.id)}" value="${esc(filterText)}" placeholder="筛选模型（如 gpt / qwen / glm / doubao / deepseek）" />
            <select class="model-select-input" data-p-model-select="${esc(p.id)}">
              ${renderModelOptionsHtml(models, filterText, preferred)}
            </select>
            <div class="model-picker-btns">
              <button type="button" class="btn btn-sm btn-primary" data-p-apply-model="${esc(p.id)}:both">填入全部</button>
              <button type="button" class="btn btn-sm btn-secondary" data-p-apply-model="${esc(p.id)}:pass1">仅 Pass 1</button>
              <button type="button" class="btn btn-sm btn-secondary" data-p-apply-model="${esc(p.id)}:pass2">仅 Pass 2</button>
            </div>
          </div>
        `
        : ''
    }
  `;
}

function bindModelPickerEvents(box, container, actions) {
  if (!box) return;
  const draft = store.llmDraft;
  const pid = box.dataset.modelPickerId;
  if (!draft || !pid) return;

  box.querySelector('[data-p-fetch-models]')?.addEventListener('click', () => {
    syncOpenProviderEditor(container);
    const item = draft.providers.find((p) => p.id === pid);
    if (!item) return;
    actions.fetchLlmModels(pid, buildFetchModelsPayload(item), { silent: false });
  });

  const filterEl = box.querySelector('[data-p-model-filter]');
  const selectEl = box.querySelector('[data-p-model-select]');
  filterEl?.addEventListener('input', (e) => {
    const q = e.target.value || '';
    const mState = store.providerModels[pid];
    if (!mState) return;
    mState.filter = q;
    const item = draft.providers.find((p) => p.id === pid);
    if (selectEl) {
      selectEl.innerHTML = renderModelOptionsHtml(
        mState.models || [],
        q,
        item?.translate_model || item?.glossary_model || ''
      );
    }
  });

  box.querySelectorAll('[data-p-apply-model]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      const [targetPid, scope] = btn.dataset.pApplyModel.split(':');
      const chosen = box.querySelector(`[data-p-model-select="${targetPid}"]`)?.value?.trim();
      if (!chosen) {
        toast('请先在下拉框中选择一个模型', 'warn');
        return;
      }
      const item = draft.providers.find((p) => p.id === targetPid);
      if (!item) return;
      const editor = container.querySelector(`.provider-editor[data-editor-id="${targetPid}"]`);
      if (scope === 'both' || scope === 'pass1') {
        item.glossary_model = chosen;
        const p1Input = editor?.querySelector('[data-pfield="glossary_model"]');
        if (p1Input) p1Input.value = chosen;
      }
      if (scope === 'both' || scope === 'pass2') {
        item.translate_model = chosen;
        const p2Input = editor?.querySelector('[data-pfield="translate_model"]');
        if (p2Input) p2Input.value = chosen;
      }
      draft.dirty = true;
      const scopeText = scope === 'both' ? 'Pass 1 与 Pass 2' : scope === 'pass1' ? 'Pass 1 建表模型' : 'Pass 2 翻译模型';
      toast(`已将「${chosen}」填入 ${scopeText}，记得点击保存`, 'info');
    });
  });
}

let _lastSettingsActions = null;

export function syncProviderModelPicker(container, pid) {
  if (!container || !pid) return;
  const draft = store.llmDraft;
  const item = draft?.providers?.find((p) => p.id === pid);
  if (!item) return;
  const box = container.querySelector(`.model-picker-box[data-model-picker-id="${pid}"]`);
  if (box) {
    box.innerHTML = renderModelPickerInner(item);
    if (_lastSettingsActions) {
      bindModelPickerEvents(box, container, _lastSettingsActions);
    }
  }
  const dl = container.querySelector(`#dl-models-${pid}`);
  const models = store.providerModels?.[pid]?.models || [];
  if (dl) {
    dl.innerHTML = models.map((m) => `<option value="${esc(m)}"></option>`).join('');
  }
}

function ensureLlmDraft(cfg) {
  if (store.llmDraft && Array.isArray(store.llmDraft.providers)) {
    return store.llmDraft;
  }
  const l = cfg.llm || {};
  const list = (l.providers || []).map((p, idx) => ({
    id: p.id || makeProviderId(),
    name: p.name || '默认模型服务',
    enabled: p.enabled !== false,
    provider: p.provider || 'openai_compatible',
    base_url: p.base_url || '',
    api_key: '',
    has_api_key: Boolean(p.has_api_key),
    api_key_masked: p.api_key_masked || '',
    clear_api_key: false,
    glossary_model: p.glossary_model || '',
    translate_model: p.translate_model || '',
    max_concurrency: Number(p.max_concurrency || 2),
    request_timeout_s: Number(p.request_timeout_s || 120),
    disable_thinking: p.disable_thinking !== false,
    priority: Number(p.priority || (idx + 1) * 10),
  }));
  store.llmDraft = {
    providers: list,
    active_provider_id: l.active_provider_id || list[0]?.id || '',
    pass1_provider_id: l.pass1_provider_id || '',
    fallback_enabled: l.fallback_enabled !== false,
    dirty: false,
  };
  return store.llmDraft;
}

function syncOpenProviderEditor(container) {
  if (!store.llmDraft) return;
  const fbEl = container.querySelector('[name="llm.fallback_enabled"]');
  if (fbEl) store.llmDraft.fallback_enabled = Boolean(fbEl.checked);
  const p1El = container.querySelector('[name="llm.pass1_provider_id"]');
  if (p1El) store.llmDraft.pass1_provider_id = p1El.value || '';

  const editor = container.querySelector('.provider-editor[data-editor-id]');
  if (!editor) return;
  const pid = editor.dataset.editorId;
  const item = store.llmDraft.providers.find((p) => p.id === pid);
  if (!item) return;

  const q = (field) => editor.querySelector(`[data-pfield="${field}"]`);
  const nameVal = q('name')?.value?.trim();
  if (nameVal !== undefined) item.name = nameVal || item.name;
  if (q('provider')) item.provider = q('provider').value;
  if (q('base_url')) item.base_url = q('base_url').value.trim();
  if (q('glossary_model')) item.glossary_model = q('glossary_model').value.trim();
  if (q('translate_model')) item.translate_model = q('translate_model').value.trim();
  if (q('max_concurrency')) {
    const n = Number(q('max_concurrency').value);
    if (Number.isFinite(n) && n >= 1) item.max_concurrency = Math.min(16, Math.round(n));
  }
  if (q('request_timeout_s')) {
    const t = Number(q('request_timeout_s').value);
    if (Number.isFinite(t) && t >= 15) item.request_timeout_s = Math.min(600, Math.round(t));
  }
  if (q('disable_thinking')) item.disable_thinking = Boolean(q('disable_thinking').checked);
  if (q('enabled')) item.enabled = Boolean(q('enabled').checked);
  const keyInput = q('api_key')?.value?.trim();
  if (keyInput) {
    item.api_key = keyInput;
    item.clear_api_key = false;
  }
}

export function renderSettings(container, actions) {
  _lastSettingsActions = actions;
  const cfg = store.settings;
  if (!cfg) {
    container.innerHTML = '<div class="empty-state">正在加载配置...</div>';
    return;
  }

  const tab = store.settingsTab || 'asr';
  const draft = tab === 'llm' ? ensureLlmDraft(cfg) : null;

  container.innerHTML = `
    <div class="card">
      <div class="subtabs">
        ${TABS.map(
          (t) => `<button class="subtab ${tab === t.key ? 'active' : ''}" data-stab="${t.key}">${t.label}</button>`
        ).join('')}
      </div>

      <form id="settings-form" class="stack">
        ${tab === 'asr' ? renderAsrTab(cfg) : ''}
        ${tab === 'llm' ? renderLlmTab(cfg, draft) : ''}
        ${tab === 'output' ? renderOutputTab(cfg) : ''}
        ${tab === 'schedule' ? renderScheduleTab(cfg) : ''}

        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:12px;border-top:1px solid var(--border-subtle)">
          <div class="small muted">
            ${tab === 'llm' && draft?.dirty ? '<span class="pill pill-amber">Provider 列表有未保存修改，请点击右侧保存</span>' : ''}
          </div>
          <div style="display:flex;align-items:center;gap:10px;margin-left:auto">
            ${tab === 'llm' ? '<button type="button" id="btn-test-llm" class="btn btn-secondary">测试主用 Provider</button>' : ''}
            <button type="submit" class="btn btn-primary">保存当前配置</button>
          </div>
        </div>
      </form>
    </div>
  `;

  container.querySelectorAll('[data-stab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (tab === 'llm') syncOpenProviderEditor(container);
      store.settingsTab = btn.dataset.stab;
      renderSettings(container, actions);
    });
  });

  // Add new provider from preset buttons in LLM tab
  container.querySelectorAll('[data-add-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      const preset = LLM_PRESETS[btn.dataset.addPreset];
      if (!preset || !draft) return;
      const pid = makeProviderId();
      const nextPrio = (draft.providers.length + 1) * 10;
      draft.providers.push({
        id: pid,
        name: preset.name,
        enabled: true,
        provider: preset.provider,
        base_url: preset.base_url,
        api_key: '',
        has_api_key: false,
        api_key_masked: '',
        clear_api_key: false,
        glossary_model: preset.glossary_model,
        translate_model: preset.translate_model,
        max_concurrency: preset.max_concurrency,
        request_timeout_s: preset.request_timeout_s,
        disable_thinking: preset.disable_thinking !== false,
        priority: nextPrio,
      });
      if (!draft.active_provider_id) {
        draft.active_provider_id = pid;
      }
      draft.dirty = true;
      store.editingProviderId = pid;
      renderSettings(container, actions);
      const addedItem = draft.providers.find((p) => p.id === pid);
      if (addedItem && canAutoFetchModels(addedItem)) {
        actions.fetchLlmModels(pid, buildFetchModelsPayload(addedItem), { silent: true });
      }
      toast(`已添加「${preset.name}」，请填写 API Key 后点击保存`, 'info');
    });
  });

  // Per-provider card actions
  container.querySelectorAll('[data-p-edit]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      const pid = btn.dataset.pEdit;
      const nextEditing = store.editingProviderId === pid ? null : pid;
      store.editingProviderId = nextEditing;
      renderSettings(container, actions);
      if (nextEditing && draft) {
        const item = draft.providers.find((p) => p.id === nextEditing);
        const mState = store.providerModels?.[nextEditing];
        const fp = item ? modelFingerprint(item) : '';
        if (
          item &&
          canAutoFetchModels(item) &&
          !mState?.loading &&
          (!mState?.models?.length || mState.fingerprint !== fp)
        ) {
          actions.fetchLlmModels(nextEditing, buildFetchModelsPayload(item), { silent: true });
        }
      }
    });
  });

  container.querySelectorAll('[data-p-active]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (!draft) return;
      draft.active_provider_id = btn.dataset.pActive;
      const item = draft.providers.find((p) => p.id === draft.active_provider_id);
      if (item) item.enabled = true;
      draft.dirty = true;
      renderSettings(container, actions);
      toast(`已将「${item?.name || ''}」设为主用 Provider，记得点击保存`, 'info');
    });
  });

  container.querySelectorAll('[data-p-move]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (!draft) return;
      const [pid, dir] = btn.dataset.pMove.split(':');
      const idx = draft.providers.findIndex((p) => p.id === pid);
      if (idx === -1) return;
      const swapIdx = dir === 'up' ? idx - 1 : idx + 1;
      if (swapIdx < 0 || swapIdx >= draft.providers.length) return;
      const tmp = draft.providers[idx];
      draft.providers[idx] = draft.providers[swapIdx];
      draft.providers[swapIdx] = tmp;
      draft.providers.forEach((p, i) => {
        p.priority = (i + 1) * 10;
      });
      draft.dirty = true;
      renderSettings(container, actions);
    });
  });

  container.querySelectorAll('[data-p-delete]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (!draft) return;
      if (draft.providers.length <= 1) {
        toast('至少保留一个 LLM Provider，您可以直接编辑它或停用翻译', 'warn');
        return;
      }
      const pid = btn.dataset.pDelete;
      draft.providers = draft.providers.filter((p) => p.id !== pid);
      if (draft.active_provider_id === pid) {
        draft.active_provider_id = draft.providers[0]?.id || '';
      }
      if (draft.pass1_provider_id === pid) {
        draft.pass1_provider_id = '';
      }
      if (store.editingProviderId === pid) {
        store.editingProviderId = null;
      }
      draft.providers.forEach((p, i) => {
        p.priority = (i + 1) * 10;
      });
      draft.dirty = true;
      renderSettings(container, actions);
    });
  });

  container.querySelectorAll('[data-p-test]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (!draft) return;
      const pid = btn.dataset.pTest;
      const item = draft.providers.find((p) => p.id === pid);
      if (!item) return;
      actions.testLlm({
        _label: item.name,
        provider_id: item.id,
        provider: item.provider,
        api_key: item.api_key || undefined,
        base_url: item.base_url,
        translate_model: item.translate_model || item.glossary_model,
        request_timeout_s: Number(item.request_timeout_s || 120),
        disable_thinking: Boolean(item.disable_thinking),
      });
    });
  });

  container.querySelectorAll('[data-p-thinking]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (!draft) return;
      const pid = btn.dataset.pThinking;
      const item = draft.providers.find((p) => p.id === pid);
      if (!item) return;
      item.disable_thinking = !(item.disable_thinking !== false);
      draft.dirty = true;
      renderSettings(container, actions);
      toast(
        `已将「${item.name}」设为「${item.disable_thinking ? '关闭思考（极速省钱）' : '允许深度思考'}」，记得点击保存`,
        'info'
      );
    });
  });

  container.querySelectorAll('[data-p-done]').forEach((btn) => {
    btn.addEventListener('click', () => {
      syncOpenProviderEditor(container);
      if (draft) draft.dirty = true;
      store.editingProviderId = null;
      renderSettings(container, actions);
    });
  });

  container.querySelectorAll('[data-pfield]').forEach((el) => {
    el.addEventListener('input', () => {
      syncOpenProviderEditor(container);
      if (draft) draft.dirty = true;
    });
    el.addEventListener('change', () => {
      syncOpenProviderEditor(container);
      if (draft) draft.dirty = true;
      const field = el.dataset.pfield;
      if ((field === 'api_key' || field === 'base_url' || field === 'provider') && draft) {
        const editor = el.closest('.provider-editor[data-editor-id]');
        const pid = editor?.dataset?.editorId;
        const item = draft.providers.find((p) => p.id === pid);
        const mState = store.providerModels?.[pid];
        const fp = item ? modelFingerprint(item) : '';
        if (item && canAutoFetchModels(item) && !mState?.loading && mState?.fingerprint !== fp) {
          actions.fetchLlmModels(pid, buildFetchModelsPayload(item), { silent: true });
        }
      }
    });
  });

  container.querySelectorAll('.model-picker-box[data-model-picker-id]').forEach((box) => {
    bindModelPickerEvents(box, container, actions);
  });

  container.querySelector('#btn-test-llm')?.addEventListener('click', () => {
    syncOpenProviderEditor(container);
    if (!draft) return;
    const active = draft.providers.find((p) => p.id === draft.active_provider_id) || draft.providers[0];
    if (!active) {
      toast('请先添加一个 LLM Provider', 'warn');
      return;
    }
    actions.testLlm({
      _label: active.name,
      provider_id: active.id,
      provider: active.provider,
      api_key: active.api_key || undefined,
      base_url: active.base_url,
      translate_model: active.translate_model || active.glossary_model,
      request_timeout_s: Number(active.request_timeout_s || 120),
      disable_thinking: Boolean(active.disable_thinking),
    });
  });

  container.querySelector('#settings-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    if (tab === 'llm') syncOpenProviderEditor(container);
    const patch = collectTabPatch(tab, e.currentTarget, draft);
    actions.saveSettings(patch);
  });

  // Quick VAD sensitivity preset buttons inside ASR tab
  container.querySelectorAll('[data-vad-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [th, minSpeech, enh] = btn.dataset.vadPreset.split(':');
      const form = container.querySelector('#settings-form');
      if (form.querySelector('[name="asr.vad_threshold"]')) form.querySelector('[name="asr.vad_threshold"]').value = th;
      if (form.querySelector('[name="asr.vad_min_speech_ms"]')) form.querySelector('[name="asr.vad_min_speech_ms"]').value = minSpeech;
      if (form.querySelector('[name="asr.audio_enhance"]')) form.querySelector('[name="asr.audio_enhance"]').checked = enh === '1';
      toast(`已填入「${btn.textContent.trim()}」参数，点击保存生效`, 'info');
    });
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

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>轻声台词人声动态增强（ffmpeg dynaudnorm · 强烈推荐）</strong>
            <div class="small muted">抽音时自动滤除 80Hz 以下低频嗡嗡底噪并动态提亮轻声/耳语台词（最多 +20dB 防削波），大幅减少轻声漏句，几乎不增加抽音耗时</div>
          </div>
          <input type="checkbox" name="asr.audio_enhance" ${a.audio_enhance !== false ? 'checked' : ''} />
        </div>
      </div>

      <div class="form-field full">
        <div class="preset-bar">
          <span class="small muted" style="font-weight:600">VAD 灵敏度快捷预设：</span>
          <button type="button" class="btn btn-sm btn-secondary" data-vad-preset="0.28:120:1">轻声/耳语高敏（阈值 0.28 + 动态增强）</button>
          <button type="button" class="btn btn-sm btn-secondary" data-vad-preset="0.35:150:1">默认均衡（阈值 0.35 + 动态增强）</button>
          <button type="button" class="btn btn-sm btn-secondary" data-vad-preset="0.55:220:1">强 BGM 抗噪（阈值 0.55）</button>
        </div>
      </div>

      <div class="form-field">
        <label>Silero-VAD 语音检测阈值 (0.1 ~ 0.95)</label>
        <input type="number" step="0.05" name="asr.vad_threshold" min="0.1" max="0.95" value="${a.vad_threshold}" />
        <span class="form-hint">数值越低越容易捕获轻声台词（默认 0.35；耳语多可设 0.25~0.30；强 BGM 可设 0.55）</span>
      </div>
      <div class="form-field">
        <label>最短有效语音时长 (ms)</label>
        <input type="number" name="asr.vad_min_speech_ms" min="50" max="2000" value="${a.vad_min_speech_ms ?? 150}" />
        <span class="form-hint">默认 150ms，过大会漏掉短促单字/轻声应答</span>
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

      <div class="form-field full">
        <div class="switch-row">
          <div>
            <strong>启用本地声纹说话人分离（3D-Speaker CAM++ · 可选）</strong>
            <div class="small muted">识别不同说话人并标记 [S1]/[S2]，帮助 AI 翻译更准确把握多人对话的人称、性别语气与问答衔接；需先在「引擎与模型」下载 3D-Speaker CAM++ 模型（~27MB），未下载时自动跳过</div>
          </div>
          <input type="checkbox" name="asr.diarization_enabled" ${a.diarization_enabled ? 'checked' : ''} />
        </div>
      </div>
      <div class="form-field">
        <label>最大说话人数上限 (2 ~ 12)</label>
        <input type="number" name="asr.diarization_max_speakers" min="2" max="12" value="${a.diarization_max_speakers ?? 6}" />
        <span class="form-hint">常规双人/多人影视剧设 4~6；播客或群像剧可调高至 8~10</span>
      </div>
      <div class="form-field">
        <label>声纹聚类相似度阈值 (0.25 ~ 0.85)</label>
        <input type="number" step="0.02" name="asr.diarization_threshold" min="0.25" max="0.85" value="${a.diarization_threshold ?? 0.52}" />
        <span class="form-hint">默认 0.52；数值越高分人越细，若同一人被误拆成多人可调低至 0.45</span>
      </div>
    </div>
  `;
}

function renderLlmTab(cfg, draft) {
  const l = cfg.llm;
  const providers = draft?.providers || [];
  const activeId = draft?.active_provider_id || providers[0]?.id || '';
  const pass1Id = draft?.pass1_provider_id || '';
  const editingId = store.editingProviderId;

  return `
    <div class="stack">
      <div class="switch-row">
        <div>
          <strong>启用两段式 AI 大模型翻译</strong>
          <div class="small muted">Pass 1 全局提取剧情梗概与角色/专有名词表 → Pass 2 带表+前 5 句上下文分块并发输出 JSON</div>
        </div>
        <input type="checkbox" name="llm.enabled" ${l.enabled ? 'checked' : ''} />
      </div>

      <div class="preset-bar">
        <span class="small muted" style="font-weight:600">＋ 添加 Provider 预设：</span>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="glm_free">+ 智谱 GLM-4.7-Flash（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="modelscope">+ 魔搭 ModelScope（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="doubao_mini">+ 豆包 Seed 2.0 Mini</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="deepseek">+ DeepSeek Flash</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="glm_flash">+ 智谱 GLM-5.3-Flash</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="gemini">+ Gemini 4 Hydrogen</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="gemini_lite">+ Gemini + 3.5 Lite</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="siliconflow">+ 硅基流动（免费）</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="openrouter">+ OpenRouter</button>
        <button type="button" class="btn btn-sm btn-secondary" data-add-preset="ollama">+ 本地 Ollama</button>
        <button type="button" class="btn btn-sm btn-ghost" data-add-preset="custom">+ 自定义</button>
      </div>

      <div class="provider-list">
        ${providers
          .map((p, idx) => {
            const isActive = p.id === activeId;
            const isPass1 = p.id === pass1Id;
            const isEditing = p.id === editingId;
            const hasKey = Boolean(p.api_key || p.has_api_key);
            const isLocalKeyless = p.provider === 'openai_compatible' && !hasKey && Boolean(p.base_url);
            const protoLabel = p.provider === 'gemini' ? 'Gemini API' : 'OpenAI 兼容';
            const modelSummary =
              p.glossary_model && p.translate_model && p.glossary_model !== p.translate_model
                ? `建表: ${p.glossary_model} · 翻译: ${p.translate_model}`
                : p.translate_model || p.glossary_model || '未填模型';

            return `
              <div class="provider-card ${isActive ? 'is-active' : ''} ${!p.enabled ? 'is-disabled' : ''}">
                <div class="provider-card-head">
                  <div class="provider-info">
                    <div class="provider-title-row">
                      <span class="provider-rank">#${idx + 1}</span>
                      <strong>${esc(p.name)}</strong>
                      ${isActive ? '<span class="pill pill-blue-soft">主用</span>' : '<span class="pill pill-gray">备用</span>'}
                      ${isPass1 ? '<span class="pill pill-blue-soft">Pass 1 专用</span>' : ''}
                      ${!p.enabled ? '<span class="pill pill-amber">已停用</span>' : ''}
                      ${
                        hasKey
                          ? `<span class="pill pill-green">${p.api_key ? '新 Key 待保存' : `Key 已保存 ${esc(p.api_key_masked)}`}</span>`
                          : isLocalKeyless
                            ? '<span class="pill pill-gray">免 Key 本地/网关</span>'
                            : '<span class="pill pill-amber">未填 Key</span>'
                      }
                    </div>
                    <div class="small muted" style="margin-top:4px">
                      ${esc(protoLabel)} · ${esc(modelSummary)} · 并发 ${p.max_concurrency} · 超时 ${p.request_timeout_s}s · ${p.disable_thinking !== false ? '关思考' : '允思考'}${p.base_url ? ` · ${esc(p.base_url)}` : ''}
                    </div>
                  </div>
                  <div class="provider-actions">
                    ${
                      isActive
                        ? '<button type="button" class="btn btn-sm btn-primary" disabled>当前主用</button>'
                        : `<button type="button" class="btn btn-sm btn-secondary" data-p-active="${esc(p.id)}">设为主用</button>`
                    }
                    <button type="button" class="btn btn-sm btn-ghost" data-p-thinking="${esc(p.id)}" title="点击切换该 Provider 是否关闭深度思考 (disable_thinking)">${p.disable_thinking !== false ? '关思考' : '允思考'}</button>
                    <button type="button" class="btn btn-sm btn-secondary" data-p-test="${esc(p.id)}">测试</button>
                    <button type="button" class="btn btn-sm btn-ghost" data-p-edit="${esc(p.id)}">${isEditing ? '收起' : '编辑'}</button>
                    <button type="button" class="btn btn-sm btn-ghost" data-p-move="${esc(p.id)}:up" ${idx === 0 ? 'disabled' : ''} title="提高备用优先级">↑</button>
                    <button type="button" class="btn btn-sm btn-ghost" data-p-move="${esc(p.id)}:down" ${idx === providers.length - 1 ? 'disabled' : ''} title="降低备用优先级">↓</button>
                    <button type="button" class="btn btn-sm btn-ghost" data-p-delete="${esc(p.id)}" ${providers.length <= 1 ? 'disabled' : ''}>删除</button>
                  </div>
                </div>

                ${
                  isEditing
                    ? `
                      <div class="provider-editor" data-editor-id="${esc(p.id)}">
                        <div class="form-grid">
                          <div class="form-field">
                            <label>Provider 名称（便于在日志和列表识别）</label>
                            <input type="text" data-pfield="name" value="${esc(p.name)}" placeholder="例如 智谱免费 / 魔搭备用 / DeepSeek" />
                          </div>
                          <div class="form-field">
                            <label>接口协议类型</label>
                            <select data-pfield="provider">
                              <option value="openai_compatible" ${p.provider === 'openai_compatible' ? 'selected' : ''}>OpenAI 兼容协议 (智谱 / 魔搭 / DeepSeek / 硅基流动 / Ollama)</option>
                              <option value="gemini" ${p.provider === 'gemini' ? 'selected' : ''}>Google Gemini (官方 google-genai Interactions API)</option>
                            </select>
                          </div>
                          <div class="form-field">
                            <label>API Base URL（Gemini 官方留空）</label>
                            <input type="text" data-pfield="base_url" value="${esc(p.base_url)}" placeholder="例如 https://open.bigmodel.cn/api/paas/v4" />
                          </div>
                          <div class="form-field">
                            <label>API Key</label>
                            <input type="password" data-pfield="api_key" value="${esc(p.api_key)}" placeholder="${p.has_api_key ? '留空保持当前已保存的 Key 不变，输入新值即覆盖' : '粘贴此 Provider 的 API Key（本地 Ollama 可留空）'}" autocomplete="new-password" />
                          </div>
                          <div class="form-field full">
                            <div class="model-picker-box" data-model-picker-id="${esc(p.id)}">
                              ${renderModelPickerInner(p)}
                            </div>
                            <datalist id="dl-models-${esc(p.id)}">
                              ${(store.providerModels?.[p.id]?.models || []).map((m) => `<option value="${esc(m)}"></option>`).join('')}
                            </datalist>
                          </div>
                          <div class="form-field">
                            <label>Pass 1 全局建表模型</label>
                            <input type="text" data-pfield="glossary_model" list="dl-models-${esc(p.id)}" value="${esc(p.glossary_model)}" placeholder="例如 glm-4.7-flash / Qwen/Qwen3.5-27B" />
                          </div>
                          <div class="form-field">
                            <label>Pass 2 分块翻译模型</label>
                            <input type="text" data-pfield="translate_model" list="dl-models-${esc(p.id)}" value="${esc(p.translate_model)}" placeholder="可与 Pass 1 相同，或换用更轻快的模型" />
                          </div>
                          <div class="form-field">
                            <label>此源并发数（Pass 2）</label>
                            <input type="number" data-pfield="max_concurrency" min="1" max="16" value="${p.max_concurrency}" />
                            <span class="form-hint">智谱免费 glm-4.7-flash 设 1；魔搭/Gemini 免费设 1~2；付费可设 4~8</span>
                          </div>
                          <div class="form-field">
                            <label>单次请求超时（秒）</label>
                            <input type="number" data-pfield="request_timeout_s" min="15" max="600" value="${p.request_timeout_s}" />
                          </div>
                          <div class="form-field full">
                            <div class="switch-row">
                              <div>
                                <strong>启用此 Provider</strong>
                                <div class="small muted">关闭后不参与主用或故障转移，但保留配置和 Key</div>
                              </div>
                              <input type="checkbox" data-pfield="enabled" ${p.enabled ? 'checked' : ''} />
                            </div>
                          </div>
                          <div class="form-field full">
                            <div class="switch-row">
                              <div>
                                <strong>关闭深度思考模式（disable_thinking，强烈推荐）</strong>
                                <div class="small muted">勾选后自动向智谱 GLM / 火山豆包 Doubao / 魔搭与硅基 Qwen3/3.5 传入关闭思考参数，大幅提速省费并防超时；取消勾选则允许按模型默认思考模式运行</div>
                              </div>
                              <input type="checkbox" data-pfield="disable_thinking" ${p.disable_thinking !== false ? 'checked' : ''} />
                            </div>
                          </div>
                        </div>
                        <div style="display:flex;justify-content:flex-end;gap:8px;flex-wrap:wrap;margin-top:10px">
                          ${
                            !isActive
                              ? `<button type="button" class="btn btn-sm btn-secondary" data-p-active="${esc(p.id)}">设为主用</button>`
                              : ''
                          }
                          <button type="button" class="btn btn-sm btn-secondary" data-p-test="${esc(p.id)}">测试此 Provider</button>
                          <button type="button" class="btn btn-sm btn-primary" data-p-done="${esc(p.id)}">完成编辑</button>
                        </div>
                      </div>
                    `
                    : ''
                }
              </div>
            `;
          })
          .join('')}
      </div>

      <div class="form-grid" style="padding-top:6px;border-top:1px solid var(--border-subtle)">
        <div class="form-field full">
          <div class="switch-row">
            <div>
              <strong>开启多源自动故障转移（Auto-Failover）</strong>
              <div class="small muted">主用 Provider 遇 429/1302 限流、1301 内容拦截、余额不足或超时时，按列表顺序自动无缝切换至下一个启用的备用 Provider 续翻</div>
            </div>
            <input type="checkbox" name="llm.fallback_enabled" ${draft?.fallback_enabled !== false ? 'checked' : ''} />
          </div>
        </div>

        <div class="form-field">
          <label>Pass 1 全局建表专用 Provider（可选）</label>
          <select name="llm.pass1_provider_id">
            <option value="" ${!pass1Id ? 'selected' : ''}>跟随主用 Provider</option>
            ${providers
              .map(
                (p) =>
                  `<option value="${esc(p.id)}" ${pass1Id === p.id ? 'selected' : ''}>${esc(p.name)} (${esc(p.glossary_model || p.translate_model)})</option>`
              )
              .join('')}
          </select>
          <span class="form-hint">可指定长上下文强模型（如 Gemini / 魔搭 27B）专做全片建表，主用模型跑分块翻译</span>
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
          <label>温度 (Temperature)</label>
          <input type="number" step="0.05" name="llm.temperature" min="0" max="1.5" value="${l.temperature}" />
        </div>

        <div class="form-field">
          <label>分块大小（每块句数，建议 50~80）</label>
          <input type="number" name="llm.chunk_size" min="20" max="120" value="${l.chunk_size}" />
        </div>
        <div class="form-field">
          <label>历史上下文句数（默认前 5 句）</label>
          <input type="number" name="llm.context_lines" min="0" max="15" value="${l.context_lines}" />
        </div>

        <div class="form-field full">
          <label>自定义附加翻译要求（可选）</label>
          <textarea name="llm.custom_prompt" placeholder="例如：脏话适度口语化；保留英文专业缩写如 API、GPU；不使用网络烂梗...">${esc(l.custom_prompt)}</textarea>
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
      <div class="form-field">
        <label>字幕说话人显示方式（开启声纹分离时生效）</label>
        <select name="output.speaker_display">
          <option value="none" ${(o.speaker_display || 'none') === 'none' ? 'selected' : ''}>不显示标签（推荐 · 仅辅助 AI 翻译人称与语气）</option>
          <option value="dash" ${o.speaker_display === 'dash' ? 'selected' : ''}>换人时行首加 “- ”（电影 / Netflix 对白风格）</option>
          <option value="label" ${o.speaker_display === 'label' ? 'selected' : ''}>行首显示 [角色名] 或 [S1]（访谈 / 播客 / 会议）</option>
        </select>
        <span class="form-hint">无论选择哪项，原文字幕 .orig.srt 均会保留 [S1]/[S2] 便于后续仅重译复用</span>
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
        <label>本地 ASR 并发任务数（N100 强烈建议 1）</label>
        <input type="number" name="schedule.asr_concurrency" min="1" max="2" value="${s.asr_concurrency ?? 1}" />
        <span class="form-hint">ASR 占用 ~1GB 内存与多核 CPU，识别完自动释放通道供下一部视频使用</span>
      </div>
      <div class="form-field">
        <label>云端 AI 翻译并行任务数（默认 2）</label>
        <input type="number" name="schedule.llm_task_concurrency" min="1" max="6" value="${s.llm_task_concurrency ?? 2}" />
        <span class="form-hint">几乎不占 NAS CPU！可与下一部视频的本地 ASR 重叠执行，多片共享各 Provider 并发上限防 429</span>
      </div>
      <div class="form-field">
        <label>ffmpeg 预抽音并发数（默认 1）</label>
        <input type="number" name="schedule.extract_concurrency" min="1" max="2" value="${s.extract_concurrency ?? 1}" />
        <span class="form-hint">可在当前视频 ASR 识别期间提前抽取下一部视频音频，无缝衔接零空转</span>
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

function collectTabPatch(tab, form, draft) {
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
        vad_threshold: num('asr.vad_threshold', 0.35),
        vad_max_speech_s: num('asr.vad_max_speech_s', 8.0),
        vad_min_silence_ms: num('asr.vad_min_silence_ms', 350),
        vad_min_speech_ms: num('asr.vad_min_speech_ms', 150),
        whisper_beam_size: num('asr.whisper_beam_size', 5),
        sensevoice_use_itn: chk('asr.sensevoice_use_itn'),
        audio_enhance: chk('asr.audio_enhance'),
        diarization_enabled: chk('asr.diarization_enabled'),
        diarization_max_speakers: num('asr.diarization_max_speakers', 6),
        diarization_threshold: num('asr.diarization_threshold', 0.52),
      },
    };
  }
  if (tab === 'llm') {
    const serializedProviders = (draft?.providers || []).map((p, idx) => ({
      id: p.id,
      name: (p.name || '').trim() || '模型服务',
      enabled: Boolean(p.enabled),
      provider: p.provider || 'openai_compatible',
      base_url: (p.base_url || '').trim(),
      api_key: (p.api_key || '').trim(),
      clear_api_key: Boolean(p.clear_api_key),
      glossary_model: (p.glossary_model || '').trim(),
      translate_model: (p.translate_model || '').trim(),
      max_concurrency: Math.max(1, Math.min(16, Number(p.max_concurrency || 2))),
      request_timeout_s: Math.max(15, Math.min(600, Number(p.request_timeout_s || 120))),
      disable_thinking: p.disable_thinking !== false,
      priority: (idx + 1) * 10,
    }));
    return {
      llm: {
        enabled: chk('llm.enabled'),
        providers: serializedProviders,
        active_provider_id: draft?.active_provider_id || serializedProviders[0]?.id || '',
        pass1_provider_id: val('llm.pass1_provider_id') || '',
        fallback_enabled: chk('llm.fallback_enabled'),
        target_language: val('llm.target_language').trim() || '简体中文',
        style_preset: val('llm.style_preset'),
        chunk_size: num('llm.chunk_size', 60),
        context_lines: num('llm.context_lines', 5),
        temperature: num('llm.temperature', 0.25),
        custom_prompt: val('llm.custom_prompt'),
        skip_translation_if_source_is_zh: chk('llm.skip_translation_if_source_is_zh'),
      },
    };
  }
  if (tab === 'output') {
    return {
      output: {
        format_mode: val('output.format_mode'),
        zh_suffix: val('output.zh_suffix').trim() || '.zh.srt',
        bilingual_suffix: val('output.bilingual_suffix').trim() || '.zh-en.srt',
        wrap_line_chars: num('output.wrap_line_chars', 22),
        speaker_display: val('output.speaker_display') || 'none',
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
      extract_concurrency: num('schedule.extract_concurrency', 1),
      asr_concurrency: num('schedule.asr_concurrency', 1),
      llm_task_concurrency: num('schedule.llm_task_concurrency', 2),
    },
    network: {
      use_cn_mirror: chk('network.use_cn_mirror'),
      hf_endpoint: val('network.hf_endpoint').trim() || 'https://hf-mirror.com',
      http_proxy: val('network.http_proxy').trim(),
    },
  };
}
