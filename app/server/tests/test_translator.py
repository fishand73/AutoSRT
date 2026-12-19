"""Unit tests for Two-Pass LLM translator (Pass 1 Glossary + Pass 2 Chunked JSON & Repair)."""

import asyncio
import json
import httpx
import pytest

from autosrt.config import AppConfig, LlmProviderProfile
from autosrt.media.srt import SubtitleCue
from autosrt.translator.llm_client import (
    _UNSUPPORTED_PARAMS_CACHE,
    _build_openai_models_url,
    LlmAuthOrQuotaError,
    LlmClient,
    LlmContentFilterError,
    LlmRateLimitError,
    LlmResponse,
    MultiProviderLlmRouter,
    SharedProviderPool,
    build_disable_thinking_patch,
    extract_json_text,
    extract_model_ids,
    model_omits_temperature,
    normalize_gemini_model,
)
from autosrt.translator.pipeline import TwoPassTranslator
from autosrt.translator.prompts import extract_speaker_name_map
from autosrt.translator.schemas import ChunkTranslationResult, GlossaryEntry, GlossaryResult, TranslatedLine


class FakeLlmClient:
    """Deterministic mock LLM verifying Pass 1 glossary injection, 5-line context, and repair."""

    def __init__(self, drop_id_once: int | None = None, discard_ids: set[int] | None = None) -> None:
        self.calls: list[dict] = []
        self.drop_id_once = drop_id_once
        self.discard_ids = discard_ids or set()
        self._dropped = False

    async def complete_json(
        self,
        *,
        model,
        system_prompt,
        user_prompt,
        schema_model,
        temperature=None,
        log_cb=None,
        log_stage="translating",
    ):
        self.calls.append({"model": model, "system": system_prompt, "user": user_prompt, "schema": schema_model.__name__})

        if schema_model is GlossaryResult:
            result = GlossaryResult(
                title_guess="Test Sci-Fi",
                genre="Sci-Fi",
                synopsis="Captain Vance explores Europa.",
                tone_guide="干练自然口语",
                glossary=[
                    GlossaryEntry(source="Vance", target="万斯", category="character", notes="舰长"),
                    GlossaryEntry(source="Europa", target="木卫二", category="location"),
                ],
            )
            return result, LlmResponse(raw_text=result.model_dump_json(), prompt_tokens=120, completion_tokens=60, model=model, latency_ms=25)

        if schema_model is ChunkTranslationResult:
            # Parse JSON payload at end of prompt
            marker = "返回 JSON） ===\n"
            raw_items = user_prompt.split(marker, 1)[1].strip()
            items = json.loads(raw_items)
            lines = []
            for it in items:
                if self.drop_id_once == it["id"] and not self._dropped:
                    self._dropped = True
                    continue
                if it["id"] in self.discard_ids:
                    lines.append(TranslatedLine(id=it["id"], text=""))
                    continue
                lines.append(TranslatedLine(id=it["id"], text=f"译:{it['text']}"))
            res = ChunkTranslationResult(translations=lines)
            return res, LlmResponse(raw_text=res.model_dump_json(), prompt_tokens=80, completion_tokens=70, model=model, latency_ms=18)

        raise AssertionError(f"Unexpected schema {schema_model}")


def test_normalize_gemini_and_json_extract():
    assert normalize_gemini_model("gemini-2.5-flash") == "gemini-4-hydrogen"
    assert normalize_gemini_model("gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert extract_json_text('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert (
        extract_json_text('<think>draft {"wrong": 1}</think>\n```json\n{"ok": true}\n```')
        == '{"ok": true}'
    )
    assert build_disable_thinking_patch("https://open.bigmodel.cn/api/paas/v4", "glm-4.7-flash") == {
        "thinking": {"type": "disabled"}
    }
    assert build_disable_thinking_patch("https://ark.cn-beijing.volces.com/api/v3", "doubao-seed-2.0-mini") == {
        "thinking": {"type": "disabled"}
    }
    assert build_disable_thinking_patch("https://ark.cn-beijing.volces.com/api/v3", "ep-20261218-demo") == {
        "thinking": {"type": "disabled"}
    }
    assert build_disable_thinking_patch("https://api-inference.modelscope.cn/v1", "Qwen/Qwen3.5-27B") == {
        "enable_thinking": False
    }
    assert build_disable_thinking_patch("https://api.deepseek.com/v1", "deepseek-flash") == {}


@pytest.mark.asyncio
async def test_llm_client_rate_limit_retry_and_log():
    cfg = AppConfig()
    cfg.llm.provider = "openai_compatible"
    cfg.llm.base_url = "https://open.bigmodel.cn/api/paas/v4"
    cfg.llm.api_key = "test-key"
    client = LlmClient(cfg.llm, cfg.network)

    calls = 0

    async def fake_call(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LlmRateLimitError('HTTP 429: {"error":{"code":"1302"}}', retry_after_s=0.05)
        return LlmResponse(
            raw_text='{"translations":[{"id":1,"text":"你好"}]}',
            prompt_tokens=10,
            completion_tokens=5,
            model="glm-4.7-flash",
            latency_ms=12,
        )

    client._call_openai_compatible = fake_call  # type: ignore[method-assign]
    logs: list[tuple[str, str, str]] = []
    parsed, resp = await client.complete_json(
        model="glm-4.7-flash",
        system_prompt="sys",
        user_prompt="usr",
        schema_model=ChunkTranslationResult,
        log_cb=lambda lv, st, msg: logs.append((lv, st, msg)),
        log_stage="glossary",
    )
    assert calls == 2
    assert parsed.translations[0].text == "你好"
    assert len(logs) == 1 and "1302" in logs[0][2]


@pytest.mark.asyncio
async def test_multi_provider_router_failover_and_pass1_routing():
    cfg = AppConfig()
    cfg.llm.providers = [
        LlmProviderProfile(
            id="p_glm",
            name="智谱免费",
            provider="openai_compatible",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            api_key="key-glm",
            glossary_model="glm-4.7-flash",
            translate_model="glm-4.7-flash",
            max_concurrency=1,
            priority=10,
        ),
        LlmProviderProfile(
            id="p_ms",
            name="魔搭备用",
            provider="openai_compatible",
            base_url="https://api-inference.modelscope.cn/v1",
            api_key="key-ms",
            glossary_model="Qwen/Qwen3.5-27B",
            translate_model="Qwen/Qwen3.5-27B",
            max_concurrency=2,
            priority=20,
        ),
    ]
    cfg.llm.active_provider_id = "p_glm"
    cfg.llm.pass1_provider_id = "p_ms"
    cfg.llm.fallback_enabled = True
    cfg.llm.ensure_providers_normalized()

    invoked: list[tuple[str, str]] = []

    class _StubClient:
        def __init__(self, profile: LlmProviderProfile, mode: str) -> None:
            self.profile = profile
            self.mode = mode

        async def complete_json(self, *, model, schema_model, **kwargs):
            invoked.append((self.profile.id, model))
            if self.mode == "content_block":
                raise LlmContentFilterError('HTTP 400: {"error":{"code":"1301","message":"敏感内容"}}')
            if self.mode == "auth_error":
                raise LlmAuthOrQuotaError("HTTP 402: insufficient_quota")
            if schema_model is GlossaryResult:
                g = GlossaryResult(synopsis="测试剧情", glossary=[])
                return g, LlmResponse(raw_text=g.model_dump_json(), model=model, latency_ms=10)
            res = ChunkTranslationResult(translations=[TranslatedLine(id=1, text="测试译文")])
            return res, LlmResponse(raw_text=res.model_dump_json(), model=model, latency_ms=15)

    # 1. Pass 1 pinned to p_ms succeeds directly; Pass 2 primary p_glm hits 1301 and fails over to p_ms
    modes = {"p_glm": "content_block", "p_ms": "ok"}
    router = MultiProviderLlmRouter(
        cfg.llm,
        cfg.network,
        client_factory=lambda prof: _StubClient(prof, modes[prof.id]),  # type: ignore[arg-type]
    )

    logs: list[str] = []
    g_res, _, g_prof = await router.complete_json_routed(
        stage="pass1",
        system_prompt="s",
        user_prompt="u",
        schema_model=GlossaryResult,
        log_cb=lambda lv, st, msg: logs.append(msg),
        log_stage="glossary",
    )
    assert g_prof.id == "p_ms"
    assert g_res.synopsis == "测试剧情"

    c_res, _, c_prof = await router.complete_json_routed(
        stage="pass2",
        system_prompt="s",
        user_prompt="u",
        schema_model=ChunkTranslationResult,
        log_cb=lambda lv, st, msg: logs.append(msg),
        log_stage="translating",
    )
    assert c_prof.id == "p_ms"
    assert c_res.translations[0].text == "测试译文"
    assert invoked == [
        ("p_ms", "Qwen/Qwen3.5-27B"),
        ("p_glm", "glm-4.7-flash"),
        ("p_ms", "Qwen/Qwen3.5-27B"),
    ]
    assert any("自动切换至备用" in m for m in logs)

    # 2. Auth/quota error deprioritizes p_glm so subsequent calls go straight to p_ms
    invoked.clear()
    modes["p_glm"] = "auth_error"
    router2 = MultiProviderLlmRouter(
        cfg.llm,
        cfg.network,
        client_factory=lambda prof: _StubClient(prof, modes[prof.id]),  # type: ignore[arg-type]
    )
    await router2.complete_json_routed(
        stage="pass2", system_prompt="s", user_prompt="u", schema_model=ChunkTranslationResult
    )
    await router2.complete_json_routed(
        stage="pass2", system_prompt="s", user_prompt="u", schema_model=ChunkTranslationResult
    )
    # First call tries p_glm -> fails over to p_ms; second call skips p_glm directly!
    assert invoked == [
        ("p_glm", "glm-4.7-flash"),
        ("p_ms", "Qwen/Qwen3.5-27B"),
        ("p_ms", "Qwen/Qwen3.5-27B"),
    ]


@pytest.mark.asyncio
async def test_shared_provider_pool_limits_concurrent_tasks():
    cfg = AppConfig()
    cfg.llm.providers = [
        LlmProviderProfile(
            id="p_glm_1",
            name="智谱1并发",
            provider="openai_compatible",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            api_key="key-glm",
            glossary_model="glm-4.7-flash",
            translate_model="glm-4.7-flash",
            max_concurrency=1,
            priority=10,
        )
    ]
    cfg.llm.active_provider_id = "p_glm_1"
    cfg.llm.ensure_providers_normalized()

    in_flight = 0
    peak_in_flight = 0

    class _SlowClient:
        async def complete_json(self, *, model, schema_model, **kwargs):
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            res = ChunkTranslationResult(translations=[TranslatedLine(id=1, text="译文")])
            return res, LlmResponse(raw_text=res.model_dump_json(), model=model, latency_ms=50)

    pool = SharedProviderPool()
    router_a = MultiProviderLlmRouter(
        cfg.llm, cfg.network, client_factory=lambda _p: _SlowClient(), provider_pool=pool  # type: ignore[arg-type]
    )
    router_b = MultiProviderLlmRouter(
        cfg.llm, cfg.network, client_factory=lambda _p: _SlowClient(), provider_pool=pool  # type: ignore[arg-type]
    )

    await asyncio.gather(
        router_a.complete_json_routed(
            stage="pass2", system_prompt="s", user_prompt="u", schema_model=ChunkTranslationResult
        ),
        router_b.complete_json_routed(
            stage="pass2", system_prompt="s", user_prompt="u", schema_model=ChunkTranslationResult
        ),
    )
    assert peak_in_flight == 1


@pytest.mark.asyncio
async def test_two_pass_translation_with_context_and_self_healing():
    cfg = AppConfig()
    cfg.llm.chunk_size = 20
    cfg.llm.context_lines = 5
    cfg.llm.max_concurrency = 2
    cfg.output.wrap_line_chars = 0

    cues = [
        SubtitleCue(index=i, start=float(i), end=float(i) + 0.8, text=f"Line {i} for Vance on Europa")
        for i in range(1, 46)
    ]

    # id 25 is omitted once (must trigger repair); id 10 is intentionally discarded as "" (must NOT trigger repair)
    fake = FakeLlmClient(drop_id_once=25, discard_ids={10})
    translator = TwoPassTranslator(cfg, client=fake)
    outcome = await translator.translate(cues, video_name="Europa.mkv", detected_language="en")

    # 1 Pass1 + 3 Pass2 chunks (20, 20, 5) + 1 repair call for dropped id 25 = 5 calls (id 10 did NOT trigger repair)
    assert len(fake.calls) == 5
    assert outcome.glossary.glossary[0].target == "万斯"
    assert len(outcome.cues) == 44  # 45 - 1 intentionally discarded noise cue
    repaired_cue = next(c for c in outcome.cues if "Line 25 for Vance" in c.text)
    assert repaired_cue.translated == "译:Line 25 for Vance on Europa"

    # Verify chunk 2 prompt received glossary + previous 5 lines context ([16]..[20])
    pass2_prompts = [c["user"] for c in fake.calls if c["schema"] == "ChunkTranslationResult"]
    chunk2_prompt = next(p for p in pass2_prompts if '"id": 21' in p)
    assert "Vance => 万斯" in chunk2_prompt
    assert "[16] Line 16" in chunk2_prompt
    assert "[20] Line 20" in chunk2_prompt
    assert "[15] Line 15" not in chunk2_prompt


@pytest.mark.asyncio
async def test_two_pass_translation_injects_speaker_tags_into_prompts():
    cfg = AppConfig()
    cfg.llm.chunk_size = 20
    cfg.llm.context_lines = 3
    cfg.output.wrap_line_chars = 0

    cues = [
        SubtitleCue(
            index=i,
            start=float(i),
            end=float(i) + 0.8,
            text=f"Utterance {i}",
            speaker="S1" if i % 2 == 1 else "S2",
        )
        for i in range(1, 25)
    ]

    fake = FakeLlmClient()
    translator = TwoPassTranslator(cfg, client=fake)
    outcome = await translator.translate(cues, video_name="Dialogue.mkv", detected_language="en")

    pass1_call = next(c for c in fake.calls if c["schema"] == "GlossaryResult")
    assert "[1][S1] Utterance 1" in pass1_call["user"]
    assert "[2][S2] Utterance 2" in pass1_call["user"]
    assert "声纹说话人分析" in pass1_call["system"]

    pass2_calls = [c for c in fake.calls if c["schema"] == "ChunkTranslationResult"]
    chunk2 = next(c for c in pass2_calls if '"id": 21' in c["user"])
    assert '"speaker": "S1"' in chunk2["user"]
    assert "[20][S2] Utterance 20" in chunk2["user"]
    assert "多说话人语气衔接" in chunk2["system"]

    # Output cues preserve speaker tags cleanly
    assert [c.speaker for c in outcome.cues[:4]] == ["S1", "S2", "S1", "S2"]

    # Glossary S1/S2 extraction helper
    g = GlossaryResult(
        glossary=[
            GlossaryEntry(source="S1", target="舰长万斯", category="character"),
            GlossaryEntry(source="[s2]", target="博士", category="character"),
            GlossaryEntry(source="Europa", target="木卫二", category="location"),
        ]
    )
    assert extract_speaker_name_map(g) == {"S1": "舰长万斯", "S2": "博士"}


@pytest.mark.asyncio
async def test_openai_compatible_drops_unsupported_temperature_and_caches(monkeypatch):
    _UNSUPPORTED_PARAMS_CACHE.clear()
    assert model_omits_temperature("gpt-5-mini") is True
    assert model_omits_temperature("openai/gpt-5.3-codex") is True
    assert model_omits_temperature("o3-mini") is True
    assert model_omits_temperature("deepseek-flash") is False

    seen_payloads: list[dict] = []

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            payload = dict(json or {})
            seen_payloads.append(payload)
            req = httpx.Request("POST", url)
            if "temperature" in payload:
                # Simulate Chinese relay gateway wrapping upstream 400 inside HTTP 502!
                return httpx.Response(
                    502,
                    request=req,
                    text='{"error":{"message":"上游返回 400: Unsupported parameter: \'temperature\' is not supported with this model."}}',
                )
            if "response_format" in payload:
                return httpx.Response(
                    400,
                    request=req,
                    text='{"error":{"message":"response_format is not supported"}}',
                )
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [{"message": {"content": '{"translations":[{"id":1,"text":"你好"}]}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            )

    monkeypatch.setattr("autosrt.translator.llm_client.httpx.AsyncClient", _FakeAsyncClient)

    cfg = AppConfig()
    cfg.llm.provider = "openai_compatible"
    cfg.llm.base_url = "https://relay.example.com/v1"
    cfg.llm.api_key = "sk-test"
    client = LlmClient(cfg.llm, cfg.network)

    # 1. Custom alias model: HTTP 502 relay-wrapped 400 on temperature -> HTTP 400 on response_format -> 200 success
    parsed1, _ = await client.complete_json(
        model="custom-relay-model",
        system_prompt="sys",
        user_prompt="usr",
        schema_model=ChunkTranslationResult,
        temperature=0.25,
    )
    assert parsed1.translations[0].text == "你好"
    assert len(seen_payloads) == 3
    assert "temperature" in seen_payloads[0]
    assert "temperature" not in seen_payloads[1]
    assert "response_format" not in seen_payloads[2]

    # 2. Second call to same (base, model): skips both unsupported fields immediately (1 HTTP request)
    parsed2, _ = await client.complete_json(
        model="custom-relay-model",
        system_prompt="sys",
        user_prompt="usr",
        schema_model=ChunkTranslationResult,
        temperature=0.25,
    )
    assert parsed2.translations[0].text == "你好"
    assert len(seen_payloads) == 4
    assert "temperature" not in seen_payloads[3]
    assert "response_format" not in seen_payloads[3]

    # 3. Known GPT-5 model omits temperature proactively on the very first request
    seen_payloads.clear()
    parsed3, _ = await client.complete_json(
        model="gpt-5-mini",
        system_prompt="sys",
        user_prompt="usr",
        schema_model=ChunkTranslationResult,
        temperature=0.25,
    )
    assert parsed3.translations[0].text == "你好"
    assert "temperature" not in seen_payloads[0]


@pytest.mark.asyncio
async def test_list_models_openai_compatible_and_ollama_fallback(monkeypatch):
    assert _build_openai_models_url("https://api.deepseek.com/v1") == "https://api.deepseek.com/v1/models"
    assert (
        _build_openai_models_url("https://relay.example.com/v1/chat/completions")
        == "https://relay.example.com/v1/models"
    )
    assert extract_model_ids({"data": [{"id": "gpt-5-mini"}, {"id": "deepseek-flash"}, {"id": "gpt-5-mini"}]}) == [
        "deepseek-flash",
        "gpt-5-mini",
    ]
    assert extract_model_ids({"models": [{"name": "models/gemini-4-hydrogen"}, {"name": "qwen2.5:14b"}]}) == [
        "gemini-4-hydrogen",
        "qwen2.5:14b",
    ]

    requested_urls: list[str] = []

    class _FakeGetClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, headers=None):
            requested_urls.append(url)
            req = httpx.Request("GET", url)
            if url == "https://relay.example.com/v1/models":
                assert headers and headers.get("Authorization") == "Bearer sk-demo"
                return httpx.Response(
                    200,
                    request=req,
                    json={"data": [{"id": "glm-4.7-flash"}, {"id": "doubao-seed-2.0-mini"}]},
                )
            if url == "http://127.0.0.1:11434/v1/models":
                return httpx.Response(404, request=req, text="not found")
            if url == "http://127.0.0.1:11434/api/tags":
                return httpx.Response(
                    200,
                    request=req,
                    json={"models": [{"name": "qwen2.5:14b"}, {"name": "qwen3:8b"}]},
                )
            return httpx.Response(404, request=req, text="unexpected")

    monkeypatch.setattr("autosrt.translator.llm_client.httpx.AsyncClient", _FakeGetClient)

    cfg = AppConfig()
    cfg.llm.provider = "openai_compatible"
    cfg.llm.base_url = "https://relay.example.com/v1/chat/completions"
    cfg.llm.api_key = "sk-demo"
    models = await LlmClient(cfg.llm, cfg.network).list_models()
    assert models == ["doubao-seed-2.0-mini", "glm-4.7-flash"]

    cfg_ollama = AppConfig()
    cfg_ollama.llm.provider = "openai_compatible"
    cfg_ollama.llm.base_url = "http://127.0.0.1:11434/v1"
    cfg_ollama.llm.api_key = ""
    ollama_models = await LlmClient(cfg_ollama.llm, cfg_ollama.network).list_models()
    assert ollama_models == ["qwen2.5:14b", "qwen3:8b"]
    assert "http://127.0.0.1:11434/api/tags" in requested_urls
