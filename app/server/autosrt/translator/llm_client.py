"""Unified async LLM client supporting Google Gemini Interactions API and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel

from ..config import LlmConfig, LlmProviderProfile, NetworkConfig


T = TypeVar("T", bound=BaseModel)

DEPRECATED_GEMINI_PREFIXES = ("gemini-1.5", "gemini-2.0", "gemini-2.5")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
# Process-wide cache of optional parameters rejected with HTTP 400 by specific (base_url, model) pairs
_UNSUPPORTED_PARAMS_CACHE: dict[tuple[str, str], set[str]] = {}


class LlmClientError(RuntimeError):
    """Raised when LLM API call fails after retries."""


class LlmRateLimitError(LlmClientError):
    """Raised on HTTP 429 / provider concurrency or QPS rate-limit errors."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LlmContentFilterError(LlmClientError):
    """Raised on upstream content-moderation block (e.g. Zhipu 1301 / SAFETY); fail fast to backup provider."""


class LlmAuthOrQuotaError(LlmClientError):
    """Raised on HTTP 401/402/403 or exhausted account balance; fail fast and deprioritize provider."""


def build_disable_thinking_patch(base_url: str, model: str) -> dict[str, Any]:
    """Return provider-appropriate request parameters to disable slow reasoning mode during translation."""
    base = (base_url or "").lower()
    m = (model or "").strip().lower()
    if (
        "bigmodel.cn" in base
        or "volces.com" in base
        or "bytepluses.com" in base
        or m.startswith(("glm-4.5", "glm-4.6", "glm-4.7", "glm-z", "doubao"))
        or "seed-2" in m
        or "seed-1.6" in m
    ):
        return {"thinking": {"type": "disabled"}}
    if (
        "qwen3" in m
        or "qwen-3" in m
        or "siliconflow.cn" in base
        or "modelscope.cn" in base
        or "dashscope.aliyuncs.com" in base
    ):
        return {"enable_thinking": False}
    return {}


def model_omits_temperature(model: str) -> bool:
    """Return True for models known to reject custom temperature values (OpenAI GPT-5 / o1 / o3 / o4 / Codex)."""
    m = (model or "").strip().lower()
    if "/" in m:
        m = m.rsplit("/", 1)[-1]
    return (
        m in ("o1", "o3", "o4")
        or m.startswith(("o1-", "o3-", "o4-", "gpt-5", "codex-", "deepseek-reasoner"))
        or "codex" in m
    )


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        if val > 0:
            return min(120.0, val)
    except ValueError:
        pass
    return None


def _is_content_filter_error(exc: Exception) -> bool:
    if isinstance(exc, LlmContentFilterError):
        return True
    msg = str(exc).lower()
    return (
        '"1301"' in msg
        or 'code":"1301' in msg
        or "content_filter" in msg
        or "prohibited_content" in msg
        or "sensitivecontent" in msg
        or "inputtextriskdetection" in msg
        or "outputtextrisk" in msg
        or "contentsecuritydetection" in msg
        or "敏感内容" in msg
        or "不安全" in msg
    )


def _is_auth_or_quota_error(exc: Exception) -> bool:
    if isinstance(exc, LlmAuthOrQuotaError):
        return True
    msg = str(exc).lower()
    return (
        "http 401" in msg
        or "http 402" in msg
        or "http 403" in msg
        or "invalid_api_key" in msg
        or "insufficient_quota" in msg
        or "余额不足" in msg
        or "欠费" in msg
    )
def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, LlmRateLimitError):
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or '"1302"' in msg
        or "code\":\"1302" in msg
        or "rate limit" in msg
        or "resource_exhausted" in msg
        or "速率限制" in msg
    )


def extract_model_ids(payload: Any) -> list[str]:
    """Parse model IDs from OpenAI /models, Ollama /api/tags, or list responses."""
    raw_list: Any = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_list = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_list = payload["models"]
    elif isinstance(payload, list):
        raw_list = payload

    seen: set[str] = set()
    for entry in raw_list or []:
        mid = ""
        if isinstance(entry, str):
            mid = entry.strip()
        elif isinstance(entry, dict):
            mid = str(entry.get("id") or entry.get("name") or entry.get("model") or "").strip()
        if mid.startswith("models/"):
            mid = mid[len("models/") :]
        if mid:
            seen.add(mid)
    return sorted(seen, key=lambda s: s.lower())


def _build_openai_models_url(base_url: str) -> str:
    base = (base_url.strip() or "https://api.deepseek.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")] + "/models"
    if base.endswith("/models"):
        return base
    return f"{base}/models"


@dataclass
class LlmResponse:
    raw_text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    latency_ms: int = 0


def normalize_gemini_model(model_name: str) -> str:
    """Replace deprecated Gemini model IDs with current Gemini 4 Hydrogen."""
    m = (model_name or "").strip()
    if not m:
        return "gemini-4-hydrogen"
    lower = m.lower()
    if lower.startswith(DEPRECATED_GEMINI_PREFIXES):
        return "gemini-4-hydrogen"
    return m


def extract_json_text(raw: str) -> str:
    """Extract clean JSON object/array string from LLM output that may wrap think tags or code fences."""
    text = THINK_BLOCK_RE.sub("", raw or "").strip()
    if not text:
        raise ValueError("模型返回为空")

    m = JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()

    if text.startswith("{") or text.startswith("["):
        return text

    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj > first_obj:
        return text[first_obj : last_obj + 1]

    first_arr = text.find("[")
    last_arr = text.rfind("]")
    if first_arr != -1 and last_arr > first_arr:
        return text[first_arr : last_arr + 1]

    return text


class LlmClient:
    """Async structured-JSON LLM caller for Gemini (google-genai) & OpenAI-compatible APIs."""

    def __init__(self, llm_cfg: LlmConfig, network_cfg: NetworkConfig | None = None) -> None:
        self.cfg = llm_cfg
        self.network_cfg = network_cfg or NetworkConfig()
        self._rate_limit_until: float = 0.0

    def _extend_cooldown(self, wait_s: float) -> None:
        deadline = time.monotonic() + max(0.0, wait_s)
        if deadline > self._rate_limit_until:
            self._rate_limit_until = deadline

    async def _wait_for_cooldown(self) -> None:
        while True:
            remaining = self._rate_limit_until - time.monotonic()
            if remaining <= 0.05:
                return
            await asyncio.sleep(min(remaining, 5.0))

    def _validate_ready(self) -> None:
        if not self.cfg.api_key.strip():
            # Allow keyless local OpenAI-compatible endpoints (e.g. Ollama / vLLM on LAN)
            if self.cfg.provider == "openai_compatible" and self.cfg.base_url.strip():
                return
            raise LlmClientError("尚未配置 LLM API Key，请前往「系统设置 -> AI 翻译」填写 API Key")

    async def complete_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        temperature: float | None = None,
        log_cb: Callable[[str, str, str], None] | None = None,
        log_stage: str = "translating",
        has_fallback: bool = False,
    ) -> tuple[T, LlmResponse]:
        """Call configured LLM with structured JSON output and rate-limit-aware retries."""
        self._validate_ready()
        temp = self.cfg.temperature if temperature is None else temperature
        base_attempts = max(1, int(self.cfg.max_retries) + 1)
        if has_fallback:
            base_attempts = min(base_attempts, 2)
        rate_limit_max_attempts = 2 if has_fallback else max(base_attempts, 6)
        last_exc: Exception | None = None
        attempt = 0

        while True:
            await self._wait_for_cooldown()
            attempt += 1
            try:
                if self.cfg.provider == "gemini":
                    resp = await self._call_gemini(
                        model=normalize_gemini_model(model),
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        schema_model=schema_model,
                        temperature=temp,
                    )
                else:
                    resp = await self._call_openai_compatible(
                        model=model or "deepseek-flash",
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temp,
                    )

                cleaned = extract_json_text(resp.raw_text)
                parsed = schema_model.model_validate_json(cleaned)
                return parsed, resp
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                # Fail fast on content moderation or auth/balance errors so failover happens immediately
                if _is_content_filter_error(exc):
                    if isinstance(exc, LlmContentFilterError):
                        raise
                    raise LlmContentFilterError(str(exc)) from exc
                if _is_auth_or_quota_error(exc):
                    if isinstance(exc, LlmAuthOrQuotaError):
                        raise
                    raise LlmAuthOrQuotaError(str(exc)) from exc

                is_rl = _is_rate_limit_error(exc)
                is_timeout = isinstance(exc, (httpx.TimeoutException, TimeoutError)) or "timed out" in str(exc).lower()
                max_for_this = rate_limit_max_attempts if is_rl else base_attempts
                if attempt >= max_for_this:
                    break

                if is_rl:
                    retry_after = exc.retry_after_s if isinstance(exc, LlmRateLimitError) else None
                    # Progressive cooldown for 429 / Zhipu 1302 (10s, 20s, 35s, 50s, 65s)
                    default_wait = min(65.0, (8.0 if has_fallback else 10.0) * (1.65 ** (attempt - 1)))
                    backoff = (retry_after if retry_after is not None else default_wait) + random.uniform(0.5, 2.5)
                    self._extend_cooldown(backoff)
                elif is_timeout:
                    # Wait long enough for upstream server to release previous in-flight slot
                    backoff = min(30.0, 6.0 * attempt) + random.uniform(0.5, 2.0)
                    self._extend_cooldown(backoff)
                else:
                    backoff = min(20.0, (1.8 ** (attempt - 1)) + random.uniform(0.3, 1.0))

                if log_cb:
                    err_brief = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    log_cb(
                        "WARN",
                        log_stage,
                        f"第 {attempt}/{max_for_this} 次请求异常（{err_brief[:180]}），冷却 {backoff:.1f}s 后重试...",
                    )
                await asyncio.sleep(backoff)

        raise LlmClientError(f"LLM 请求在 {attempt} 次尝试后失败: {last_exc}") from last_exc

    async def _call_gemini(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[BaseModel],
        temperature: float,
    ) -> LlmResponse:
        """Invoke Google Gemini Interactions API using official google-genai >= 3.5.0 SDK."""
        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise LlmClientError(
                "未安装 google-genai>=3.5.0 SDK，请执行 pip install -U google-genai"
            ) from exc

        def _sync_invoke() -> LlmResponse:
            t0 = time.perf_counter()
            http_options: dict[str, Any] = {}
            if self.cfg.base_url.strip():
                http_options["base_url"] = self.cfg.base_url.strip().rstrip("/")
            if self.network_cfg.http_proxy.strip():
                http_options["client_args"] = {"proxy": self.network_cfg.http_proxy.strip()}

            client = genai.Client(
                api_key=self.cfg.api_key.strip(),
                http_options=http_options or None,
            )
            try:
                interaction = client.interactions.create(
                    model=model,
                    system_instruction=system_prompt,
                    input=user_prompt,
                    store=False,
                    generation_config={
                        "temperature": float(temperature),
                    },
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema_model.model_json_schema(),
                    },
                    timeout=float(self.cfg.request_timeout_s),
                )
                output_text = interaction.output_text or ""
                usage = getattr(interaction, "usage", None)
                in_tok = int(
                    getattr(usage, "total_input_tokens", None)
                    or getattr(usage, "input_tokens", None)
                    or 0
                )
                out_tok = int(
                    getattr(usage, "total_output_tokens", None)
                    or getattr(usage, "output_tokens", None)
                    or 0
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return LlmResponse(
                    raw_text=output_text,
                    prompt_tokens=in_tok,
                    completion_tokens=out_tok,
                    model=model,
                    latency_ms=elapsed_ms,
                )
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        return await asyncio.to_thread(_sync_invoke)

    async def _call_openai_compatible(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LlmResponse:
        """Invoke DeepSeek / OpenRouter / SiliconFlow / Ollama / any OpenAI-compatible Chat API."""
        base = (self.cfg.base_url.strip() or "https://api.deepseek.com/v1").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {self.cfg.api_key.strip()}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        cache_key = (base.lower(), (model or "").strip().lower())
        known_unsupported = _UNSUPPORTED_PARAMS_CACHE.get(cache_key, set())
        if "temperature" not in known_unsupported and not model_omits_temperature(model):
            payload["temperature"] = float(temperature)
        if "response_format" not in known_unsupported:
            payload["response_format"] = {"type": "json_object"}
        thinking_patch = (
            build_disable_thinking_patch(base, model)
            if (self.cfg.disable_thinking and "thinking" not in known_unsupported)
            else {}
        )
        if thinking_patch:
            payload.update(thinking_patch)

        def _remember_unsupported(param_name: str) -> None:
            if len(_UNSUPPORTED_PARAMS_CACHE) >= 256 and cache_key not in _UNSUPPORTED_PARAMS_CACHE:
                _UNSUPPORTED_PARAMS_CACHE.clear()
            _UNSUPPORTED_PARAMS_CACHE.setdefault(cache_key, set()).add(param_name)

        proxy = self.network_cfg.http_proxy.strip() or None
        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=20.0,
                read=float(self.cfg.request_timeout_s),
                write=30.0,
                pool=30.0,
            ),
            proxy=proxy,
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            # Graceful fallback for optional fields (temperature / response_format / thinking).
            # Handles direct HTTP 400/422 AND relay gateways (NewAPI/OneAPI/etc.) that wrap
            # upstream 400 errors ("上游返回 400: Unsupported parameter: 'temperature'...") inside HTTP 500/502 or 200 error JSON.
            for _ in range(3):
                body_low = resp.text.lower()
                is_error_resp = resp.status_code >= 400 or (
                    resp.status_code == 200 and '"error"' in body_low and '"choices"' not in body_low
                )
                if not is_error_resp or resp.status_code in (401, 402, 403, 429):
                    break

                param_err_hint = any(
                    tok in body_low
                    for tok in (
                        "unsupported",
                        "not supported",
                        "does not support",
                        "invalid",
                        "unknown",
                        "unrecognized",
                        "extra",
                        "only the default",
                        "cannot be used",
                        "not allowed",
                        "不支持",
                        "无效",
                        "非法",
                    )
                )
                changed = False
                if (
                    "temperature" in payload
                    and "temperature" in body_low
                    and (resp.status_code in (400, 422) or param_err_hint)
                ):
                    payload.pop("temperature", None)
                    _remember_unsupported("temperature")
                    changed = True
                if (
                    "response_format" in payload
                    and "response_format" in body_low
                    and (resp.status_code in (400, 422) or param_err_hint)
                ):
                    payload.pop("response_format", None)
                    _remember_unsupported("response_format")
                    changed = True
                if ("thinking" in payload or "enable_thinking" in payload) and (
                    any(tok in body_low for tok in ("thinking", "enable_thinking"))
                    or (resp.status_code in (400, 422) and not changed and param_err_hint)
                ):
                    payload.pop("thinking", None)
                    payload.pop("enable_thinking", None)
                    _remember_unsupported("thinking")
                    changed = True
                if not changed:
                    break
                resp = await client.post(url, headers=headers, json=payload)

            if resp.status_code == 429 or '"1302"' in resp.text:
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                raise LlmRateLimitError(
                    f"HTTP {resp.status_code}: {resp.text[:400]}",
                    retry_after_s=retry_after,
                )

            if resp.status_code in (401, 402, 403):
                raise LlmAuthOrQuotaError(f"HTTP {resp.status_code}: {resp.text[:400]}")

            body_check = resp.text.lower()
            if (
                '"1301"' in resp.text
                or "content_filter" in body_check
                or "sensitivecontent" in body_check
                or "inputtextriskdetection" in body_check
                or "outputtextrisk" in body_check
                or "contentsecuritydetection" in body_check
                or "敏感内容" in resp.text
            ):
                raise LlmContentFilterError(f"HTTP {resp.status_code}: {resp.text[:400]}")

            if resp.status_code >= 400:
                raise LlmClientError(f"HTTP {resp.status_code}: {resp.text[:400]}")

            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise LlmClientError(f"响应中缺少 choices 字段: {json.dumps(data, ensure_ascii=False)[:300]}")

        content = ((choices[0].get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return LlmResponse(
            raw_text=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            model=model,
            latency_ms=elapsed_ms,
        )

    async def list_models(self) -> list[str]:
        """Fetch available model IDs from the configured Gemini or OpenAI-compatible endpoint."""
        self._validate_ready()
        if self.cfg.provider == "gemini":
            return await self._list_gemini_models()
        return await self._list_openai_compatible_models()

    async def _list_gemini_models(self) -> list[str]:
        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise LlmClientError(
                "未安装 google-genai>=3.5.0 SDK，请执行 pip install -U google-genai"
            ) from exc

        def _sync_list() -> list[str]:
            http_options: dict[str, Any] = {}
            if self.cfg.base_url.strip():
                http_options["base_url"] = self.cfg.base_url.strip().rstrip("/")
            if self.network_cfg.http_proxy.strip():
                http_options["client_args"] = {"proxy": self.network_cfg.http_proxy.strip()}

            client = genai.Client(
                api_key=self.cfg.api_key.strip(),
                http_options=http_options or None,
            )
            try:
                all_names: list[str] = []
                filtered: list[str] = []
                skip_tokens = (
                    "embedding",
                    "aqa",
                    "imagen",
                    "veo",
                    "lyria",
                    "tts",
                    "bison",
                    "gecko",
                    "chirp",
                    "transcribe",
                    "live",
                    "native-audio",
                )
                for m in client.models.list():
                    name = str(getattr(m, "name", "") or "").strip()
                    if name.startswith("models/"):
                        name = name[len("models/") :]
                    if not name:
                        continue
                    all_names.append(name)
                    low = name.lower()
                    if low.startswith(DEPRECATED_GEMINI_PREFIXES):
                        continue
                    if any(tok in low for tok in skip_tokens):
                        continue
                    filtered.append(name)
                result = filtered or all_names
                return sorted(set(result), key=lambda s: s.lower())
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        return await asyncio.to_thread(_sync_list)

    async def _list_openai_compatible_models(self) -> list[str]:
        base = (self.cfg.base_url.strip() or "https://api.deepseek.com/v1").rstrip("/")
        models_url = _build_openai_models_url(base)
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {self.cfg.api_key.strip()}"

        proxy = self.network_cfg.http_proxy.strip() or None
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=25.0, write=15.0, pool=15.0),
            proxy=proxy,
        ) as client:
            resp = await client.get(models_url, headers=headers)
            if resp.status_code == 404 and base.endswith("/v1"):
                # Fallback for older Ollama servers exposing /api/tags instead of /v1/models
                ollama_resp = await client.get(base[:-3] + "/api/tags", headers=headers)
                if ollama_resp.status_code < 400:
                    resp = ollama_resp

            if resp.status_code >= 400:
                raise LlmClientError(f"HTTP {resp.status_code}: {resp.text[:300]}")

            try:
                data = resp.json()
            except Exception as exc:
                raise LlmClientError(f"上游返回的模型列表不是合法 JSON: {resp.text[:200]}") from exc

        return extract_model_ids(data)

    async def test_connection(self) -> dict[str, Any]:
        """Verify credentials, endpoint reachability, and JSON output reliability."""

        class _PingResult(BaseModel):
            ok: bool
            reply: str

        model = (
            normalize_gemini_model(self.cfg.translate_model)
            if self.cfg.provider == "gemini"
            else (self.cfg.translate_model or "deepseek-flash")
        )
        parsed, resp = await self.complete_json(
            model=model,
            system_prompt="Return strict JSON with keys ok (boolean true) and reply (short Chinese greeting).",
            user_prompt='Reply with {"ok": true, "reply": "连接成功"}',
            schema_model=_PingResult,
            temperature=0.0,
        )
        return {
            "ok": bool(parsed.ok),
            "reply": parsed.reply,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "provider": self.cfg.provider,
        }


class SharedProviderPool:
    """
    Process-wide per-provider concurrency & rate-limit coordinator shared across concurrent translation tasks.
    Ensures 2+ concurrent video translation tasks NEVER exceed a provider's configured max_concurrency
    (e.g. Zhipu free glm-4.7-flash max_concurrency=1).
    """

    def __init__(self) -> None:
        self._sems: dict[str, tuple[int, asyncio.AbstractEventLoop, asyncio.Semaphore]] = {}
        self._cooldown_until: dict[str, float] = {}

    def semaphore_for(self, profile: LlmProviderProfile) -> asyncio.Semaphore:
        limit = max(1, min(16, int(profile.max_concurrency)))
        loop = asyncio.get_running_loop()
        cached = self._sems.get(profile.id)
        if cached is not None and cached[0] == limit and cached[1] is loop:
            return cached[2]
        sem = asyncio.Semaphore(limit)
        self._sems[profile.id] = (limit, loop, sem)
        return sem

    def extend_cooldown(self, provider_id: str, wait_s: float) -> None:
        deadline = time.monotonic() + max(0.0, wait_s)
        if deadline > self._cooldown_until.get(provider_id, 0.0):
            self._cooldown_until[provider_id] = deadline

    async def wait_cooldown(self, provider_id: str) -> None:
        while True:
            remaining = self._cooldown_until.get(provider_id, 0.0) - time.monotonic()
            if remaining <= 0.05:
                return
            await asyncio.sleep(min(remaining, 5.0))


class MultiProviderLlmRouter:
    """
    Routes structured-JSON LLM calls across multiple configured LlmProviderProfile entries with:
      - Separate Pass 1 / Pass 2 candidate resolution
      - Independent per-provider LlmClient instances & optional cross-task SharedProviderPool gate
      - Fast automatic failover on HTTP 429/1302 rate-limit, 1301 content moderation, 401/402/403 quota errors, or timeout
    """

    def __init__(
        self,
        llm_cfg: LlmConfig,
        network_cfg: NetworkConfig | None = None,
        *,
        client_factory: Callable[[LlmProviderProfile], LlmClient] | None = None,
        provider_pool: SharedProviderPool | None = None,
    ) -> None:
        self.cfg = llm_cfg
        self.network_cfg = network_cfg or NetworkConfig()
        self._client_factory = client_factory
        self._provider_pool = provider_pool
        self._clients: dict[str, LlmClient] = {}
        self._deprioritized_ids: set[str] = set()

    def _get_client(self, profile: LlmProviderProfile) -> LlmClient:
        client = self._clients.get(profile.id)
        if client is None:
            if self._client_factory is not None:
                client = self._client_factory(profile)
            else:
                client = LlmClient(profile.to_llm_config(self.cfg), self.network_cfg)
            self._clients[profile.id] = client
        return client

    def resolve_model(self, profile: LlmProviderProfile, stage: str) -> str:
        raw = profile.glossary_model if stage == "pass1" else profile.translate_model
        raw = (raw or profile.translate_model or profile.glossary_model or "").strip()
        if profile.provider == "gemini":
            return normalize_gemini_model(raw)
        return raw or "deepseek-flash"

    def ordered_candidates(self, stage: str) -> list[LlmProviderProfile]:
        candidates = self.cfg.resolve_candidate_providers("pass1" if stage == "pass1" else "pass2")
        if not candidates:
            return []
        healthy = [p for p in candidates if p.id not in self._deprioritized_ids]
        deprioritized = [p for p in candidates if p.id in self._deprioritized_ids]
        return healthy + deprioritized

    async def complete_json_routed(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        temperature: float | None = None,
        log_cb: Callable[[str, str, str], None] | None = None,
        log_stage: str = "translating",
    ) -> tuple[T, LlmResponse, LlmProviderProfile]:
        candidates = self.ordered_candidates(stage)
        if not candidates:
            raise LlmClientError("尚未配置可用的 LLM Provider，请前往「系统设置 -> 两段式 AI 翻译」添加并启用至少一个提供商")

        errors: list[str] = []
        total = len(candidates)

        for idx, profile in enumerate(candidates):
            has_next = idx + 1 < total
            model = self.resolve_model(profile, stage)
            client = self._get_client(profile)
            try:
                if self._provider_pool is not None:
                    await self._provider_pool.wait_cooldown(profile.id)
                    sem = self._provider_pool.semaphore_for(profile)
                    async with sem:
                        parsed, resp = await client.complete_json(
                            model=model,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            schema_model=schema_model,
                            temperature=temperature,
                            log_cb=log_cb,
                            log_stage=log_stage,
                            has_fallback=has_next,
                        )
                else:
                    parsed, resp = await client.complete_json(
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        schema_model=schema_model,
                        temperature=temperature,
                        log_cb=log_cb,
                        log_stage=log_stage,
                        has_fallback=has_next,
                    )
                return parsed, resp, profile
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _is_auth_or_quota_error(exc):
                    self._deprioritized_ids.add(profile.id)
                if _is_rate_limit_error(exc) and self._provider_pool is not None:
                    self._provider_pool.extend_cooldown(profile.id, 12.0)
                brief = str(exc)[:180]
                errors.append(f"[{profile.name}/{model}] {brief}")
                if has_next:
                    nxt = candidates[idx + 1]
                    nxt_model = self.resolve_model(nxt, stage)
                    if log_cb:
                        log_cb(
                            "WARN",
                            log_stage,
                            f"Provider「{profile.name}」({model}) 失败（{brief}），自动切换至备用「{nxt.name}」({nxt_model})...",
                        )
                    continue
                break

        raise LlmClientError("所有配置的 LLM Provider 均调用失败: " + " | ".join(errors))
