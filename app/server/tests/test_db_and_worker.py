"""Unit tests for SQLite task DB, quiet-hours scheduler, and FastAPI routes."""

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from autosrt.config import RuntimePaths
from autosrt.db import Database
from autosrt.web.app import create_app
from autosrt.worker.manager import is_within_quiet_hours


def test_db_task_lifecycle_and_recovery(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    t = db.create_task("/vol1/Movies/Sample.mkv", priority=2)
    assert db.has_active_task("/vol1/Movies/Sample.mkv") is True

    db.update_task(t["id"], status="transcribing", progress=40.0)
    recovered = db.recover_interrupted_tasks()
    assert recovered == 1

    reloaded = db.get_task(t["id"])
    assert reloaded is not None and reloaded["status"] == "pending"

    stats = db.get_stats()
    assert stats["counts"]["pending"] == 1


def test_quiet_hours_wraparound():
    assert is_within_quiet_hours("01:00", "07:00", datetime(2026, 1, 1, 3, 30)) is True
    assert is_within_quiet_hours("01:00", "07:00", datetime(2026, 1, 1, 14, 0)) is False
    assert is_within_quiet_hours("23:00", "06:00", datetime(2026, 1, 1, 23, 45)) is True
    assert is_within_quiet_hours("23:00", "06:00", datetime(2026, 1, 1, 2, 15)) is True
    assert is_within_quiet_hours("23:00", "06:00", datetime(2026, 1, 1, 12, 0)) is False


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOSRT_DATA_DIR", str(tmp_path / "var"))
    monkeypatch.setenv("AUTOSRT_CONFIG_DIR", str(tmp_path / "etc"))
    monkeypatch.setenv("AUTOSRT_TMP_DIR", str(tmp_path / "tmp"))

    app = create_app(paths=RuntimePaths(), start_background=False)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/app/autosrt/api/health").status_code == 200
        html_gw = client.get("/app/autosrt")
        assert html_gw.status_code == 200
        assert "/app/autosrt/static/v/" in html_gw.text and "css/fnos.css" in html_gw.text
        assert client.get("/app/autosrt/static/css/fnos.css").status_code == 200
        status_resp = client.get("/api/system/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert "hardware" in status_json
        assert "active_task_ids" in status_json["worker"]
        assert status_json["worker"]["asr_concurrency"] == 1
        assert status_json["worker"]["llm_task_concurrency"] == 2

        cfg_resp = client.get("/api/settings")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["config"]["asr"]["engine"] == "sensevoice"

        upd = client.put("/api/settings", json={"llm": {"chunk_size": 70, "api_key": "sk-secret-12345678"}})
        assert upd.status_code == 200
        llm_pub = upd.json()["config"]["llm"]
        assert llm_pub["chunk_size"] == 70
        assert llm_pub["has_api_key"] is True
        assert llm_pub["api_key"] == ""
        assert "secret" not in llm_pub["api_key_masked"]

        # Multi-provider pool creation & independent API key preservation
        mp_upd = client.put(
            "/api/settings",
            json={
                "llm": {
                    "active_provider_id": "p_glm",
                    "pass1_provider_id": "p_ms",
                    "fallback_enabled": True,
                    "providers": [
                        {
                            "id": "p_glm",
                            "name": "智谱免费",
                            "enabled": True,
                            "provider": "openai_compatible",
                            "base_url": "https://open.bigmodel.cn/api/paas/v4",
                            "api_key": "glm-secret-11112222",
                            "glossary_model": "glm-4.7-flash",
                            "translate_model": "glm-4.7-flash",
                            "max_concurrency": 1,
                            "priority": 10,
                        },
                        {
                            "id": "p_ms",
                            "name": "魔搭备用",
                            "enabled": True,
                            "provider": "openai_compatible",
                            "base_url": "https://api-inference.modelscope.cn/v1",
                            "api_key": "ms-secret-33334444",
                            "glossary_model": "Qwen/Qwen3.5-27B",
                            "translate_model": "Qwen/Qwen3.5-27B",
                            "max_concurrency": 2,
                            "priority": 20,
                        },
                    ],
                }
            },
        )
        assert mp_upd.status_code == 200
        mp_llm = mp_upd.json()["config"]["llm"]
        assert len(mp_llm["providers"]) == 2
        assert mp_llm["providers"][0]["has_api_key"] is True
        assert mp_llm["providers"][0]["api_key"] == ""
        assert mp_llm["providers"][1]["has_api_key"] is True
        assert mp_llm["providers"][1]["api_key"] == ""
        assert mp_llm["has_any_ready_provider"] is True

        # Updating provider list with blank api_key must preserve saved keys for every provider
        mp_upd2 = client.put(
            "/api/settings",
            json={
                "llm": {
                    "providers": [
                        {
                            "id": "p_glm",
                            "name": "智谱免费",
                            "enabled": True,
                            "provider": "openai_compatible",
                            "base_url": "https://open.bigmodel.cn/api/paas/v4",
                            "api_key": "",
                            "glossary_model": "glm-4.7-flash",
                            "translate_model": "glm-4.7-flash",
                            "max_concurrency": 1,
                            "priority": 10,
                        },
                        {
                            "id": "p_ms",
                            "name": "魔搭备用",
                            "enabled": True,
                            "provider": "openai_compatible",
                            "base_url": "https://api-inference.modelscope.cn/v1",
                            "api_key": "",
                            "glossary_model": "Qwen/Qwen3.5-27B",
                            "translate_model": "Qwen/Qwen3.5-27B",
                            "max_concurrency": 3,
                            "priority": 20,
                        },
                    ],
                }
            },
        )
        assert mp_upd2.status_code == 200
        mp_llm2 = mp_upd2.json()["config"]["llm"]
        assert mp_llm2["providers"][0]["has_api_key"] is True
        assert mp_llm2["providers"][1]["has_api_key"] is True
        assert mp_llm2["providers"][1]["max_concurrency"] == 3

        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        ids = {m["id"] for m in models_resp.json()["models"]}
        assert {"silero-vad", "sensevoice-int8", "whisper-small"}.issubset(ids)
