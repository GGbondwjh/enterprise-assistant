"""配置测试：默认值合法、参数约束生效。"""

from app.config import settings


def test_defaults():
    assert settings.deepseek_model == "deepseek-flash"
    assert settings.chat_url.endswith("/chat/completions")
    assert "/v1" not in settings.chat_url
    assert settings.chunk_size > settings.chunk_overlap


def test_validate_flags_missing_key(monkeypatch):
    from app.config import Settings

    s = Settings(deepseek_api_key="", chunk_overlap=80, chunk_size=500)
    problems = s.validate()
    assert any("DEEPSEEK_API_KEY" in p for p in problems)


def test_validate_flags_bad_overlap():
    from app.config import Settings

    s = Settings(chunk_size=100, chunk_overlap=100)
    assert any("CHUNK_OVERLAP" in p for p in s.validate())