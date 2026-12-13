"""Account catalogs must reflect the plan behind each credential."""
import io

import pytest

from hermes_cli import auth, models, urllib_security
from providers import get_provider_profile


@pytest.mark.parametrize(("provider", "base"), [
    ("kimi-coding", "https://api.kimi.com/coding"),
    ("minimax", "https://api.minimax.io/anthropic"),
])
def test_anthropic_plan_discovery(monkeypatch, provider, base):
    profile = get_provider_profile(provider)
    requests = []

    def catalog(request, **kwargs):
        requests.append((request.full_url, request.get_header("Accept-encoding", "identity")))
        return io.BytesIO(b'{"data":[{"id":"plan-chat"}]}')

    monkeypatch.setattr(urllib_security, "open_credentialed_url", catalog)
    assert profile.fetch_models(api_key="test", base_url=base) == ["plan-chat"]
    assert requests == [(base + "/v1/models", "identity")]


@pytest.mark.parametrize(("provider", "base"), [
    ("xiaomi", "https://token-plan-sgp.xiaomimimo.com/v1"),
    ("zai", "https://api.z.ai/api/coding/paas/v4"),
])
def test_plan_catalog_excludes_curated_and_speech(monkeypatch, provider, base):
    live = ["plan-chat"]
    if provider == "xiaomi":
        live.extend(["mimo-test-asr", "mimo-test-tts", "mimo-test-tts-voiceclone"])
    profile = get_provider_profile(provider)
    monkeypatch.setattr(type(profile), "fetch_models", lambda *args, **kwargs: live)
    assert models.probe_profile_catalog(provider, profile, "test", base) == ["plan-chat"]


@pytest.mark.parametrize(("provider", "base"), [
    ("xai-oauth", "https://cli-chat-proxy.grok.com/v1"),
    ("minimax-oauth", "https://api.minimax.io/anthropic/v1"),
])
def test_oauth_catalog_uses_plan_token(monkeypatch, provider, base):
    state = ({"tokens": {"access_token": "test"}} if provider == "xai-oauth" else
             {"access_token": "test", "inference_base_url": "https://api.minimax.io/anthropic"})
    monkeypatch.setattr(auth, "get_provider_auth_state", lambda slug: state if slug == provider else None)
    calls = []

    def fetch(key, url, **kwargs):
        calls.append((key, url))
        return ["plan-chat"]

    monkeypatch.setattr(models, "fetch_api_models", fetch)
    assert models.provider_model_ids(provider) == ["plan-chat"]
    assert calls == [("test", base)]


def test_gemini_retired_preview_does_not_return_from_curated_catalog(monkeypatch):
    from agent import models_dev
    monkeypatch.setattr(models_dev, "list_agentic_models", lambda provider: ["gemini-3-pro-preview", "current"])
    assert models._merge_with_models_dev("gemini", ["gemini-3-pro-preview"]) == ["current"]


@pytest.mark.parametrize("provider", ["minimax-oauth", "xai-oauth"])
def test_custom_routes_never_receive_plan_token(monkeypatch, provider):
    from hermes_cli import auth_xai
    custom = "https://custom.invalid/v1"
    state = {"access_token": "test", "tokens": {"access_token": "test"}, "inference_base_url": custom}
    monkeypatch.setattr(auth, "get_provider_auth_state", lambda slug: state)
    monkeypatch.setattr(auth_xai, "_xai_oauth_inference_base_url", lambda: custom)
    monkeypatch.setattr(models, "fetch_api_models", lambda *a, **kw: pytest.fail("unexpected request"))
    assert models._plan_oauth_catalog(provider, False) is None
