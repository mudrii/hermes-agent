"""Subscribed plan catalog helpers kept outside hermes_cli.models."""

from __future__ import annotations

import logging
import re
from typing import Callable, Optional

logger = logging.getLogger(__name__)
_XIAOMI_SPEECH_RE = re.compile(r"-(?:tts|asr)(?:-|$)", re.IGNORECASE)


def merge_with_models_dev(provider: str, curated: list[str]) -> list[str]:
    """models.dev entries first (their order), then curated-only extras, case-insensitively deduped
    while preserving curated casing. Curated unchanged when models.dev is unreachable/empty."""
    from hermes_cli.models import _merge_unique

    try:
        from agent.models_dev import list_agentic_models

        mdev = list_agentic_models(provider)
    except Exception:
        logger.debug("models.dev lookup failed for %s", provider, exc_info=True)
        mdev = []
    merged = _merge_unique(_merge_unique([], mdev), curated) if mdev else list(curated)
    # The Google plugin still lists the retired 3.0 preview, whose generateContent returns 404.
    if provider == "gemini":
        return [mid for mid in merged if mid != "gemini-3-pro-preview"]
    return merged


def plan_oauth_catalog(normalized: str, force_refresh: bool) -> Optional[list[str]]:
    """Read the native plan catalog without refreshing credentials or probing custom hosts."""
    del force_refresh
    from hermes_cli import auth, auth_xai, models

    state = auth.get_provider_auth_state(normalized) or {}
    if normalized == "xai-oauth":
        base = auth_xai._xai_oauth_inference_base_url().rstrip("/")
        if base != auth_xai.DEFAULT_XAI_OAUTH_BASE_URL:
            return None
        token = (state.get("tokens") or {}).get("access_token")
        headers = auth_xai.xai_grok_proxy_headers_for(base)
    else:
        base = "https://api.minimax.io/anthropic"
        if (state.get("inference_base_url") or "").rstrip("/") != base:
            return None
        base += "/v1"
        token = state.get("access_token")
        headers = None
    return (models.fetch_api_models(token, base, headers=headers) or None) if token else None


def resolve_plan_profile_catalog(
    normalized: str,
    base_url: Optional[str],
    live: Optional[list[str]],
    fallback: Callable[[], Optional[list[str]]],
) -> Optional[list[str]]:
    """Return the subscribed subset directly for plan endpoints, else merge as usual."""
    endpoint = (base_url or "").rstrip("/")
    if live and normalized == "xiaomi" and endpoint == "https://token-plan-sgp.xiaomimimo.com/v1":
        return [mid for mid in live if not _XIAOMI_SPEECH_RE.search(mid)]
    if live and normalized == "zai" and endpoint == "https://api.z.ai/api/coding/paas/v4":
        return live
    return fallback()
