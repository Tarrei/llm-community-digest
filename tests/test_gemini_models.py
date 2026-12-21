"""Unit tests for dynamic Gemini model discovery, capability ranking, and fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from digest.gemini_models import (
    STATIC_FALLBACK_MODELS,
    discover_best_models,
    generate_content_with_best_model,
    rank_discovered_models,
)


def _fake_model(
    name: str,
    *,
    in_lim: int = 1_048_576,
    out_lim: int = 65_536,
    thinking: bool = True,
    actions: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        display_name=name,
        input_token_limit=in_lim,
        output_token_limit=out_lim,
        thinking=thinking,
        supported_actions=actions if actions is not None else ["generateContent"],
    )


def test_rank_discovered_models_filters_and_prefers_strongest() -> None:
    catalog = [
        _fake_model("models/text-embedding-004", actions=["embedContent"]),
        _fake_model("models/imagen-3.0-generate-002", actions=["predict"]),
        _fake_model("models/gemini-2.5-flash-tts"),
        _fake_model("models/gemini-2.5-flash-image"),
        _fake_model("models/gemma-3-27b-it"),
        _fake_model("models/gemini-3.5-flash-lite", thinking=False),
        _fake_model("models/gemini-3.8-flash"),
        _fake_model("models/gemini-3.8-flash-001"),
        _fake_model("models/gemini-4-hydrogen"),
        _fake_model("models/gemini-helium"),
        _fake_model("models/gemini-4-carbon"),
        _fake_model("models/gemini-4-neon"),
        _fake_model("models/gemini-3.8-pro"),
        _fake_model("models/gemini-5-pro"),
    ]

    ranked = rank_discovered_models(catalog, preferred_model="auto", max_candidates=12)

    # Non-text / non-gemini models excluded
    assert all(m.startswith("gemini-") for m in ranked)
    assert not any("embedding" in m or "tts" in m or "image" in m for m in ranked)
    # Pinned -001 duplicate collapsed when canonical alias is present
    assert "gemini-3.8-flash" in ranked
    assert "gemini-3.8-flash-001" not in ranked

    # Strongest generation & tier comes first
    assert ranked[0] == "gemini-5-pro"
    assert ranked[1] == "gemini-4-neon"
    assert ranked.index("gemini-4-carbon") < ranked.index("gemini-helium")
    assert ranked.index("gemini-helium") < ranked.index("gemini-3.8-flash")
    assert ranked.index("gemini-3.8-flash") < ranked.index("gemini-3.5-flash-lite")


def test_rank_discovered_models_respects_explicit_preference_first() -> None:
    catalog = [
        _fake_model("models/gemini-4-neon"),
        _fake_model("models/gemini-helium"),
    ]
    ranked = rank_discovered_models(catalog, preferred_model="gemini-helium")
    assert ranked == ["gemini-helium", "gemini-4-neon"]


def test_discover_best_models_falls_back_when_list_fails() -> None:
    client = MagicMock()
    client.models.list.side_effect = RuntimeError("network blip")
    ranked = discover_best_models(client, preferred_model="auto")
    assert ranked[:3] == list(STATIC_FALLBACK_MODELS[:3])


def test_generate_with_best_model_skips_zero_quota_and_uses_next_best() -> None:
    catalog = [
        _fake_model("models/gemini-4-neon"),
        _fake_model("models/gemini-helium"),
        _fake_model("models/gemini-3.8-flash"),
    ]
    called_models: list[str] = []

    def fake_generate(*, model: str, contents: str, config: object) -> SimpleNamespace:
        called_models.append(model)
        if model == "gemini-4-neon":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: free_tier quota limit: 0 for gemini-4-neon")
        return SimpleNamespace(text="<<<BRIEF_START>>>OK<<<BRIEF_END>>>")

    fake_client = MagicMock()
    fake_client.models.list.return_value = catalog
    fake_client.models.generate_content.side_effect = fake_generate

    with patch("google.genai.Client", return_value=fake_client):
        text, used = generate_content_with_best_model(
            api_key="fake-key",
            system_instruction="sys",
            user_prompt="prompt",
            preferred_model="auto",
            max_retries_per_model=2,
        )

    # Zero-quota model skipped immediately (called only once, no wasted retry)
    assert called_models == ["gemini-4-neon", "gemini-helium"]
    assert used == "gemini-helium"
    assert "OK" in text


def test_generate_with_best_model_fails_fast_on_invalid_key() -> None:
    fake_client = MagicMock()
    fake_client.models.list.return_value = [_fake_model("models/gemini-helium")]
    fake_client.models.generate_content.side_effect = RuntimeError("401 API_KEY_INVALID")

    with patch("google.genai.Client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="rejected request"):
            generate_content_with_best_model(
                api_key="bad-key",
                system_instruction="sys",
                user_prompt="prompt",
            )
