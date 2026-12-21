"""Configuration management for the community digest pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


DEFAULT_REPOS = ("vllm-project/vllm", "sgl-project/sglang")
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEZONE = "Asia/Shanghai"


@dataclass(frozen=True)
class DigestConfig:
    """Runtime settings loaded from environment variables and CLI overrides."""

    repos: tuple[str, ...] = field(default_factory=lambda: DEFAULT_REPOS)
    lookback_hours: int = 24
    max_items_per_repo: int = 35
    github_token: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    feishu_webhook_url: str | None = None
    feishu_webhook_secret: str | None = None
    timezone: str = DEFAULT_TIMEZONE
    skip_empty: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        lookback_hours: int | None = None,
        max_items_per_repo: int | None = None,
    ) -> DigestConfig:
        raw_repos = os.getenv("TARGET_REPOS", "").strip()
        if raw_repos:
            repos = tuple(r.strip() for r in raw_repos.split(",") if r.strip())
        else:
            repos = DEFAULT_REPOS

        hours = (
            lookback_hours
            if lookback_hours is not None
            else int(os.getenv("LOOKBACK_HOURS", "24"))
        )
        max_items = (
            max_items_per_repo
            if max_items_per_repo is not None
            else int(os.getenv("MAX_ITEMS_PER_REPO", "35"))
        )

        return cls(
            repos=repos,
            lookback_hours=max(1, hours),
            max_items_per_repo=max(5, max_items),
            github_token=os.getenv("GITHUB_TOKEN") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            gemini_model=(os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
            feishu_webhook_url=(os.getenv("FEISHU_WEBHOOK_URL") or "").strip() or None,
            feishu_webhook_secret=(os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None,
            timezone=(os.getenv("DIGEST_TIMEZONE") or DEFAULT_TIMEZONE).strip(),
            skip_empty=os.getenv("SKIP_EMPTY", "false").strip().lower() in {"1", "true", "yes"},
        )
