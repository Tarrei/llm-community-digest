"""Configuration management for the vLLM & SGLang CUDA PR digest pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


DEFAULT_REPOS = ("vllm-project/vllm", "sgl-project/sglang")
DEFAULT_RELEASE_REPOS = ("vllm-project/vllm",)
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEZONE = "Asia/Shanghai"
DEFAULT_MAX_ITEMS_PER_REPO = 40


def resolve_auto_lookback_hours(now_local: datetime) -> int:
    """Compute seamless lookback window for a Mon/Wed/Fri 10:30 AM schedule.

    - Monday    (weekday == 0): Fri 10:30 -> Mon 10:30 (3 days = 72h)
    - Wednesday (weekday == 2): Mon 10:30 -> Wed 10:30 (2 days = 48h)
    - Friday    (weekday == 4): Wed 10:30 -> Fri 10:30 (2 days = 48h)
    - Other days (manual runs): default to 48h (2 days)
    """
    if now_local.weekday() == 0:  # Monday
        return 72
    return 48


@dataclass(frozen=True)
class DigestConfig:
    """Runtime settings loaded from environment variables and CLI overrides."""

    repos: tuple[str, ...] = field(default_factory=lambda: DEFAULT_REPOS)
    lookback_hours: int = 48
    max_items_per_repo: int = DEFAULT_MAX_ITEMS_PER_REPO
    include_rfc: bool = False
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
        include_rfc: bool | None = None,
        now_utc: datetime | None = None,
    ) -> DigestConfig:
        raw_repos = os.getenv("TARGET_REPOS", "").strip()
        if raw_repos:
            repos = tuple(r.strip() for r in raw_repos.split(",") if r.strip())
        else:
            repos = DEFAULT_REPOS

        tz_name = (os.getenv("DIGEST_TIMEZONE") or DEFAULT_TIMEZONE).strip()
        current_local = (now_utc or datetime.now(timezone.utc)).astimezone(ZoneInfo(tz_name))

        env_hours = os.getenv("LOOKBACK_HOURS", "").strip().lower()
        if lookback_hours is not None:
            hours = lookback_hours
        elif env_hours and env_hours != "auto":
            hours = int(env_hours)
        else:
            hours = resolve_auto_lookback_hours(current_local)

        max_items = (
            max_items_per_repo
            if max_items_per_repo is not None
            else int(os.getenv("MAX_ITEMS_PER_REPO", str(DEFAULT_MAX_ITEMS_PER_REPO)))
        )

        rfc_flag = (
            include_rfc
            if include_rfc is not None
            else os.getenv("INCLUDE_RFC", "false").strip().lower() in {"1", "true", "yes"}
        )

        return cls(
            repos=repos,
            lookback_hours=max(1, hours),
            max_items_per_repo=max(5, max_items),
            include_rfc=rfc_flag,
            github_token=os.getenv("GITHUB_TOKEN") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            gemini_model=(os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
            feishu_webhook_url=(os.getenv("FEISHU_WEBHOOK_URL") or "").strip() or None,
            feishu_webhook_secret=(os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None,
            timezone=tz_name,
            skip_empty=os.getenv("SKIP_EMPTY", "false").strip().lower() in {"1", "true", "yes"},
        )
