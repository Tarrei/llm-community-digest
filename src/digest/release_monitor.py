"""Daily GitHub Release monitor for vLLM & SGLang with Feishu Card 2.0 notifications."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from digest.config import DEFAULT_RELEASE_REPOS, DEFAULT_TIMEZONE
from digest.feishu import FeishuPusher, build_feishu_card_payload
from digest.github_fetcher import GITHUB_API_BASE

logger = logging.getLogger("release_monitor")

DEFAULT_STATE_PATH = Path("state/releases.json")
MAX_SEEN_TAGS = 50
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
PERF_HIGHLIGHT_RE = re.compile(
    r"(?<![A-Za-z0-9_*])("
    r"[+-]?\d+(?:\.\d+)?%"
    r"|\d+(?:\.\d+)?[x×](?![A-Za-z0-9_])"
    r"|\d+(?:\.\d+)?\s*(?:ms|s|µs|us|GiB|GB)\s*(?:->|→|to)\s*\d+(?:\.\d+)?\s*(?:ms|s|µs|us|GiB|GB)"
    r")(?![*])",
)


@dataclass(frozen=True)
class ReleaseInfo:
    """Normalized GitHub release metadata."""

    repo: str
    release_id: int
    tag_name: str
    name: str
    url: str
    published_at: str
    prerelease: bool
    body: str

    @property
    def short_repo(self) -> str:
        return self.repo.split("/")[-1]


@dataclass(frozen=True)
class ReleaseUpdate:
    """Represents a newly detected release compared against persisted state."""

    release: ReleaseInfo
    previous_tag: str | None


def load_release_state(path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted release state JSON, returning empty dict if absent."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return raw


def save_release_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    """Persist release state JSON deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def format_published_time(published_at: str, tz_name: str = DEFAULT_TIMEZONE) -> str:
    """Format an ISO-8601 UTC timestamp in the target local timezone."""
    if not published_at:
        return "未知时间"
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        local_dt = dt.astimezone(ZoneInfo(tz_name))
        return local_dt.strftime("%Y-%m-%d %H:%M (北京时间)")
    except ValueError:
        return published_at


def extract_release_excerpt(body: str, max_chars: int = 900) -> str:
    """Clean up GitHub release notes into a concise Feishu-safe Markdown excerpt."""
    if not body:
        return "（本次发版未附带 Release Notes 正文，请点击下方链接查看完整变更。）"

    text = HTML_COMMENT_RE.sub("", body)
    # Remove raw HTML details/summary wrappers while keeping inner lines
    text = re.sub(r"</?(details|summary)[^>]*>", "", text, flags=re.IGNORECASE)
    lines = [line.rstrip() for line in text.splitlines()]

    # Drop contributor-only / full-changelog trailing boilerplate and redundant H1 title
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()
        if not kept and stripped.startswith("# "):
            continue
        if lower.startswith("## new contributors") or lower.startswith("### new contributors"):
            break
        if lower.startswith("**full changelog**"):
            continue
        kept.append(line)

    cleaned = MULTI_NEWLINE_RE.sub("\n\n", "\n".join(kept)).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."

    # Highlight explicit perf metrics in bold red for Feishu Card 2.0
    cleaned = PERF_HIGHLIGHT_RE.sub(r"<font color='red'>**\1**</font>", cleaned)
    return cleaned


class GitHubReleaseClient:
    """Fetches latest published releases from the GitHub REST API."""

    def __init__(
        self,
        token: str | None = None,
        timeout: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "llm-community-digest-release-monitor/0.1",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.session.headers.update(headers)

    def fetch_latest_release(
        self,
        repo: str,
        *,
        include_prerelease: bool = False,
    ) -> ReleaseInfo | None:
        """Return the latest non-draft release for a repository."""
        url = f"{GITHUB_API_BASE}/repos/{repo}/releases"
        params = {"per_page": 15}

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait_sec = 2 ** (attempt + 1)
                    logger.warning(
                        "GitHub releases API transient status %s for %s; retrying in %ds",
                        resp.status_code,
                        repo,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                resp.raise_for_status()
                releases = resp.json()
                return self._pick_latest(repo, releases, include_prerelease=include_prerelease)
            except requests.RequestException as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))

        raise RuntimeError(f"Failed to fetch releases for {repo}: {last_err}")

    @staticmethod
    def _pick_latest(
        repo: str,
        releases: list[dict[str, Any]],
        *,
        include_prerelease: bool,
    ) -> ReleaseInfo | None:
        candidates: list[dict[str, Any]] = []
        for rel in releases:
            if not isinstance(rel, dict):
                continue
            if rel.get("draft"):
                continue
            if not include_prerelease and rel.get("prerelease"):
                continue
            if not rel.get("tag_name") or not rel.get("html_url"):
                continue
            candidates.append(rel)

        if not candidates:
            return None

        # Sort by published_at descending (fallback created_at) so backport ordering is deterministic
        candidates.sort(
            key=lambda r: (r.get("published_at") or r.get("created_at") or ""),
            reverse=True,
        )
        top = candidates[0]
        tag = str(top["tag_name"]).strip()
        return ReleaseInfo(
            repo=repo,
            release_id=int(top.get("id") or 0),
            tag_name=tag,
            name=(str(top.get("name") or "").strip() or tag),
            url=str(top["html_url"]).strip(),
            published_at=str(top.get("published_at") or top.get("created_at") or "").strip(),
            prerelease=bool(top.get("prerelease")),
            body=str(top.get("body") or ""),
        )


def detect_new_releases(
    latest_by_repo: dict[str, ReleaseInfo | None],
    state: dict[str, dict[str, Any]],
    *,
    notify_on_init: bool = False,
    force_notify: bool = False,
) -> tuple[list[ReleaseUpdate], dict[str, dict[str, Any]]]:
    """Compare fetched releases against stored state and return updates + next state."""
    updates: list[ReleaseUpdate] = []
    next_state: dict[str, dict[str, Any]] = {
        repo: dict(entry) for repo, entry in state.items()
    }

    for repo, rel in latest_by_repo.items():
        if rel is None:
            continue

        prev = state.get(repo)
        prev_tag = prev.get("latest_tag") if isinstance(prev, dict) else None
        prev_seen = list(prev.get("seen_tags", [])) if isinstance(prev, dict) else []
        if prev_tag and prev_tag not in prev_seen:
            prev_seen.insert(0, prev_tag)

        is_initial = prev is None
        is_unseen = rel.tag_name not in prev_seen

        if force_notify or (is_unseen and (not is_initial or notify_on_init)):
            updates.append(ReleaseUpdate(release=rel, previous_tag=prev_tag))

        merged_seen = [rel.tag_name] + [t for t in prev_seen if t != rel.tag_name]
        next_state[repo] = {
            "latest_id": rel.release_id,
            "latest_tag": rel.tag_name,
            "name": rel.name,
            "published_at": rel.published_at,
            "url": rel.url,
            "seen_tags": merged_seen[:MAX_SEEN_TAGS],
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    return updates, next_state


def build_release_alert_markdown(
    updates: list[ReleaseUpdate],
    *,
    tz_name: str = DEFAULT_TIMEZONE,
) -> tuple[str, str, str]:
    """Build Feishu Card title, subtitle, and Markdown body for new release alerts."""
    if len(updates) == 1:
        u = updates[0]
        repo_label = "vLLM" if "vllm" in u.release.repo.lower() else "SGLang" if "sglang" in u.release.repo.lower() else u.release.short_repo
        title = f"🎉 社区新版本发布：{repo_label} {u.release.tag_name}"
        if u.previous_tag and u.previous_tag != u.release.tag_name:
            subtitle = f"{u.release.repo} · {u.previous_tag} → {u.release.tag_name}"
        else:
            subtitle = f"{u.release.repo} · 最新稳定版本"
    else:
        tags_str = " / ".join(f"{u.release.short_repo} {u.release.tag_name}" for u in updates)
        title = f"🎉 社区新版本发布提醒：{tags_str}"
        subtitle = f"检测到 {len(updates)} 个仓库发布新版本"

    sections: list[str] = []
    for u in updates:
        rel = u.release
        repo_label = "vLLM" if "vllm" in rel.repo.lower() else "SGLang" if "sglang" in rel.repo.lower() else rel.short_repo
        badge = (
            "<text_tag color='purple'>PRE-RELEASE</text_tag>"
            if rel.prerelease
            else "<text_tag color='orange'>NEW RELEASE</text_tag>"
        )
        ver_str = (
            f"{u.previous_tag} → <font color='red'>**{rel.tag_name}**</font>"
            if u.previous_tag and u.previous_tag != rel.tag_name
            else f"<font color='red'>**{rel.tag_name}**</font>"
        )
        pub_str = format_published_time(rel.published_at, tz_name=tz_name)
        excerpt = extract_release_excerpt(rel.body, max_chars=750 if len(updates) == 1 else 450)

        links = [f"📦 **[查看完整 Release Notes →]({rel.url})**"]
        if u.previous_tag and u.previous_tag != rel.tag_name:
            compare_url = f"https://github.com/{rel.repo}/compare/{u.previous_tag}...{rel.tag_name}"
            links.append(f"🔍 [查看代码 Diff ({u.previous_tag}...{rel.tag_name})]({compare_url})")

        sections.append(
            "\n".join(
                [
                    f"### 🚀 {repo_label} {badge} {ver_str}",
                    f"- **发布时间**：{pub_str}",
                    f"- **版本名称**：{rel.name}",
                    "",
                    "**变更摘要**：",
                    excerpt,
                    "",
                    "  |  ".join(links),
                ]
            )
        )

    body = "\n\n---\n\n".join(sections)
    return title, subtitle, body


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check vLLM & SGLang latest GitHub releases and alert Feishu on new versions.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help="Path to persisted release state JSON (default: state/releases.json).",
    )
    parser.add_argument(
        "--include-prerelease",
        action="store_true",
        help="Include GitHub pre-releases (default: stable releases only).",
    )
    parser.add_argument(
        "--notify-on-init",
        action="store_true",
        help="Send notification even when state file has no prior record for a repo.",
    )
    parser.add_argument(
        "--force-notify",
        action="store_true",
        help="Force sending an alert for the current latest release(s) (useful for testing).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not post to Feishu webhook and do not overwrite state file.",
    )
    parser.add_argument(
        "--dump-card-json",
        type=Path,
        default=None,
        help="Optional path to save generated Feishu card JSON payload(s).",
    )
    return parser.parse_args(argv)


def run_monitor(args: argparse.Namespace) -> int:
    raw_repos = (os.getenv("RELEASE_REPOS") or os.getenv("TARGET_REPOS") or "").strip()
    repos = (
        tuple(r.strip() for r in raw_repos.split(",") if r.strip())
        if raw_repos
        else DEFAULT_RELEASE_REPOS
    )
    tz_name = (os.getenv("DIGEST_TIMEZONE") or DEFAULT_TIMEZONE).strip()
    github_token = os.getenv("GITHUB_TOKEN") or None
    webhook_url = (os.getenv("FEISHU_WEBHOOK_URL") or "").strip() or None
    webhook_secret = (os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None
    include_pre = args.include_prerelease or (
        os.getenv("INCLUDE_PRERELEASE", "false").strip().lower() in {"1", "true", "yes"}
    )

    state = load_release_state(args.state_file)
    client = GitHubReleaseClient(token=github_token)

    latest_by_repo: dict[str, ReleaseInfo | None] = {}
    for repo in repos:
        rel = client.fetch_latest_release(repo, include_prerelease=include_pre)
        latest_by_repo[repo] = rel
        if rel:
            logger.info("Latest release for %s: %s (published %s)", repo, rel.tag_name, rel.published_at)
        else:
            logger.info("No matching release found for %s", repo)

    updates, next_state = detect_new_releases(
        latest_by_repo,
        state,
        notify_on_init=args.notify_on_init,
        force_notify=args.force_notify,
    )

    if not updates:
        logger.info("No newer releases detected compared to %s.", args.state_file)
        if not args.dry_run and next_state != state:
            # Record baseline if state file was newly initialized
            if any(repo not in state for repo in next_state):
                save_release_state(args.state_file, next_state)
                logger.info("Initialized baseline release state at %s", args.state_file)
        return 0

    title, subtitle, body = build_release_alert_markdown(updates, tz_name=tz_name)
    footer = f"版本监控：{' · '.join(repos)}  |  检测时间：{datetime.now(ZoneInfo(tz_name)).strftime('%Y-%m-%d %H:%M')}"

    pusher = FeishuPusher(
        webhook_url=webhook_url or "https://example.invalid/dry-run",
        secret=webhook_secret,
    )
    if args.dump_card_json:
        cards = pusher.build_cards(
            title=title,
            subtitle=subtitle,
            markdown_content=body,
            footer_markdown=footer,
            template="orange",
        )
        args.dump_card_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_card_json.write_text(
            json.dumps(cards, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved release alert card JSON to %s", args.dump_card_json)

    if args.dry_run:
        logger.info("Dry-run enabled; detected %d release update(s), skipping Feishu push & state save.", len(updates))
        print(f"# {title}\n{subtitle}\n\n{body}")
        return 0

    if not webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set. Set it or pass --dry-run.")
        return 2

    pusher.send_digest(
        title=title,
        subtitle=subtitle,
        markdown_content=body,
        footer_markdown=footer,
        template="orange",
    )

    save_release_state(args.state_file, next_state)
    logger.info("Sent Feishu release alert for %d repo(s) and updated %s.", len(updates), args.state_file)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    return run_monitor(args)


if __name__ == "__main__":
    sys.exit(main())
