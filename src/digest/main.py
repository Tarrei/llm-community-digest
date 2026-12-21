"""CLI entrypoint for the vLLM & SGLang community digest (brief card + detailed report)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from digest.config import DigestConfig
from digest.feishu import FeishuPusher
from digest.github_fetcher import CommunityItem, GitHubFetcher
from digest.summarizer import summarize_repos

logger = logging.getLogger("digest")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch vLLM & SGLang PRs/RFCs, generate ranked brief + detailed report, and push to Feishu.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Lookback window in hours (overrides LOOKBACK_HOURS, default 24).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Max candidate items per repo (overrides MAX_ITEMS_PER_REPO, default 45).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fetch and summarize without posting to Feishu webhook.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Gemini API and generate a rule-based summary.",
    )
    parser.add_argument(
        "--output",
        "--output-detail",
        dest="output_detail",
        type=Path,
        default=None,
        help="Optional path to save the full detailed Markdown report.",
    )
    parser.add_argument(
        "--output-brief",
        type=Path,
        default=None,
        help="Optional path to save the concise Feishu brief Markdown.",
    )
    parser.add_argument(
        "--report-url",
        type=str,
        default=None,
        help="Public/repo URL of the detailed report linked from the Feishu card.",
    )
    parser.add_argument(
        "--dump-card-json",
        type=Path,
        default=None,
        help="Optional path to save the generated Feishu card JSON payloads.",
    )
    parser.add_argument(
        "--dump-card-spec",
        type=Path,
        default=None,
        help="Optional path to save card spec JSON for deferred sending via --send-spec.",
    )
    parser.add_argument(
        "--send-spec",
        type=Path,
        default=None,
        help="Send a previously generated card spec JSON to Feishu with fresh signing and exit.",
    )
    return parser.parse_args(argv)


def build_footer(repos: tuple[str, ...], date_label: str, model_label: str) -> str:
    links = " · ".join(
        f"[{repo.split('/')[-1]} PRs](https://github.com/{repo}/pulls)" for repo in repos
    )
    return f"数据来源：{links}  |  生成日期：{date_label}（{model_label}）"


def resolve_report_url(explicit_url: str | None, output_detail: Path | None) -> str | None:
    """Resolve the clickable detailed report URL if provided or derivable in GitHub Actions."""
    if explicit_url:
        return explicit_url.strip() or None
    env_url = (os.getenv("REPORT_DETAIL_URL") or "").strip()
    if env_url:
        return env_url
    gh_repo = (os.getenv("GITHUB_REPOSITORY") or "").strip()
    if gh_repo and output_detail and not output_detail.is_absolute():
        rel_path = output_detail.as_posix().lstrip("./")
        return f"https://github.com/{gh_repo}/blob/main/{rel_path}"
    return None


def send_from_spec(spec_path: Path) -> int:
    """Send a saved card spec JSON to Feishu webhook with a fresh HMAC signature."""
    config = DigestConfig.from_env()
    if not config.feishu_webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set.")
        return 2

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("skipped"):
        logger.info("Card spec marked as skipped; nothing to send.")
        return 0

    pusher = FeishuPusher(
        webhook_url=config.feishu_webhook_url,
        secret=config.feishu_webhook_secret,
    )
    responses = pusher.send_digest(
        title=spec["title"],
        subtitle=spec["subtitle"],
        markdown_content=spec["markdown_content"],
        detail_url=spec.get("detail_url"),
        footer_markdown=spec.get("footer_markdown"),
    )
    logger.info("Successfully pushed %d Feishu card(s) from %s.", len(responses), spec_path)
    return 0


def run_pipeline(args: argparse.Namespace) -> int:
    if args.send_spec:
        return send_from_spec(args.send_spec)

    now_utc = datetime.now(timezone.utc)
    config = DigestConfig.from_env(
        lookback_hours=args.hours,
        max_items_per_repo=args.max_items,
        now_utc=now_utc,
    )

    local_tz = ZoneInfo(config.timezone)
    now_local = now_utc.astimezone(local_tz)
    date_label = now_local.strftime("%Y-%m-%d")
    weekday_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[now_local.weekday()]

    fetcher = GitHubFetcher(token=config.github_token)
    items_by_repo: dict[str, list[CommunityItem]] = {}
    for repo in config.repos:
        items = fetcher.fetch_repo_items(
            repo,
            lookback_hours=config.lookback_hours,
            max_items=config.max_items_per_repo,
            include_rfc=config.include_rfc,
            now=now_utc,
        )
        items_by_repo[repo] = items
        logger.info("Collected %d high-signal PRs from %s", len(items), repo)

    total_items = sum(len(v) for v in items_by_repo.values())
    if total_items == 0 and config.skip_empty:
        logger.info("No items found and SKIP_EMPTY=true; skipping summary and push.")
        if args.dump_card_spec:
            args.dump_card_spec.parent.mkdir(parents=True, exist_ok=True)
            args.dump_card_spec.write_text(json.dumps({"skipped": True}), encoding="utf-8")
        return 0

    use_llm = not args.no_llm
    digest_result = summarize_repos(
        items_by_repo,
        date_label=date_label,
        lookback_hours=config.lookback_hours,
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        use_llm=use_llm,
    )

    if args.output_detail:
        args.output_detail.parent.mkdir(parents=True, exist_ok=True)
        args.output_detail.write_text(digest_result.detail_md + "\n", encoding="utf-8")
        logger.info("Saved detailed Markdown report to %s", args.output_detail)

    if args.output_brief:
        args.output_brief.parent.mkdir(parents=True, exist_ok=True)
        args.output_brief.write_text(digest_result.brief_md + "\n", encoding="utf-8")
        logger.info("Saved brief Feishu Markdown to %s", args.output_brief)

    def _display_repo_name(repo: str) -> str:
        short = repo.split("/")[-1].lower()
        if short == "vllm":
            return "vLLM"
        if short == "sglang":
            return "SGLang"
        return repo.split("/")[-1]

    repo_title_prefix = " & ".join(_display_repo_name(r) for r in config.repos)
    counts_summary = " · ".join(
        f"{_display_repo_name(repo)} {len(items)} 条 PR" for repo, items in items_by_repo.items()
    )
    window_label = (
        f"近 {config.lookback_hours // 24} 天"
        if config.lookback_hours % 24 == 0
        else f"近 {config.lookback_hours}h"
    )
    title = f"{repo_title_prefix} CUDA PR 推理加速精选 · {date_label} ({weekday_cn})"
    subtitle = f"{window_label} ({config.lookback_hours}h) · 仅 CUDA 生态 PR · 按加速价值排序 · {counts_summary}"
    model_label = (
        digest_result.model_used
        or (config.gemini_model if (use_llm and config.gemini_api_key) else "规则汇总")
    )
    footer = build_footer(config.repos, date_label, model_label)
    detail_url = resolve_report_url(args.report_url, args.output_detail)

    card_spec = {
        "title": title,
        "subtitle": subtitle,
        "markdown_content": digest_result.brief_md,
        "detail_url": detail_url,
        "footer_markdown": footer,
    }
    if args.dump_card_spec:
        args.dump_card_spec.parent.mkdir(parents=True, exist_ok=True)
        args.dump_card_spec.write_text(
            json.dumps(card_spec, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved card spec to %s", args.dump_card_spec)

    pusher = FeishuPusher(
        webhook_url=config.feishu_webhook_url or "https://example.invalid/dry-run",
        secret=config.feishu_webhook_secret,
    )
    cards = pusher.build_cards(
        title=title,
        subtitle=subtitle,
        markdown_content=digest_result.brief_md,
        detail_url=detail_url,
        footer_markdown=footer,
    )

    if args.dump_card_json:
        args.dump_card_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_card_json.write_text(
            json.dumps(cards, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved %d Feishu card payload(s) to %s", len(cards), args.dump_card_json)

    if args.dry_run:
        logger.info("Dry-run enabled; skipping Feishu webhook POST (%d card(s) ready).", len(cards))
        print(digest_result.brief_md)
        return 0

    if not config.feishu_webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set. Set it or pass --dry-run.")
        return 2

    pusher.send_digest(
        title=title,
        subtitle=subtitle,
        markdown_content=digest_result.brief_md,
        detail_url=detail_url,
        footer_markdown=footer,
    )
    logger.info("Successfully pushed %d Feishu card(s).", len(cards))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
