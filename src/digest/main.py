"""CLI entrypoint for the vLLM & SGLang daily community digest."""

from __future__ import annotations

import argparse
import json
import logging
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
        description="Fetch vLLM & SGLang PRs/RFCs, summarize with Gemini, and push to Feishu.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Lookback window in hours (default: auto — 120h on Wed, 48h on Fri, 72h otherwise).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Max candidate items per repo (overrides MAX_ITEMS_PER_REPO, default 40).",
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
        type=Path,
        default=None,
        help="Optional path to save the generated Markdown digest.",
    )
    parser.add_argument(
        "--dump-card-json",
        type=Path,
        default=None,
        help="Optional path to save the generated Feishu card JSON payloads.",
    )
    return parser.parse_args(argv)


def build_footer(repos: tuple[str, ...], date_label: str, model_label: str) -> str:
    links = " · ".join(
        f"[{repo.split('/')[-1]} PRs](https://github.com/{repo}/pulls)" for repo in repos
    )
    return f"数据来源：{links}  |  生成日期：{date_label}（{model_label}）"


def run_pipeline(args: argparse.Namespace) -> int:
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
            now=now_utc,
        )
        items_by_repo[repo] = items
        logger.info("Collected %d high-signal items from %s", len(items), repo)

    total_items = sum(len(v) for v in items_by_repo.values())
    if total_items == 0 and config.skip_empty:
        logger.info("No items found and SKIP_EMPTY=true; skipping summary and push.")
        return 0

    use_llm = not args.no_llm
    digest_md = summarize_repos(
        items_by_repo,
        date_label=date_label,
        lookback_hours=config.lookback_hours,
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        use_llm=use_llm,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(digest_md + "\n", encoding="utf-8")
        logger.info("Saved Markdown digest to %s", args.output)

    counts_summary = " · ".join(
        f"{repo.split('/')[-1]} {len(items)} 条" for repo, items in items_by_repo.items()
    )
    window_label = (
        f"近 {config.lookback_hours // 24} 天"
        if config.lookback_hours % 24 == 0
        else f"近 {config.lookback_hours}h"
    )
    title = f"vLLM & SGLang 社区优化精选 · {date_label} ({weekday_cn})"
    subtitle = f"{window_label} ({config.lookback_hours}h) · {counts_summary}"
    model_label = config.gemini_model if (use_llm and config.gemini_api_key) else "规则汇总"
    footer = build_footer(config.repos, date_label, model_label)

    pusher = FeishuPusher(
        webhook_url=config.feishu_webhook_url or "https://example.invalid/dry-run",
        secret=config.feishu_webhook_secret,
    )
    cards = pusher.build_cards(
        title=title,
        subtitle=subtitle,
        markdown_content=digest_md,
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
        print(digest_md)
        return 0

    if not config.feishu_webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set. Set it or pass --dry-run.")
        return 2

    pusher.send_digest(
        title=title,
        subtitle=subtitle,
        markdown_content=digest_md,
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
