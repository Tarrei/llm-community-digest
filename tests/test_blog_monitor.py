"""Unit tests for the vLLM & SGLang/LMSYS official blog monitor."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest

from digest.blog_monitor import (
    DEFAULT_BLOG_SOURCES,
    SKIP_PUSH_SENTINEL,
    BlogArticle,
    BlogEntry,
    BlogSource,
    build_blog_card_spec,
    build_fallback_blog_digest,
    detect_new_blog_entries,
    is_non_tech_blog,
    parse_article_html,
    parse_sitemap_entries,
    summarize_blogs,
)
from digest.feishu import FeishuPusher


SAMPLE_SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://vllm.ai</loc>
    <lastmod>2026-12-19T00:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://vllm.ai/blog/tags/rocm</loc>
    <lastmod>2026-12-18T00:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41</loc>
    <lastmod>2026-12-18T00:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://vllm.ai/blog/2026-12-18-vllm-ascend-eplb</loc>
    <lastmod>2026-12-18T00:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://vllm.ai/blog/2024-09-05-perf-update</loc>
    <lastmod>2024-09-05T00:00:00Z</lastmod>
  </url>
</urlset>
"""

SAMPLE_ARTICLE_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>Efficient GLM-5.3-Flash-MXFP4 Serving on H200 - LMSYS Org</title>
  <meta property="og:title" content="Efficient GLM-5.3-Flash-MXFP4 Serving on H200"/>
  <meta property="og:description" content="MXFP4 achieves 1.8x decode throughput on H200."/>
</head>
<body>
  <nav>Home Blog Docs</nav>
  <article>
    <h1>Efficient GLM-5.3-Flash-MXFP4 Serving on H200</h1>
    <p>We optimize MoE kernels with fused MXFP4 GEMM achieving +42% throughput.</p>
    <script>console.log("ignore me");</script>
    <table><tr><th>Mode</th><th>Throughput</th></tr><tr><td>MXFP4</td><td>1.8x</td></tr></table>
  </article>
  <footer>Copyright LMSYS</footer>
</body>
</html>
"""


def test_parse_sitemap_entries_filters_tags_and_sorts() -> None:
    src = DEFAULT_BLOG_SOURCES[0]
    entries = parse_sitemap_entries(SAMPLE_SITEMAP, src)
    assert len(entries) == 3
    assert entries[0].published_date == "2026-12-18"
    assert entries[-1].published_date == "2024-09-05"
    assert all("/blog/tags/" not in e.url for e in entries)


def test_parse_article_html_extracts_clean_text() -> None:
    entry = BlogEntry(
        source_key="sglang",
        source_name="SGLang / LMSYS 官方博客",
        url="https://www.lmsys.org/blog/2026-12-16-glm53-mxfp4-h200",
        slug="glm53-mxfp4-h200",
        published_date="2026-12-16",
    )
    article = parse_article_html(entry, SAMPLE_ARTICLE_HTML)
    assert article.title == "Efficient GLM-5.3-Flash-MXFP4 Serving on H200"
    assert "1.8x" in article.description
    assert "fused MXFP4 GEMM" in article.content_text
    assert "ignore me" not in article.content_text
    assert "Home Blog Docs" not in article.content_text
    assert "Copyright LMSYS" not in article.content_text


@pytest.mark.parametrize(
    ("slug", "title", "expected_skip"),
    [
        # NVIDIA / hardware-agnostic technical blogs -> KEEP
        ("zero-mismatch-gb200-h200-deepseek-v41", "Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs", False),
        ("glm53-mxfp4-h200", "Efficient GLM-5.3-Flash-MXFP4 Serving on H200", False),
        ("cov-eplb-expert-load-balancing", "CoV-EPLB: Dynamic Expert Load Balancing for MoE", False),
        ("humming-sglang", "Humming: Fused Mixed-Precision Kernels in SGLang", False),
        # Cross-platform technical blogs (Ascend / AMD / Intel / Neuron) -> KEEP so CUDA-usable techniques are extracted
        ("vllm-ascend-eplb", "vLLM Ascend EPLB Optimization", False),
        ("kimi-k31-pro-di-mi355x", "Serving Kimi on AMD Instinct MI355X", False),
        ("zero-mismatch-gpu-atlas950-deepseek-v41", "Zero-Mismatch GPU + Atlas 950", False),
        ("sglang-intel", "SGLang on Intel Gaudi and Xeon", False),
        # Purely non-technical community/event recaps -> SKIP
        ("sglang-summit-recap", "SGLang Summit 2026 Recap", True),
        ("vllm-meetup-recap", "vLLM Community Meetup Recap", True),
        ("we-are-hiring", "Join Our Team at vLLM", True),
    ],
)
def test_blog_event_filter_keeps_cross_platform_tech(slug: str, title: str, expected_skip: bool) -> None:
    skip, _ = is_non_tech_blog(slug=slug, title=title)
    assert skip is expected_skip


def test_detect_new_blog_entries_baseline_and_incremental() -> None:
    src = BlogSource(key="vllm", name="vLLM 官方博客", sitemap_url="https://blog.vllm.ai/sitemap.xml")
    entries = parse_sitemap_entries(SAMPLE_SITEMAP, src)
    today = date(2026, 12, 21)

    # First run with empty state: baseline only, no alerts
    new_init, state1 = detect_new_blog_entries({"vllm": entries}, {}, today=today)
    assert new_init == []
    assert "vllm" in state1
    assert len(state1["vllm"]["seen_urls"]) == 3

    # Second run with a brand-new post + an unseen very old post (beyond 45d lookback)
    brand_new = BlogEntry(
        source_key="vllm",
        source_name="vLLM 官方博客",
        url="https://vllm.ai/blog/2026-12-21-flashinfer-fp4",
        slug="flashinfer-fp4",
        published_date="2026-12-21",
    )
    old_unseen = BlogEntry(
        source_key="vllm",
        source_name="vLLM 官方博客",
        url="https://vllm.ai/blog/2023-06-20-vllm",
        slug="vllm",
        published_date="2023-06-20",
    )
    new_inc, state2 = detect_new_blog_entries(
        {"vllm": [brand_new, *entries, old_unseen]},
        state1,
        today=today,
        lookback_days=45,
    )
    assert [e.url for e in new_inc] == [brand_new.url]
    assert brand_new.url in state2["vllm"]["seen_urls"]


def test_detect_force_latest_skips_event_recaps_but_keeps_cross_platform_tech() -> None:
    src = BlogSource(key="vllm", name="vLLM 官方博客", sitemap_url="https://blog.vllm.ai/sitemap.xml")
    entries = [
        BlogEntry(
            source_key="vllm",
            source_name=src.name,
            url="https://vllm.ai/blog/2026-12-21-vllm-summit-recap",
            slug="vllm-summit-recap",
            published_date="2026-12-21",
        ),
        BlogEntry(
            source_key="vllm",
            source_name=src.name,
            url="https://vllm.ai/blog/2026-12-20-vllm-ascend-eplb",
            slug="vllm-ascend-eplb",
            published_date="2026-12-20",
        ),
    ]
    picked, _ = detect_new_blog_entries(
        {"vllm": entries},
        {"vllm": {"seen_urls": [e.url for e in entries]}},
        today=date(2026, 12, 21),
        force_latest_per_source=1,
    )
    assert len(picked) == 1
    assert picked[0].slug == "vllm-ascend-eplb"


def test_summarize_blogs_honors_skip_push_sentinel() -> None:
    art = BlogArticle(
        source_key="vllm",
        source_name="vLLM 官方博客",
        url="https://vllm.ai/blog/2026-12-22-vendor-driver-setup",
        slug="vendor-driver-setup",
        published_date="2026-12-22",
        title="Vendor Driver Installation Guide",
        description="Driver setup steps only.",
        content_text="Run apt install vendor-driver.",
    )
    with patch(
        "digest.gemini_models.generate_content_with_best_model",
        return_value=(SKIP_PUSH_SENTINEL, "gemini-helium"),
    ):
        res = summarize_blogs([art], date_label="2026-12-22", api_key="fake-key", use_llm=True)
    assert res.brief_md == ""
    assert res.detail_md == ""
    assert res.model_used == "gemini-helium"


def test_fallback_blog_digest_and_purple_feishu_card() -> None:
    art = BlogArticle(
        source_key="sglang",
        source_name="SGLang / LMSYS 官方博客",
        url="https://www.lmsys.org/blog/2026-12-16-glm53-mxfp4-h200",
        slug="glm53-mxfp4-h200",
        published_date="2026-12-16",
        title="Efficient GLM-5.3-Flash-MXFP4 Serving on H200",
        description="MXFP4 achieves 1.8x throughput on H200.",
        content_text="Detailed kernel fusion achieving 1.8x decode speedup.",
    )
    res = build_fallback_blog_digest([art], date_label="2026-12-21")
    assert "1.8x" in res.brief_md
    assert "<font color='red'>**1.8x**</font>" in res.brief_md

    spec = build_blog_card_spec(
        [art],
        res,
        date_label="2026-12-21",
        detail_url="https://github.com/Tarrei/llm-community-digest/blob/main/reports/blogs/2026-12-21-1030.md",
    )
    assert spec["template"] == "purple"
    assert "聚焦 CUDA 可用技术" in spec["subtitle"]
    assert "不限原文平台" in spec["footer_markdown"]

    pusher = FeishuPusher("https://example.invalid/hook")
    cards = pusher.build_cards(
        title=spec["title"],
        subtitle=spec["subtitle"],
        markdown_content=spec["markdown_content"],
        detail_url=spec["detail_url"],
        detail_link_label=spec["detail_link_label"],
        footer_markdown=spec["footer_markdown"],
        template=spec["template"],
    )
    assert len(cards) == 1
    assert cards[0]["card"]["header"]["template"] == "purple"
    assert "CUDA 可用技术拆解" in cards[0]["card"]["body"]["elements"][2]["content"]
