"""Daily official blog monitor & CUDA-focused summarizer for vLLM and SGLang/LMSYS.

Tracks newly published technical blog posts via official sitemaps:
- vLLM Official Blog: https://blog.vllm.ai/sitemap.xml -> https://vllm.ai/blog/YYYY-MM-DD-<slug>
- SGLang / LMSYS Blog: https://lmsys.org/sitemap.xml -> https://www.lmsys.org/blog/YYYY-MM-DD-<slug>

Only fetches & summarizes newly published CUDA-ecosystem / general inference optimization posts
(skipping non-CUDA hardware spotlights and pure event recaps), generates a concise Feishu Card 2.0
(purple header) + a full Chinese Markdown deep-dive report committed to `reports/blogs/YYYY-MM-DD.md`,
and persists seen URLs in `state/blogs.json`.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import logging
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from digest.config import DEFAULT_GEMINI_MODEL, DEFAULT_TIMEZONE
from digest.feishu import FeishuPusher
from digest.summarizer import (
    DEFAULT_FALLBACK_MODELS,
    DigestResult,
    PERF_METRIC_RE,
    parse_dual_digest,
)

logger = logging.getLogger("blog_monitor")

DEFAULT_BLOG_STATE_PATH = Path("state/blogs.json")
MAX_SEEN_URLS = 500
DEFAULT_LOOKBACK_DAYS = 45
MAX_ARTICLE_CHARS = 16_000
MAX_NEW_ARTICLES_PER_RUN = 5
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
BLOG_URL_DATE_RE = re.compile(r"/blog/(\d{4}-\d{2}-\d{2})-([^/?#]+?)/?$")


@dataclass(frozen=True)
class BlogSource:
    """Configuration for an official community blog sitemap."""

    key: str
    name: str
    sitemap_url: str


DEFAULT_BLOG_SOURCES: tuple[BlogSource, ...] = (
    BlogSource(
        key="vllm",
        name="vLLM 官方博客",
        sitemap_url="https://blog.vllm.ai/sitemap.xml",
    ),
    BlogSource(
        key="sglang",
        name="SGLang / LMSYS 官方博客",
        sitemap_url="https://lmsys.org/sitemap.xml",
    ),
)

BLOG_SOURCES_BY_KEY: dict[str, BlogSource] = {s.key: s for s in DEFAULT_BLOG_SOURCES}

# Strict non-CUDA hardware patterns checked against blog URL slug, title, and description.
NON_CUDA_BLOG_RE = re.compile(
    r"(?i)(?:^|[\s\-_/:(\[,])(?:"
    r"rocm|mi300x?|mi325x?|mi350x?|mi355x?|mi250x?|radeon|instinct|aiter|gfx9\d+|gfx12\d+|amd\b"
    r"|ascend|vllm-ascend|atlas[\s\-]?950|atlas[\s\-]?800|cann\b|kunpeng|huawei\s+npu|\bnpu\b"
    r"|intel\b|gaudi\d?|habana|\bxpu\b|xeon|oneapi|onednn|arc\s+gpu"
    r"|google\s+tpu|cloud\s+tpu|vllm-tpu|tpu[\s\-]v\d|\btpu\b|ironwood"
    r"|apple\s+silicon|\bmps\b|\bmlx\b"
    r"|aws\s+neuron|\bneuron\b|trainium|inferentia|spyre|furiosa|tenstorrent|rebellions|\brbln\b"
    r")(?:$|[\s\-_/:)\],.])"
)

# Pure community event/announcement/recap patterns (dropped unless strong inference-tech signal).
NON_TECH_EVENT_RE = re.compile(
    r"(?i)(?:^|[\s\-_/:(\[,])(?:"
    r"summit[\s\-]recap|conference[\s\-]recap|meetup[\s\-]recap|hackathon|"
    r"office[\s\-]hours|call[\s\-]for[\s\-]papers|we(?:'re|\s+are)\s+hiring|"
    r"join\s+our\s+team|community[\s\-]meetup|sponsorship|announcing[\s\-]vllm[\s\-]conference"
    r")(?:$|[\s\-_/:)\],.])"
)

BLOG_SYSTEM_INSTRUCTION = """你是一位资深 AI 芯片与 CUDA 生态推理软件栈架构师，核心目标是**从 vLLM 与 SGLang / LMSYS 官方技术博客中提炼对我们芯片推理加速（CUDA 生态）最有借鉴价值的架构设计、算子优化、量化与系统工程实践**。
请根据提供的最新官方技术博客全文，按「芯片推理加速参考价值」从高到低排序，并一次性输出两个版本：
1. **精简速览版**（用于飞书紫色卡片群推送，一眼看清优先级、博客来源、适用模型、核心技术突破、量化性能收益与原文链接）
2. **完整中文深度解读报告**（用于 GitHub Markdown 归档，供工程师点击链接深入学习架构细节、Benchmark 表格与芯片落地评估）

---
### 【严格硬件范围红线 · 仅限 CUDA 生态与通用推理加速】
- **忽略纯非 CUDA 硬件专文**：若某篇博客核心内容是 AMD ROCm (MI300X/MI355X/Radeon)、华为昇腾 Ascend (Atlas 950/CANN/NPU)、Intel Gaudi/XPU/CPU、Google TPU、AWS Trainium 等非 CUDA 硬件适配或纯会议活动回顾，请跳过不纳入正文（若全部文章均不符合，明确说明今日无 CUDA 生态高价值新博客即可）。
- **重点提炼**：NVIDIA CUDA 生态（H20 / H100 / H200 / B200 / GB200 / Vera Rubin 等）与通用推理系统优化——包括但不限于：Attention/MoE/GEMM 底层算子、FP8/MXFP8/NVFP4/MXFP4 量化、投机解码（MTP/EAGLE/DFlash）、KV Cache/Paged/HiCache/Offload、PD 分离与专家并行（EP/EPLB/DeepEP）、RL Rollout 与推理一致性、长上下文/多模态/新架构 Day-0 加速、性能 Profiling 排障方法论等。

---
### 优先级分级标准
- **P0（必读 · 核心系统/算子/量化端到端突破）**：给出完整架构设计或底层算子/量化方案，并有显著实测吞吐/延迟/显存收益、可直接指导芯片推理软件栈优化的深度工程文。
- **P1（高价值借鉴 · 专项优化与最佳实践）**：针对特定模型/场景（如 MoE EPLB、PD 分离、RL Zero-Mismatch、Profiling 排障、特定 GPU 调优）的高质量工程实战。
- **P2（趋势跟踪）**：版本路线图、生态集成或探索性新范式（如扩散 LLM、生成式检索等）。

---
### 严格输出格式（必须包含以下两组起止标记，不要输出最外层 ```markdown 围栏）

<<<BRIEF_START>>>
（本段直接渲染在飞书 Card JSON 2.0 Markdown 中，总字数控制在 **500~1100 中文字** 以内，清晰耐读！）
- 开头用 1 句简短导语概括本次新发布的官方博客核心看点。
- 按优先级从高到低逐篇列出（编号 `1.` `2.` ...），每篇控制在 **4~5 行** 紧凑结构：
  - 首行：优先级标签 `<text_tag color='red'>P0</text_tag>` / `<text_tag color='orange'>P1</text_tag>` / `<text_tag color='blue'>P2</text_tag>` + `**[vLLM 博客]**` 或 `**[SGLang/LMSYS 博客]**` + 精炼中文标题 + `[阅读原文](URL)` + `<text_tag color='turquoise'>适用：...</text_tag>`
  - **核心优化**：2 条凝练要点，说清关键技术机制（算子/量化/调度/并行/通信/显存）以及为什么有效。
  - **实测收益**：凡原文给出明确量化性能数据（吞吐、延迟、TTFT/TPOT、显存、加速比、一致性指标），**必须**用 `<font color='red'>**具体收益数据**</font>` 加粗标红呈现！切勿编造原文未给出的数字。
  - **芯片借鉴**：一句话点出对自研芯片推理加速栈的可迁移方向。
- 不要在 BRIEF 段使用 Markdown 表格或除 `<font>` / `<text_tag>` 外的 HTML 标签。
<<<BRIEF_END>>>

<<<DETAIL_START>>>
（本段保存为标准 GitHub Markdown 文件 `reports/blogs/YYYY-MM-DD.md`，**不要使用 `<font>` 或 `<text_tag>` 标签**，使用标准 Markdown 标题、加粗、列表与表格！）
1. `# vLLM & SGLang 官方技术博客深度解读（YYYY-MM-DD）`
2. `## 📚 本期博客总览`：Markdown 表格（列：排名 | 优先级 | 来源 | 文章标题与原文链接 | 发布日期 | 适用主流模型 | 核心性能收益）。
3. `## 🔬 逐篇深度技术拆解`：按优先级顺序列出每篇博客，每篇包含：
   - 元信息（原文链接、发布日期、适用主流模型家族）
   - **背景与核心瓶颈**
   - **关键技术创新与实现原理**（分点详述算法、算子、量化精度、内存/通信布局、系统调度细节）
   - **实测 Benchmark 数据汇总**（如有数据，整理成简洁 Markdown 表格或加粗列表，严格忠于原文）
   - **自研芯片 CUDA 生态推理加速落地建议**（明确哪些可直接复用、哪些需做芯片特性适配或精度验证）
4. `## 🧭 总结与行动建议`：2~3 条面向团队的可执行跟进建议。
<<<DETAIL_END>>>

严禁编造任何原文链接、模型名或性能指标；所有数据必须严格忠实于输入的博客原文。
"""


@dataclass(frozen=True)
class BlogEntry:
    """A blog post URL discovered from an official sitemap."""

    source_key: str
    source_name: str
    url: str
    slug: str
    published_date: str  # YYYY-MM-DD
    lastmod: str = ""


@dataclass(frozen=True)
class BlogArticle:
    """Fetched and parsed official blog article ready for filtering & summarization."""

    source_key: str
    source_name: str
    url: str
    slug: str
    published_date: str
    title: str
    description: str
    content_text: str


class _ArticleHTMLParser(HTMLParser):
    """Lightweight stdlib HTML parser extracting title, meta description, and article text."""

    _SKIP_TAGS = {"script", "style", "svg", "noscript", "nav", "footer", "aside", "button"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "tr", "pre", "blockquote", "br", "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.og_title: str = ""
        self.og_description: str = ""
        self.meta_description: str = ""
        self.html_title_parts: list[str] = []
        self._in_title = False

        self._article_depth = 0
        self._main_depth = 0
        self._skip_depth = 0
        self._article_parts: list[str] = []
        self._main_parts: list[str] = []
        self._fallback_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag == "meta":
            prop = attr_map.get("property", "").lower()
            name = attr_map.get("name", "").lower()
            content = attr_map.get("content", "").strip()
            if prop == "og:title" and content and not self.og_title:
                self.og_title = content
            elif prop == "og:description" and content and not self.og_description:
                self.og_description = content
            elif name == "description" and content and not self.meta_description:
                self.meta_description = content
            return

        if tag == "title":
            self._in_title = True
            return

        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "article":
            self._article_depth += 1
        elif tag == "main":
            self._main_depth += 1

        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._append_text("\n")
        elif self._skip_depth == 0 and tag in {"td", "th"}:
            self._append_text(" | ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            return
        if tag in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "article":
            self._article_depth = max(0, self._article_depth - 1)
        elif tag == "main":
            self._main_depth = max(0, self._main_depth - 1)
        if self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._append_text("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.html_title_parts.append(data)
            return
        if self._skip_depth > 0:
            return
        if data:
            self._append_text(data)

    def _append_text(self, text: str) -> None:
        if self._article_depth > 0:
            self._article_parts.append(text)
        if self._main_depth > 0:
            self._main_parts.append(text)
        self._fallback_parts.append(text)

    def best_title(self) -> str:
        raw = self.og_title or "".join(self.html_title_parts).strip()
        raw = re.sub(r"\s*[|\-–]\s*(?:vLLM Blog|LMSYS Org)\s*$", "", raw, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", html_lib.unescape(raw)).strip()

    def best_description(self) -> str:
        raw = self.og_description or self.meta_description
        return re.sub(r"\s+", " ", html_lib.unescape(raw)).strip()

    def best_body_text(self, max_chars: int = MAX_ARTICLE_CHARS) -> str:
        raw_parts = self._article_parts or self._main_parts or self._fallback_parts
        raw = "".join(raw_parts)
        lines: list[str] = []
        for line in raw.splitlines():
            cleaned = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
            if cleaned:
                lines.append(cleaned)
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 30].rstrip() + "\n...(正文已截断)..."
        return text


def parse_sitemap_entries(xml_text: str, source: BlogSource) -> list[BlogEntry]:
    """Parse dated blog post entries from a standard sitemap.xml document."""
    root = ET.fromstring(xml_text)
    entries: list[BlogEntry] = []
    seen_in_doc: set[str] = set()

    for url_el in root.findall("sm:url", SITEMAP_NS):
        loc = (url_el.findtext("sm:loc", default="", namespaces=SITEMAP_NS) or "").strip()
        lastmod = (url_el.findtext("sm:lastmod", default="", namespaces=SITEMAP_NS) or "").strip()
        if not loc or "/blog/tags/" in loc:
            continue
        match = BLOG_URL_DATE_RE.search(loc)
        if not match:
            continue
        canonical_url = loc.rstrip("/")
        if canonical_url in seen_in_doc:
            continue
        seen_in_doc.add(canonical_url)
        pub_date, slug = match.group(1), match.group(2)
        entries.append(
            BlogEntry(
                source_key=source.key,
                source_name=source.name,
                url=canonical_url,
                slug=slug,
                published_date=pub_date,
                lastmod=lastmod,
            )
        )

    entries.sort(key=lambda e: (e.published_date, e.url), reverse=True)
    return entries


def parse_article_html(entry: BlogEntry, html_text: str, *, max_chars: int = MAX_ARTICLE_CHARS) -> BlogArticle:
    """Extract normalized title, description, and body text from a blog post's HTML."""
    parser = _ArticleHTMLParser()
    parser.feed(html_text)
    parser.close()

    title = parser.best_title() or entry.slug.replace("-", " ").title()
    description = parser.best_description()
    body = parser.best_body_text(max_chars=max_chars)
    return BlogArticle(
        source_key=entry.source_key,
        source_name=entry.source_name,
        url=entry.url,
        slug=entry.slug,
        published_date=entry.published_date,
        title=title,
        description=description,
        content_text=body,
    )


def is_non_cuda_or_non_tech_blog(
    *,
    slug: str,
    title: str = "",
    description: str = "",
) -> tuple[bool, str]:
    """Return (should_skip, reason) for blogs outside the CUDA inference-optimization scope.

    Checks slug, title, and meta description so passing benchmark comparisons in a CUDA article
    body do not cause false positives.
    """
    primary_text = f"{slug} {title}"
    combined_text = f"{slug} {title} {description}"

    if NON_CUDA_BLOG_RE.search(primary_text):
        return True, "non-CUDA hardware focus (slug/title)"

    # If description explicitly focuses on non-CUDA hardware and title doesn't name NVIDIA/CUDA/GPU
    if NON_CUDA_BLOG_RE.search(description) and not re.search(
        r"(?i)\b(cuda|nvidia|hopper|blackwell|h100|h200|h20|b200|gb200|gb300|rubin|nvlink|tensorrt)\b",
        primary_text,
    ):
        return True, "non-CUDA hardware focus (description)"

    if NON_TECH_EVENT_RE.search(combined_text):
        return True, "non-technical event/recap announcement"

    return False, ""


def load_blog_state(path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted blog monitor state JSON, returning empty dict if absent."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return raw


def save_blog_state(path: Path, state: dict[str, dict[str, Any]]) -> None:
    """Persist blog monitor state JSON deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def detect_new_blog_entries(
    entries_by_source: dict[str, list[BlogEntry]],
    state: dict[str, dict[str, Any]],
    *,
    today: date | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    notify_on_init: bool = False,
    force_latest_per_source: int = 0,
) -> tuple[list[BlogEntry], dict[str, dict[str, Any]]]:
    """Compare sitemap entries against persisted state and return new entries + next state."""
    ref_today = today or datetime.now(timezone.utc).date()
    cutoff_str = (ref_today - timedelta(days=max(1, lookback_days))).isoformat()

    selected: list[BlogEntry] = []
    next_state: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in state.items() if isinstance(v, dict)
    }

    for source_key, entries in entries_by_source.items():
        sorted_entries = sorted(entries, key=lambda e: (e.published_date, e.url), reverse=True)
        prev = state.get(source_key)
        is_initial = not isinstance(prev, dict)
        prev_seen_list = list(prev.get("seen_urls", [])) if isinstance(prev, dict) else []
        prev_seen = set(prev_seen_list)

        if force_latest_per_source > 0:
            # Pick latest N CUDA-eligible entries (pre-filtered by slug so preview is useful)
            picked = 0
            for entry in sorted_entries:
                skip, _ = is_non_cuda_or_non_tech_blog(slug=entry.slug)
                if skip:
                    continue
                selected.append(entry)
                picked += 1
                if picked >= force_latest_per_source:
                    break
        elif not is_initial or notify_on_init:
            for entry in sorted_entries:
                if entry.url in prev_seen:
                    continue
                if entry.published_date < cutoff_str:
                    continue
                selected.append(entry)

        merged_urls: list[str] = []
        seen_tmp: set[str] = set()
        for entry in sorted_entries:
            if entry.url not in seen_tmp:
                merged_urls.append(entry.url)
                seen_tmp.add(entry.url)
        for old_url in prev_seen_list:
            if old_url not in seen_tmp:
                merged_urls.append(old_url)
                seen_tmp.add(old_url)

        latest = sorted_entries[0] if sorted_entries else None
        next_state[source_key] = {
            "latest_date": latest.published_date if latest else (prev.get("latest_date", "") if prev else ""),
            "latest_url": latest.url if latest else (prev.get("latest_url", "") if prev else ""),
            "seen_urls": merged_urls[:MAX_SEEN_URLS],
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    selected.sort(key=lambda e: (e.published_date, e.url), reverse=True)
    return selected, next_state


class OfficialBlogClient:
    """Fetches official blog sitemaps and article HTML with retries."""

    def __init__(
        self,
        *,
        timeout: int = 20,
        session: requests.Session | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (compatible; llm-community-digest-blog-monitor/1.0)",
                "Accept": "text/html,application/xml,text/xml;q=0.9,*/*;q=0.8",
            }
        )

    def _get_text(self, url: str) -> str:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait_sec = 2 ** (attempt + 1)
                    logger.warning("Transient HTTP %s for %s; retrying in %ds", resp.status_code, url, wait_sec)
                    time.sleep(wait_sec)
                    continue
                resp.raise_for_status()
                resp.encoding = resp.encoding or "utf-8"
                return resp.text
            except requests.RequestException as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"Failed to fetch {url}: {last_err}")

    def fetch_sitemap(self, source: BlogSource) -> list[BlogEntry]:
        xml_text = self._get_text(source.sitemap_url)
        return parse_sitemap_entries(xml_text, source)

    def fetch_article(self, entry: BlogEntry, *, max_chars: int = MAX_ARTICLE_CHARS) -> BlogArticle:
        html_text = self._get_text(entry.url)
        return parse_article_html(entry, html_text, max_chars=max_chars)


def format_blogs_for_prompt(articles: list[BlogArticle], *, date_label: str) -> str:
    """Serialize fetched blog articles into a structured prompt for Gemini."""
    lines: list[str] = [
        f"解读日期：{date_label}（北京时间）",
        f"本次新发现 CUDA 生态相关官方博客共 {len(articles)} 篇：",
        "",
    ]
    for idx, art in enumerate(articles, start=1):
        lines.append(f"================ 文章 {idx}：{art.source_name} ================")
        lines.append(f"标题：{art.title}")
        lines.append(f"发布日期：{art.published_date}")
        lines.append(f"原文链接：{art.url}")
        if art.description:
            lines.append(f"官方摘要：{art.description}")
        lines.append("正文内容：")
        lines.append(art.content_text)
        lines.append("")
    return "\n".join(lines).strip()


def build_fallback_blog_digest(articles: list[BlogArticle], *, date_label: str) -> DigestResult:
    """Deterministic rule-based blog summary when Gemini API is disabled or unavailable."""
    if not articles:
        empty = f"### 📚 本期官方博客动态（{date_label}）\n- 今日暂无新增 CUDA 生态相关官方技术博客。"
        return DigestResult(brief_md=empty, detail_md=empty, model_used="fallback")

    brief_lines: list[str] = [
        f"今日检测到 **{len(articles)}** 篇 vLLM / SGLang 官方 CUDA 生态新博客（规则汇总模式）：",
        "",
    ]
    detail_lines: list[str] = [
        f"# vLLM & SGLang 官方技术博客深度解读（{date_label} · 规则汇总模式）",
        "",
        "## 📚 本期博客总览",
        "",
        "| 排名 | 来源 | 标题与原文链接 | 发布日期 |",
        "| --- | --- | --- | --- |",
    ]

    for idx, art in enumerate(articles, start=1):
        source_short = "vLLM 博客" if art.source_key == "vllm" else "SGLang/LMSYS 博客"
        excerpt = art.description or art.content_text[:220].replace("\n", " ")
        metric_m = PERF_METRIC_RE.search(f"{art.title} {art.description} {art.content_text[:1500]}")
        metric_tag = f" · 性能亮点：<font color='red'>**{metric_m.group(1)}**</font>" if metric_m else ""
        brief_lines.append(
            f"{idx}. <text_tag color='orange'>P1</text_tag> **[{source_short}]** {art.title} "
            f"([阅读原文]({art.url})) <text_tag color='turquoise'>发布：{art.published_date}</text_tag>{metric_tag}\n"
            f"   - 摘要：{excerpt[:200]}"
        )
        safe_title = art.title.replace("|", "\\|")
        detail_lines.append(
            f"| {idx} | {art.source_name} | [{safe_title}]({art.url}) | {art.published_date} |"
        )

    detail_lines.extend(["", "## 🔬 原文摘录", ""])
    for idx, art in enumerate(articles, start=1):
        detail_lines.append(f"### {idx}. [{art.source_name}] [{art.title}]({art.url})")
        detail_lines.append(f"- 发布日期：{art.published_date}")
        if art.description:
            detail_lines.append(f"- 官方摘要：{art.description}")
        detail_lines.append("")
        detail_lines.append(art.content_text[:1800])
        detail_lines.append("")

    return DigestResult(
        brief_md="\n".join(brief_lines).strip(),
        detail_md="\n".join(detail_lines).strip(),
        model_used="fallback",
    )


def summarize_blogs(
    articles: list[BlogArticle],
    *,
    date_label: str,
    api_key: str | None,
    model: str = DEFAULT_GEMINI_MODEL,
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
    use_llm: bool = True,
    max_retries: int = 2,
) -> DigestResult:
    """Summarize official blog articles into Feishu brief + GitHub Markdown deep dive."""
    if not articles or not use_llm or not api_key:
        if articles and use_llm and not api_key:
            logger.warning("GEMINI_API_KEY not set; using rule-based blog summary.")
        return build_fallback_blog_digest(articles, date_label=date_label)

    from google import genai
    from google.genai import types

    user_prompt = format_blogs_for_prompt(articles, date_label=date_label)
    candidates = [model, *(m for m in fallback_models if m != model)]
    client = genai.Client(api_key=api_key)
    last_err: Exception | None = None

    for candidate in candidates:
        for attempt in range(max_retries):
            try:
                logger.info(
                    "Calling Gemini model %s for %d blog article(s) (attempt %d/%d)",
                    candidate,
                    len(articles),
                    attempt + 1,
                    max_retries,
                )
                response = client.models.generate_content(
                    model=candidate,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=BLOG_SYSTEM_INSTRUCTION,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    parsed = parse_dual_digest(text)
                    return DigestResult(
                        brief_md=parsed.brief_md,
                        detail_md=parsed.detail_md,
                        model_used=candidate,
                    )
                raise RuntimeError("Gemini returned empty response text for blog summary")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_str = str(exc)
                if any(code in err_str for code in ("401", "402", "403", "API_KEY_INVALID")):
                    raise RuntimeError(f"Gemini API rejected request: {exc}") from exc
                if attempt + 1 < max_retries:
                    wait_sec = 4 * (attempt + 1)
                    logger.warning("Gemini %s error (%s); retrying in %ds", candidate, exc, wait_sec)
                    time.sleep(wait_sec)
                else:
                    logger.warning("Gemini %s exhausted retries (%s); trying next fallback", candidate, exc)

    raise RuntimeError(f"Gemini blog summarization failed across {candidates}: {last_err}")


def build_blog_card_spec(
    articles: list[BlogArticle],
    result: DigestResult,
    *,
    date_label: str,
    detail_url: str | None = None,
) -> dict[str, Any]:
    """Create a serializable Feishu Card 2.0 spec for official blog summaries."""
    sources_present = sorted({a.source_key for a in articles})
    if sources_present == ["vllm"]:
        src_label = "vLLM"
    elif sources_present == ["sglang"]:
        src_label = "SGLang / LMSYS"
    else:
        src_label = "vLLM & SGLang"

    if len(articles) == 1:
        title = f"📚 官方技术博客解读 · {src_label} ({date_label})"
        subtitle = f"新文速递（仅 CUDA 生态） · {articles[0].title[:55]}"
    else:
        title = f"📚 官方技术博客解读 · {src_label} ({date_label})"
        subtitle = f"新增 {len(articles)} 篇 CUDA 生态官方技术博客深度提炼"

    footer = (
        f"博客源：blog.vllm.ai · lmsys.org/blog  |  仅保留 CUDA 生态  |  "
        f"模型：{result.model_used or 'rule-based'}"
    )
    return {
        "title": title,
        "subtitle": subtitle,
        "markdown_content": result.brief_md,
        "detail_url": detail_url,
        "detail_link_label": "点击查看完整中文深度解读报告（含架构拆解、Benchmark 汇总与芯片落地评估） →",
        "footer_markdown": footer,
        "template": "purple",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor vLLM & SGLang/LMSYS official blogs and push CUDA-focused summaries to Feishu.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_BLOG_STATE_PATH,
        help="Path to persisted blog state JSON (default: state/blogs.json).",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="",
        help="Comma-separated blog source keys (default: vllm,sglang).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Only treat unseen URLs published within this many days as new.",
    )
    parser.add_argument(
        "--notify-on-init",
        action="store_true",
        help="Treat recent posts as new even when state file has no prior record.",
    )
    parser.add_argument(
        "--force-latest",
        type=int,
        default=0,
        help="Force summarizing the latest N CUDA-eligible posts per source (for testing/preview).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Gemini API and use deterministic rule-based summary.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not send to Feishu webhook and do not overwrite state file unless --update-state is set.",
    )
    parser.add_argument(
        "--update-state",
        action="store_true",
        help="Persist updated state file even when --dry-run is set (used in 2-step commit-before-push workflows).",
    )
    parser.add_argument(
        "--output-brief",
        type=Path,
        default=None,
        help="Optional path to write the Feishu brief Markdown.",
    )
    parser.add_argument(
        "--output-detail",
        type=Path,
        default=None,
        help="Optional path to write the full GitHub Markdown deep-dive report.",
    )
    parser.add_argument(
        "--report-url",
        type=str,
        default=None,
        help="Public/GitHub URL of the detailed report to link from the Feishu card.",
    )
    parser.add_argument(
        "--dump-card-spec",
        type=Path,
        default=None,
        help="Optional path to save reusable Feishu card spec JSON (for decoupled push after git commit).",
    )
    parser.add_argument(
        "--dump-card-json",
        type=Path,
        default=None,
        help="Optional path to save rendered Feishu card payload JSON.",
    )
    parser.add_argument(
        "--send-spec",
        type=Path,
        default=None,
        help="Skip fetching/LLM and push an already-generated blog card spec JSON to Feishu.",
    )
    return parser.parse_args(argv)


def _send_from_spec(spec_path: Path) -> int:
    if not spec_path.exists():
        logger.info("Blog card spec %s does not exist; nothing to push.", spec_path)
        return 0
    webhook_url = (os.getenv("FEISHU_WEBHOOK_URL") or "").strip()
    webhook_secret = (os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None
    if not webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set. Cannot send blog card spec.")
        return 2
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    pusher = FeishuPusher(webhook_url=webhook_url, secret=webhook_secret)
    pusher.send_digest(
        title=spec["title"],
        subtitle=spec["subtitle"],
        markdown_content=spec["markdown_content"],
        detail_url=spec.get("detail_url"),
        detail_link_label=spec.get("detail_link_label"),
        footer_markdown=spec.get("footer_markdown"),
        template=spec.get("template", "purple"),
    )
    logger.info("Sent official blog Feishu card from %s.", spec_path)
    return 0


def run_blog_monitor(args: argparse.Namespace) -> int:
    if args.send_spec:
        return _send_from_spec(args.send_spec)

    raw_sources = (args.sources or os.getenv("BLOG_SOURCES") or "").strip()
    if raw_sources:
        keys = [k.strip().lower() for k in raw_sources.split(",") if k.strip()]
        sources = tuple(BLOG_SOURCES_BY_KEY[k] for k in keys if k in BLOG_SOURCES_BY_KEY)
    else:
        sources = DEFAULT_BLOG_SOURCES

    if not sources:
        logger.error("No valid blog sources configured.")
        return 2

    tz_name = (os.getenv("DIGEST_TIMEZONE") or DEFAULT_TIMEZONE).strip()
    now_local = datetime.now(ZoneInfo(tz_name))
    date_label = now_local.strftime("%Y-%m-%d")

    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip() or None
    gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    webhook_url = (os.getenv("FEISHU_WEBHOOK_URL") or "").strip() or None
    webhook_secret = (os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None

    state = load_blog_state(args.state_file)
    client = OfficialBlogClient()

    entries_by_source: dict[str, list[BlogEntry]] = {}
    for src in sources:
        entries = client.fetch_sitemap(src)
        entries_by_source[src.key] = entries
        latest_info = f"{entries[0].published_date} ({entries[0].slug})" if entries else "none"
        logger.info("Fetched %d blog URLs from %s; latest=%s", len(entries), src.name, latest_info)

    candidate_entries, next_state = detect_new_blog_entries(
        entries_by_source,
        state,
        today=now_local.date(),
        lookback_days=args.lookback_days,
        notify_on_init=args.notify_on_init,
        force_latest_per_source=args.force_latest,
    )

    if not candidate_entries:
        logger.info("No new blog posts detected compared to %s.", args.state_file)
        if (not args.dry_run or args.update_state) and any(k not in state for k in next_state):
            save_blog_state(args.state_file, next_state)
            logger.info("Initialized baseline blog state at %s", args.state_file)
        return 0

    logger.info("Found %d new blog candidate(s); filtering for CUDA ecosystem...", len(candidate_entries))

    cuda_articles: list[BlogArticle] = []
    skipped_count = 0
    failed_urls: set[str] = set()
    for entry in candidate_entries:
        skip_slug, reason = is_non_cuda_or_non_tech_blog(slug=entry.slug)
        if skip_slug:
            skipped_count += 1
            logger.info("Skipping blog %s (%s)", entry.url, reason)
            continue
        try:
            article = client.fetch_article(entry)
        except RuntimeError as exc:
            failed_urls.add(entry.url)
            logger.warning("Failed to fetch blog article %s: %s", entry.url, exc)
            continue

        skip_full, reason_full = is_non_cuda_or_non_tech_blog(
            slug=article.slug,
            title=article.title,
            description=article.description,
        )
        if skip_full:
            skipped_count += 1
            logger.info("Skipping blog %s (%s)", article.url, reason_full)
            continue

        cuda_articles.append(article)
        if len(cuda_articles) >= MAX_NEW_ARTICLES_PER_RUN:
            break

    if failed_urls:
        for src_state in next_state.values():
            if isinstance(src_state, dict) and isinstance(src_state.get("seen_urls"), list):
                src_state["seen_urls"] = [u for u in src_state["seen_urls"] if u not in failed_urls]

    if not cuda_articles:
        if failed_urls and skipped_count == 0:
            logger.error("All %d new blog candidate(s) failed to fetch.", len(failed_urls))
            return 1
        logger.info(
            "All %d new blog candidate(s) were filtered out as non-CUDA/non-technical; skipping LLM & Feishu.",
            skipped_count,
        )
        if not args.dry_run or args.update_state:
            save_blog_state(args.state_file, next_state)
            logger.info("Updated %s with seen skipped URLs.", args.state_file)
        return 0

    logger.info(
        "Summarizing %d CUDA-relevant official blog post(s) (skipped %d non-CUDA/event posts).",
        len(cuda_articles),
        skipped_count,
    )

    result = summarize_blogs(
        cuda_articles,
        date_label=date_label,
        api_key=gemini_api_key,
        model=gemini_model,
        use_llm=not args.no_llm,
    )

    if args.output_brief:
        args.output_brief.parent.mkdir(parents=True, exist_ok=True)
        args.output_brief.write_text(result.brief_md + "\n", encoding="utf-8")
        logger.info("Saved blog brief to %s", args.output_brief)

    if args.output_detail:
        args.output_detail.parent.mkdir(parents=True, exist_ok=True)
        args.output_detail.write_text(result.detail_md + "\n", encoding="utf-8")
        logger.info("Saved blog detailed report to %s", args.output_detail)

    spec = build_blog_card_spec(
        cuda_articles,
        result,
        date_label=date_label,
        detail_url=args.report_url,
    )

    if args.dump_card_spec:
        args.dump_card_spec.parent.mkdir(parents=True, exist_ok=True)
        args.dump_card_spec.write_text(
            json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved blog card spec to %s", args.dump_card_spec)

    pusher = FeishuPusher(
        webhook_url=webhook_url or "https://example.invalid/dry-run",
        secret=webhook_secret,
    )
    if args.dump_card_json:
        cards = pusher.build_cards(
            title=spec["title"],
            subtitle=spec["subtitle"],
            markdown_content=spec["markdown_content"],
            detail_url=spec["detail_url"],
            detail_link_label=spec["detail_link_label"],
            footer_markdown=spec["footer_markdown"],
            template=spec["template"],
        )
        args.dump_card_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_card_json.write_text(
            json.dumps(cards, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved blog Feishu card JSON to %s", args.dump_card_json)

    if args.dry_run:
        if args.update_state:
            save_blog_state(args.state_file, next_state)
            logger.info("Updated blog state at %s (--update-state).", args.state_file)
        logger.info("Dry-run enabled; skipping Feishu webhook push.")
        print(f"# {spec['title']}\n{spec['subtitle']}\n\n{result.brief_md}")
        return 0

    if not webhook_url:
        logger.error("FEISHU_WEBHOOK_URL is not set. Set it or pass --dry-run.")
        return 2

    pusher.send_digest(
        title=spec["title"],
        subtitle=spec["subtitle"],
        markdown_content=spec["markdown_content"],
        detail_url=spec["detail_url"],
        detail_link_label=spec["detail_link_label"],
        footer_markdown=spec["footer_markdown"],
        template=spec["template"],
    )
    save_blog_state(args.state_file, next_state)
    logger.info("Sent blog Feishu card and updated %s.", args.state_file)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    return run_blog_monitor(args)


if __name__ == "__main__":
    sys.exit(main())
