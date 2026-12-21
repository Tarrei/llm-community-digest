"""Gemini-powered summarizer and rule-based fallback for vLLM & SGLang digests."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Sequence

from digest.github_fetcher import CommunityItem

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """你是一位资深大模型推理系统架构师，长期深度跟踪 vLLM 和 SGLang 社区演进。
你的任务是根据提供的 GitHub PR 和 RFC/Issue 原始信息，为工程团队撰写一份高信息密度、结构清晰的中文社区技术优化总结（每周三、周五定期推送），用于直接渲染在飞书卡片（Card JSON 2.0 Markdown）中。

输出要求：
1. **精准筛选与去噪**：
   - 重点提炼：RFC/架构设计提案、推理性能优化（吞吐/延迟/显存）、Kernel/Attention（FlashAttention/FlashInfer/MLA/Triton/CUDA Graph）、调度与批处理、KV Cache/Prefix Caching/HiCache、PD 分离、投机解码（EAGLE/MTP）、量化（FP8/FP4/INT4）、MoE/EP/分布式并行、重要新模型或新硬件（Blackwell/Hopper/ROCm/TPU 等）支持。
   - 忽略或合并次要 bugfix、纯测试、文档小修。如果某些小 PR 同属一个主题，可以合并概括。
2. **格式严格适配飞书 Markdown 卡片**：
   - 使用 `###` 二级/三级标题、无序列表 `- `、加粗 `**...**` 和行内链接 `[#编号](URL)`。
   - 不要使用 Markdown 表格（移动端飞书卡片易错位），不要输出原始 HTML 标签（如 `<div>`/`<br>`），不要输出最外层 ```markdown 代码块。
   - 每一条必须附带准确的原始 PR/Issue 编号与可点击链接，严禁编造链接或性能数据；如原文提供了 benchmark 收益（如吞吐提升 X%、延迟降低 Y ms），务必明确列出。
3. **固定输出结构**：
   - `### 🔥 本期核心看点`：精选 3~5 条跨社区最值得关注的重磅优化或 RFC（每条 1~2 句话直击本质）。
   - `### 🚀 vLLM 社区动态`：按 **RFC / 架构演进**、**性能与 Kernel 优化**、**特性与生态扩展** 分组（没有内容的分组可省略）。
   - `### ⚡ SGLang 社区动态`：同上结构。
   - `### 🧭 社区趋势与对比观察`：2~3 条简短点评，指出两社区本期重合发力点或差异化路线。
4. 控制整体篇幅精炼可读（建议 1400~2800 中文字左右），避免空话套话，直接讲清楚「改了什么、核心原理、预期收益」。
"""


def format_items_for_prompt(
    items_by_repo: dict[str, list[CommunityItem]],
    *,
    date_label: str,
    lookback_hours: int,
) -> str:
    """Serialize fetched GitHub items into a compact, structured LLM prompt."""
    window_desc = (
        f"过去 {lookback_hours // 24} 天（{lookback_hours} 小时）"
        if lookback_hours % 24 == 0
        else f"过去 {lookback_hours} 小时"
    )
    lines: list[str] = [
        f"报告日期：{date_label}（北京时间）",
        f"数据时间窗口：{window_desc}（RFC 同步覆盖近期活跃更新）",
        "",
    ]
    kind_labels = {
        "rfc": "RFC/设计提案",
        "merged_pr": "已合并 PR",
        "open_pr": "高关注 Open PR",
    }

    for repo, items in items_by_repo.items():
        lines.append(f"================ {repo} (共 {len(items)} 条候选) ================")
        if not items:
            lines.append("（该时间窗口内无符合条件的更新）")
            lines.append("")
            continue
        for item in items:
            lbls = ", ".join(item.labels[:6]) if item.labels else "无"
            lines.append(
                f"- [{kind_labels.get(item.kind, item.kind)}] #{item.number} {item.title}"
            )
            lines.append(
                f"  URL: {item.url} | 作者: @{item.author} | 评论: {item.comments} | Reactions: {item.reactions} | 标签: {lbls}"
            )
            if item.body_excerpt:
                excerpt_one_line = " ".join(item.body_excerpt.split())
                lines.append(f"  摘要: {excerpt_one_line}")
        lines.append("")

    return "\n".join(lines).strip()


def build_fallback_digest(
    items_by_repo: dict[str, list[CommunityItem]],
    *,
    date_label: str,
    lookback_hours: int,
) -> str:
    """Generate a deterministic Markdown digest without calling an LLM."""
    sections: list[str] = [
        f"### 📌 数据概览（过去 {lookback_hours} 小时 · 规则汇总模式）",
    ]
    total = sum(len(v) for v in items_by_repo.values())
    if total == 0:
        sections.append(f"- {date_label} 过去 {lookback_hours} 小时内未检索到显著优化 PR 或 RFC 更新。")
        return "\n".join(sections)

    for repo, items in items_by_repo.items():
        sections.append(f"- **{repo}**：筛选出 **{len(items)}** 条高信号 PR / RFC")

    kind_titles = [
        ("rfc", "RFC / 架构设计"),
        ("merged_pr", "已合并优化 PR"),
        ("open_pr", "高关注 Open PR"),
    ]

    for repo, items in items_by_repo.items():
        short_name = repo.split("/")[-1]
        icon = "🚀" if "vllm" in short_name.lower() else "⚡"
        sections.append("")
        sections.append(f"### {icon} {short_name} 社区动态")
        if not items:
            sections.append("- 暂无显著更新。")
            continue

        grouped: dict[str, list[CommunityItem]] = defaultdict(list)
        for item in items:
            grouped[item.kind].append(item)

        for kind_key, group_title in kind_titles:
            bucket = grouped.get(kind_key, [])
            if not bucket:
                continue
            sections.append(f"**{group_title}**")
            for item in bucket[:10]:
                tag_str = f" `{'` `'.join(item.labels[:3])}`" if item.labels else ""
                sections.append(
                    f"- [#{item.number}]({item.url}) {item.title}{tag_str}（@{item.author}, 💬{item.comments}）"
                )

    return "\n".join(sections).strip()


class GeminiSummarizer:
    """Calls Gemini API via google-genai to produce the daily optimization digest."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries

    def summarize(
        self,
        items_by_repo: dict[str, list[CommunityItem]],
        *,
        date_label: str,
        lookback_hours: int = 24,
    ) -> str:
        total = sum(len(items) for items in items_by_repo.values())
        if total == 0:
            return (
                f"### 📌 本期概况（{date_label}）\n"
                f"- 过去 {lookback_hours} 小时内，vLLM 与 SGLang 主社区暂无新增重要优化 PR 或 RFC 更新。"
            )

        from google import genai
        from google.genai import types

        user_prompt = format_items_for_prompt(
            items_by_repo,
            date_label=date_label,
            lookback_hours=lookback_hours,
        )

        client = genai.Client(api_key=self.api_key)
        last_err: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                logger.info(
                    "Calling Gemini model %s (attempt %d/%d, items=%d)",
                    self.model,
                    attempt + 1,
                    self.max_retries,
                    total,
                )
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    return _strip_outer_markdown_fence(text)
                raise RuntimeError("Gemini returned empty response text")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    wait_sec = 2 ** (attempt + 1)
                    logger.warning("Gemini API error (%s); retrying in %ds", exc, wait_sec)
                    time.sleep(wait_sec)

        raise RuntimeError(f"Gemini summarization failed after {self.max_retries} attempts: {last_err}")


def _strip_outer_markdown_fence(text: str) -> str:
    """Remove accidental outer ```markdown ... ``` fence if model wraps output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def summarize_repos(
    items_by_repo: dict[str, list[CommunityItem]],
    *,
    date_label: str,
    lookback_hours: int,
    api_key: str | None,
    model: str,
    use_llm: bool = True,
) -> str:
    """Top-level helper choosing Gemini summarization or rule-based fallback."""
    if not use_llm or not api_key:
        if use_llm and not api_key:
            logger.warning("GEMINI_API_KEY is not set; falling back to rule-based summary.")
        return build_fallback_digest(
            items_by_repo,
            date_label=date_label,
            lookback_hours=lookback_hours,
        )

    summarizer = GeminiSummarizer(api_key=api_key, model=model)
    return summarizer.summarize(
        items_by_repo,
        date_label=date_label,
        lookback_hours=lookback_hours,
    )
