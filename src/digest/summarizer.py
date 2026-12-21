"""Gemini-powered dual summarizer (concise ranked Feishu brief + full detailed report)."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from digest.github_fetcher import CommunityItem

logger = logging.getLogger(__name__)

BRIEF_START = "<<<BRIEF_START>>>"
BRIEF_END = "<<<BRIEF_END>>>"
DETAIL_START = "<<<DETAIL_START>>>"
DETAIL_END = "<<<DETAIL_END>>>"

SYSTEM_INSTRUCTION = """你是一位资深 AI 芯片与 CUDA 生态推理软件栈架构师，核心目标是**参考 vLLM 和 SGLang 在 CUDA 生态下的前沿 PR 优化，提升我们芯片上对 vLLM 和 SGLang 的推理加速效果**。
请根据提供的 vLLM 和 SGLang 最新 PR 原始信息（仅 PR，不含 Issue/RFC），严格围绕「CUDA 生态推理加速价值」进行**跨社区统一优先级排序**，并一次性输出两个版本：
1. **精简速览版**（用于飞书卡片群推送，一眼看清排序、社区来源、适用模型、性能收益与结论）
2. **完整深度报告**（用于 GitHub Markdown 归档，供感兴趣的工程师点击链接深入阅读）

---
### 【严格硬件范围红线 · 仅限 CUDA 生态】
- **彻底忽略所有非 CUDA 生态提交**：包括但不限于 AMD ROCm（MI300X / MI355X / gfx942 / gfx950 / gfx1250 / AITER）、华为昇腾 Ascend / NPU / CANN、Intel XPU / CPU / Xeon / AMX / oneDNN、Google TPU / JAX、Gaudi / HPU、Apple MPS、AWS Neuron 等专属优化或适配。即使输入材料中偶有残留，也**必须直接丢弃，严禁写入精简版或深度报告**。
- **仅保留两类高价值 PR**：
  1. **CUDA 生态底层算子/量化/图执行优化**：CUDA、CuTe、CUTLASS、Triton(CUDA)、FlashAttention (FA3/FA4)、FlashInfer、FlashMLA、Humming、DeepEP、NVLink/NVLS、CUDA Graph、CUDA VMM、Hopper/Blackwell (SM90/SM100/SM103/SM12x) 算子与 FP8/MXFP8/NVFP4/MXFP4 量化优化。
  2. **直接加速 CUDA 推理的框架与算法 PR**：调度与批处理、Host CPU 去气泡、投机解码（MTP/EAGLE/DFlash/DSpark）、KV Cache / Prefix Caching / HiCache / Mamba 混合状态管理、基于 CUDA/NIXL/RDMA 的 PD 分离、多模态推理前处理加速等。

---
### 排序与分级标准（跨 vLLM 与 SGLang 统一按优先级从高到低编号 `1.` `2.` `3.` ...，优先已合并 PR）
- **P0（最高优先 · 核心框架与端到端加速）**：直接影响 CUDA 端到端吞吐/延迟的框架调度、Host CPU 去气泡、投机解码（MTP/EAGLE/DFlash/DSpark）路径优化、KV Cache / HiCache / Offload / Mamba 状态池管理、CUDA PD 分离等高收益 PR。
- **P1（高价值借鉴 · CUDA 算子融合与低比特量化）**：FlashAttention/FA4、FlashInfer、FlashMLA、Humming、CUTLASS/CuTe、Triton(CUDA) 算子融合、MoE All-to-All/DeepEP 与 FP8/MXFP8/NVFP4/MXFP4 量化加速 PR。
- **P2（生态跟踪）**：前沿大模型在 CUDA 上的原生接入、超节点 NVL72 多级缓存等高关注 PR。

---
### 严格输出格式（必须包含以下两组起止标记，不要输出最外层 ```markdown 围栏）

<<<BRIEF_START>>>
（本段直接渲染在飞书 Card JSON 2.0 Markdown 中，总字数严格控制在 **750~1250 中文字** 以内，保证单屏精炼可读！）
- 开头用 1 句简短总评概括本期 vLLM & SGLang 在 **CUDA 生态**下最值得关注的 1~2 个 PR 优化方向。
- 按优先级从高到低列出 **Top 6~10 项**最关键 PR 优化（跨 vLLM 与 SGLang 统一排名），每条严格控制在 **1~2 行**：
  - 使用飞书标签标明优先级与来源：`<text_tag color='red'>P0</text_tag>` / `<text_tag color='orange'>P1</text_tag>` / `<text_tag color='blue'>P2</text_tag>`，紧跟 `**[vLLM]**` 或 `**[SGLang]**`、简短中文标题与原始 PR 链接 `[#编号](URL)`。
  - **【适用主流模型标识（必填）】**：每条必须用 `<text_tag color='turquoise'>适用：...</text_tag>` 清晰标出可应用的主流模型（严格区分架构通用与专属架构，如 `通用主流 LLM`、`通用 MoE（DeepSeek/Qwen3-MoE/GLM 等）`、`MLA 架构（DeepSeek-V3/R1/V4 等）`、`Qwen3-VL 等多模态 VLM`、`Mamba/GDN 混合架构（Qwen3.5/Kimi 等）`）。
  - 一句话说清核心优化点及对 CUDA 生态/芯片推理加速的借鉴意义。
  - **【强制高亮规则】**：凡是原文有明确量化性能收益（如吞吐提升、延迟/TTFT/TPOT 降低、加速倍数、显存下降、kernel 启动次数减少、指令数缩减），**必须**使用 `<font color='red'>**具体性能收益**</font>` 加粗标红醒目呈现！无实测数字的 PR 则不要编造数字。
  - 示例行格式：
    `1. <text_tag color='red'>P0</text_tag> **[vLLM]** GDN 混合批次切片解锁融合 MTP 解码 ([#71075](https://...)) <text_tag color='turquoise'>适用：Qwen3.5/Qwen3.8 等 GDN+MTP 模型</text_tag> — 消除 gather/scatter，实测 <font color='red'>**吞吐 +11.68% / TPOT -11.15%**</font>，可直接用于混合 batch 调度加速。`
- 不要在 BRIEF 段使用 Markdown 表格或除 `<font>` / `<text_tag>` 外的 HTML 标签。
<<<BRIEF_END>>>

<<<DETAIL_START>>>
（本段保存为标准 GitHub Markdown 文件 `reports/YYYY-MM-DD.md`，**不要使用 `<font>` 或 `<text_tag>` 标签**，使用标准 Markdown 标题、加粗、列表与表格！）
1. `# vLLM & SGLang CUDA 生态 PR 优化精选（YYYY-MM-DD）`
2. `## 📊 优先级总览表`：用 Markdown 表格按与精简版**完全一致的编号和顺序**列出所有入选 PR（列：排名 | 优先级 | 社区 | 优化 PR | 适用主流模型 | 实测性能收益 | 芯片推理加速价值）。
3. `## 🎯 逐项深度拆解（仅 CUDA 生态 PR · 按加速优先级排序）`：
   - 按 `### P0 · 核心框架/调度/Host/投机/KV 加速`、`### P1 · CUDA 算子融合与低比特量化`、`### P2 · CUDA 生态与新模型 PR` 分组，保留统一编号 `1.` `2.` ...
   - 每条详写：**PR 链接与状态（已合并 / Open）**、**适用主流模型**（区分原文实测模型与同架构可泛化的主流模型家族）、**核心改动与底层原理**、**实测性能收益（加粗列出原文 benchmark）**、**芯片推理加速落地/适配建议**。
4. `## 🧭 两社区 CUDA PR 优化趋势与行动建议`：3~4 条阶段性技术判断与建议。
<<<DETAIL_END>>>

严禁编造任何 PR 编号、链接或性能数据；所有数据必须严格忠实于输入材料。
"""


DEFAULT_FALLBACK_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)


@dataclass(frozen=True)
class DigestResult:
    """Both the concise ranked Feishu brief and the full detailed GitHub report."""

    brief_md: str
    detail_md: str
    model_used: str = ""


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


def _infer_priority(item: CommunityItem) -> tuple[str, str]:
    """Heuristic P0/P1/P2 classifier for rule-based fallback mode."""
    text = f"{item.title} {' '.join(item.labels)}".lower()
    p0_signals = (
        "rfc",
        "scheduler",
        "batch",
        "speculative",
        "mtp",
        "eagle",
        "dflash",
        "dspark",
        "kv",
        "offload",
        "hicache",
        "radix",
        "mooncake",
        "disaggregat",
        "mamba",
        "vmm",
        "rust",
        "host cpu",
        "bubble",
    )
    p1_signals = (
        "kernel",
        "perf",
        "fp8",
        "fp4",
        "mxfp",
        "nvfp4",
        "int4",
        "quant",
        "moe",
        "humming",
        "flashmla",
        "flashinfer",
        "fa4",
        "triton",
        "tile",
        "fuse",
        "attention",
    )
    if any(k in text for k in p0_signals):
        return ("P0", "red")
    if any(k in text for k in p1_signals):
        return ("P1", "orange")
    return ("P2", "blue")


def _infer_applicable_models(item: CommunityItem) -> str:
    """Infer applicable mainstream model families for rule-based fallback mode."""
    text = f"{item.title} {' '.join(item.labels)} {item.body_excerpt[:300]}".lower()
    tags: list[str] = []
    if any(k in text for k in ("deepseek", "flashmla", "mla", "dsa", "dspark")):
        tags.append("DeepSeek 系列 (MLA/DSA)")
    if any(k in text for k in ("qwen3-vl", "qwen3_vl", "multimodal", "multi-modality", "vlm", "vit")):
        tags.append("Qwen-VL 等多模态 VLM")
    elif "qwen" in text:
        tags.append("Qwen 系列")
    if any(k in text for k in ("mamba", "gdn", "linear attention")):
        tags.append("Mamba/GDN 混合架构")
    if "glm" in text:
        tags.append("GLM 系列")
    if "kimi" in text:
        tags.append("Kimi 系列")
    if "minimax" in text:
        tags.append("MiniMax 系列")
    if "gpt-oss" in text:
        tags.append("gpt-oss 系列")
    if "llama" in text:
        tags.append("Llama 系列")
    if not tags:
        if any(k in text for k in ("moe", "expert", "all2all", "deepep")):
            return "通用 MoE（DeepSeek/Qwen3-MoE/GLM 等）"
        return "通用主流 LLM（DeepSeek/Qwen/Llama/GLM 等）"
    return " / ".join(tags[:2])


PERF_METRIC_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*(?:x|×)|"
    r"\d+(?:\.\d+)?\s*(?:ms|s|µs|us|GiB|GB|MiB)\s*(?:->|→|to)\s*\d+(?:\.\d+)?\s*(?:ms|s|µs|us|GiB|GB|MiB))",
    re.IGNORECASE,
)


def build_fallback_digest(
    items_by_repo: dict[str, list[CommunityItem]],
    *,
    date_label: str,
    lookback_hours: int,
) -> DigestResult:
    """Generate deterministic ranked brief + detailed reports without calling an LLM."""
    all_items: list[tuple[int, str, str, CommunityItem]] = []
    priority_rank = {"P0": 0, "P1": 1, "P2": 2}
    for items in items_by_repo.values():
        for item in items:
            prio, color = _infer_priority(item)
            all_items.append((priority_rank[prio], prio, color, item))

    all_items.sort(key=lambda x: (x[0], -x[3].score, x[3].updated_at))

    if not all_items:
        empty = (
            f"### 📌 本期概况（{date_label}）\n"
            f"- 过去 {lookback_hours} 小时内未检索到显著优化 PR 或 RFC 更新。"
        )
        return DigestResult(brief_md=empty, detail_md=empty)

    brief_lines: list[str] = [
        f"本期（过去 {lookback_hours}h · 规则排序模式）共筛选 **{len(all_items)}** 条候选，按自研芯片推理加速相关性排序：",
        "",
    ]
    for idx, (_, prio, color, item) in enumerate(all_items[:10], start=1):
        repo_tag = "vLLM" if "vllm" in item.repo.lower() else "SGLang"
        models_label = _infer_applicable_models(item)
        metric_match = PERF_METRIC_RE.search(f"{item.title} {item.body_excerpt}")
        metric_badge = (
            f" · <font color='red'>**{metric_match.group(1)}**</font>" if metric_match else ""
        )
        brief_lines.append(
            f"{idx}. <text_tag color='{color}'>{prio}</text_tag> **[{repo_tag}]** "
            f"{item.title} ([#{item.number}]({item.url})) "
            f"<text_tag color='turquoise'>适用：{models_label}</text_tag>{metric_badge}"
        )

    repo_names = " & ".join(
        "vLLM" if r.endswith("/vllm") else "SGLang" if r.endswith("/sglang") else r.split("/")[-1]
        for r in items_by_repo
    ) or "vLLM"
    detail_lines: list[str] = [
        f"# {repo_names} 社区推理优化报告（{date_label} · 规则汇总模式）",
        "",
        f"- 时间窗口：过去 {lookback_hours} 小时",
        f"- 收录条目：{len(all_items)} 条（按自研芯片推理加速优先级排序）",
        "",
        "## 📊 优先级总览表",
        "",
        "| 排名 | 优先级 | 社区 | PR / RFC | 适用主流模型 | 类型 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for idx, (_, prio, _, item) in enumerate(all_items, start=1):
        repo_tag = "vLLM" if "vllm" in item.repo.lower() else "SGLang"
        models_label = _infer_applicable_models(item)
        safe_title = item.title.replace("|", "\\|")
        detail_lines.append(
            f"| {idx} | **{prio}** | {repo_tag} | [#{item.number} {safe_title}]({item.url}) | {models_label} | {item.kind} |"
        )

    detail_lines.extend(["", "## 🎯 逐项详情", ""])
    for idx, (_, prio, _, item) in enumerate(all_items, start=1):
        repo_tag = "vLLM" if "vllm" in item.repo.lower() else "SGLang"
        models_label = _infer_applicable_models(item)
        detail_lines.append(f"### {idx}. [{prio}][{repo_tag}] [#{item.number}]({item.url}) {item.title}")
        detail_lines.append(f"- 适用主流模型：{models_label}")
        detail_lines.append(f"- 作者：`@{item.author}` | 评论：{item.comments} | 标签：`{', '.join(item.labels) or '无'}`")
        if item.body_excerpt:
            detail_lines.append(f"- 摘要：{item.body_excerpt}")
        detail_lines.append("")

    return DigestResult(
        brief_md="\n".join(brief_lines).strip(),
        detail_md="\n".join(detail_lines).strip(),
    )


def parse_dual_digest(raw_text: str) -> DigestResult:
    """Extract BRIEF and DETAIL sections from delimited Gemini output."""
    cleaned = _strip_outer_markdown_fence(raw_text)
    brief_m = re.search(
        rf"{re.escape(BRIEF_START)}\s*(.*?)\s*{re.escape(BRIEF_END)}",
        cleaned,
        re.DOTALL,
    )
    detail_m = re.search(
        rf"{re.escape(DETAIL_START)}\s*(.*?)\s*{re.escape(DETAIL_END)}",
        cleaned,
        re.DOTALL,
    )

    if brief_m and detail_m:
        return DigestResult(
            brief_md=_strip_outer_markdown_fence(brief_m.group(1)),
            detail_md=_strip_outer_markdown_fence(detail_m.group(1)),
        )

    # Graceful fallback if model omitted markers
    logger.warning("Gemini output missed dual-section delimiters; reusing text for both views.")
    return DigestResult(brief_md=cleaned, detail_md=cleaned)


class GeminiSummarizer:
    """Calls Gemini API via google-genai with automatic fallback on 503/high-demand."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m != model)
        self.max_retries = max_retries

    def _candidate_models(self) -> list[str]:
        return [self.model, *self.fallback_models]

    def summarize(
        self,
        items_by_repo: dict[str, list[CommunityItem]],
        *,
        date_label: str,
        lookback_hours: int = 48,
    ) -> DigestResult:
        total = sum(len(items) for items in items_by_repo.values())
        if total == 0:
            repo_names = " / ".join(r.split("/")[-1] for r in items_by_repo) or "vLLM"
            empty = (
                f"### 📌 本期概况（{date_label}）\n"
                f"- 过去 {lookback_hours} 小时内，{repo_names} 主社区暂无新增重要优化 PR 或 RFC 更新。"
            )
            return DigestResult(brief_md=empty, detail_md=empty, model_used=self.model)

        from google import genai
        from google.genai import types

        user_prompt = format_items_for_prompt(
            items_by_repo,
            date_label=date_label,
            lookback_hours=lookback_hours,
        )

        client = genai.Client(api_key=self.api_key)
        last_err: Exception | None = None

        for candidate in self._candidate_models():
            for attempt in range(self.max_retries):
                try:
                    logger.info(
                        "Calling Gemini model %s (attempt %d/%d, items=%d)",
                        candidate,
                        attempt + 1,
                        self.max_retries,
                        total,
                    )
                    response = client.models.generate_content(
                        model=candidate,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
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
                    raise RuntimeError("Gemini returned empty response text")
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    err_str = str(exc)
                    # Fail fast on auth/billing errors instead of trying other models
                    if any(code in err_str for code in ("401", "402", "403", "API_KEY_INVALID")):
                        raise RuntimeError(f"Gemini API rejected request: {exc}") from exc
                    if attempt + 1 < self.max_retries:
                        wait_sec = 4 * (attempt + 1)
                        logger.warning(
                            "Gemini model %s error (%s); retrying in %ds",
                            candidate,
                            exc,
                            wait_sec,
                        )
                        time.sleep(wait_sec)
                    else:
                        logger.warning(
                            "Gemini model %s exhausted retries (%s); trying next fallback model if available",
                            candidate,
                            exc,
                        )

        raise RuntimeError(
            f"Gemini summarization failed across models {self._candidate_models()}: {last_err}"
        )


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
) -> DigestResult:
    """Top-level helper choosing Gemini dual summarization or rule-based fallback."""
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
