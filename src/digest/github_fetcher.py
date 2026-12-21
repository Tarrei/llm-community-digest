"""GitHub fetcher and signal-ranker for vLLM and SGLang PRs and RFCs."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"

BOT_AUTHORS = frozenset(
    {
        "dependabot[bot]",
        "dependabot",
        "pre-commit-ci[bot]",
        "github-actions[bot]",
        "mergify[bot]",
        "renovate[bot]",
        "codecov[bot]",
        "vllm-bot",
    }
)

# High-signal domain keywords relevant to LLM inference engine optimization & RFCs.
HIGH_SIGNAL_KEYWORDS = (
    "rfc",
    "roadmap",
    "design",
    "proposal",
    "architecture",
    "perf",
    "performance",
    "optimi",
    "speedup",
    "latency",
    "throughput",
    "kernel",
    "triton",
    "cuda",
    "cutlass",
    "flashinfer",
    "flashattention",
    "flash_attn",
    "fa3",
    "fa4",
    "mla",
    "kv cache",
    "kv-cache",
    "kv_cache",
    "prefix",
    "radix",
    "hicache",
    "lmcache",
    "scheduler",
    "scheduling",
    "chunked prefill",
    "disaggregat",
    "pd ",
    "p/d",
    "prefill",
    "decode",
    "speculative",
    "eagle",
    "mtp",
    "draft",
    "quant",
    "fp8",
    "fp4",
    "nvfp4",
    "mxfp4",
    "int4",
    "awq",
    "gptq",
    "moe",
    "deepep",
    "expert parallel",
    "all2all",
    "all-to-all",
    "cuda graph",
    "cudagraph",
    "torch.compile",
    "compile",
    "lora",
    "multimodal",
    "mm ",
    "vlm",
    "attention",
    "paged",
    "hybrid",
    "mamba",
    "linear attention",
    "context parallel",
    "pipeline parallel",
    "tensor parallel",
    "data parallel",
    "blackwell",
    "hopper",
    "b200",
    "gb200",
    "gb300",
    "h100",
    "h200",
    "sm90",
    "sm100",
    "sm103",
    "sm120",
    "sm121",
    "nvlink",
    "nvls",
    "async",
    "overlap",
    "zero-overhead",
    "memory",
    "oom",
    "offload",
)

NON_CUDA_LABELS = frozenset(
    {
        "rocm",
        "amd",
        "xpu",
        "intel",
        "intel-gpu",
        "cpu",
        "tpu",
        "hpu",
        "gaudi",
        "ascend",
        "cann",
        "musa",
        "neuron",
        "mps",
        "metal",
        "run-ci-xeon-extra",
    }
)

CUDA_POSITIVE_LABELS = frozenset(
    {
        "nvidia",
        "cuda",
        "hopper",
        "blackwell",
        "flashinfer",
        "flashmla",
        "cutlass",
        "trtllm",
    }
)

NON_CUDA_TITLE_RE = re.compile(
    r"(\[(rocm|amd|npu|ascend|cann|xpu|intel|intel-gpu|cpu|tpu|hpu|gaudi|mps|metal|neuron|musa|mlu|dcu|sycl)\]"
    r"|\b(rocm|amd|npu|ascend|xpu|cpu-kernels|tpu|gaudi|mps)\s*:"
    r"|\b(gfx\d{3,4}|mi\d{3}x?|cdna\d*|rdna\d*|aiter|ascend\s*\d*|910[bc]|xeon|amx|avx-?512|onednn|gaudi\d*|tpu-?v\d|trainium|inferentia|apple\s*silicon)\b)",
    re.IGNORECASE,
)

CUDA_POSITIVE_TEXT_RE = re.compile(
    r"\b(cuda|nvidia|hopper|blackwell|ampere|h100|h200|b100|b200|b300|gb10|gb200|gb300|"
    r"sm_?(?:80|89|90|100|103|107|120|121)x?|cutlass|cublas|cudnn|cupti|nvlink|nvls|nvfp4|"
    r"flashinfer|flashmla|trtllm|tensorrt|cuda\s+graph|cudagraph|cuda\s+vmm)\b",
    re.IGNORECASE,
)

RFC_KEYWORDS = (
    "[rfc]",
    "rfc:",
    "rfc ",
    "[roadmap]",
    "roadmap",
    "[design]",
    "design doc",
    "proposal",
)

NOISE_PREFIX_RE = re.compile(
    r"^\s*(\[(doc|docs|ci|build|misc|chore|test|tests|typo|lint|style|release)\]|"
    r"(docs?|ci|chore|style|build|test|revert)(\([^)]*\))?:\s*)",
    re.IGNORECASE,
)

NOISE_TITLE_PATTERNS = (
    "fix typo",
    "bump ",
    "pre-commit",
    "update readme",
    "update docs",
    "update changelog",
    "pin ",
)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
CHECKLIST_LINE_RE = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s+.*$", re.MULTILINE)


@dataclass
class CommunityItem:
    """Normalized representation of a GitHub PR or RFC/Issue."""

    repo: str
    number: int
    title: str
    url: str
    kind: str  # "merged_pr" | "open_pr" | "rfc"
    state: str
    author: str
    created_at: str
    updated_at: str
    comments: int = 0
    reactions: int = 0
    labels: list[str] = field(default_factory=list)
    body_excerpt: str = ""
    score: float = 0.0

    @property
    def short_repo(self) -> str:
        return self.repo.split("/")[-1]


def clean_body(body: str | None, max_chars: int = 900) -> str:
    """Strip GitHub template comments/checklists and truncate body cleanly."""
    if not body:
        return ""
    text = HTML_COMMENT_RE.sub("", body)
    text = CHECKLIST_LINE_RE.sub("", text)
    lines = [line.rstrip() for line in text.splitlines()]
    # Drop boilerplate section headers that are empty after stripping templates
    cleaned = "\n".join(lines).strip()
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def is_rfc_item(title: str, labels: list[str]) -> bool:
    """Return True if an item looks like an RFC, design proposal, or roadmap."""
    title_l = title.lower()
    if any(kw in title_l for kw in RFC_KEYWORDS):
        return True
    label_set = {lbl.lower() for lbl in labels}
    return any(
        any(tok in lbl for tok in ("rfc", "roadmap", "proposal", "design"))
        for lbl in label_set
    )


def has_high_signal(title: str, labels: list[str], body: str = "") -> bool:
    """Return True if title/labels/body touch inference optimization or RFC topics."""
    haystack = f"{title} {' '.join(labels)}".lower()
    if any(kw in haystack for kw in HIGH_SIGNAL_KEYWORDS):
        return True
    body_head = body[:400].lower()
    return any(
        kw in body_head
        for kw in ("speedup", "benchmark", "latency", "throughput", "rfc", "tflops", "tok/s")
    )


def is_non_cuda_item(title: str, labels: list[str], body: str = "") -> bool:
    """Return True if an item specifically targets a non-CUDA hardware ecosystem.

    Keeps CUDA/NVIDIA items and hardware-agnostic optimizations applicable to CUDA.
    Also keeps cross-platform items that explicitly target NVIDIA/CUDA alongside others.
    """
    label_set = {lbl.lower() for lbl in labels}
    has_cuda_label = bool(label_set & CUDA_POSITIVE_LABELS)
    has_cuda_title = bool(CUDA_POSITIVE_TEXT_RE.search(title))
    has_cuda_body = bool(CUDA_POSITIVE_TEXT_RE.search(body[:600]))

    # 1. Explicit non-CUDA hardware tag/chip in title (e.g. [ROCm], [AMD], [NPU], [XPU], [CPU], gfx950, MI300X)
    if NON_CUDA_TITLE_RE.search(title):
        if not (has_cuda_title or has_cuda_label):
            return True

    # 2. Non-CUDA hardware labels without CUDA/NVIDIA co-targeting
    if (label_set & NON_CUDA_LABELS) and not (has_cuda_label or has_cuda_title):
        return True

    # 3. Special handling for SGLang's auto-applied 'npu' label (can fire on CUDA PRs that guard `_is_npu`)
    if "npu" in label_set and not (has_cuda_label or has_cuda_title or has_cuda_body):
        return True

    return False


def is_noise_item(title: str, author: str, labels: list[str], body: str = "") -> bool:
    """Filter out low-signal maintenance/doc/bot/stale items and non-CUDA-only items."""
    if author.lower() in BOT_AUTHORS:
        return True

    label_set = {lbl.lower() for lbl in labels}
    if label_set & {"stale", "inactive", "wontfix", "duplicate"}:
        return True

    if is_non_cuda_item(title, labels, body):
        return True

    if is_rfc_item(title, labels):
        return False

    label_text = " ".join(label_set)
    if any(tok in label_text for tok in ("performance", "perf", "kernel", "quantization", "moe")):
        return False

    title_l = title.lower()
    if NOISE_PREFIX_RE.search(title):
        # Allow through if explicitly performance/kernel/RFC related
        if not any(kw in title_l for kw in ("perf", "kernel", "speedup", "rfc", "optimi", "kv")):
            return True
    if any(pat in title_l for pat in NOISE_TITLE_PATTERNS):
        return True
    if "documentation" in label_text and not has_high_signal(title, labels):
        return True
    return False


def compute_signal_score(item: CommunityItem) -> float:
    """Assign a priority score for selecting top items per repository."""
    score = 0.0
    if item.kind == "rfc":
        score += 30.0
    elif item.kind == "merged_pr":
        score += 24.0
    else:  # open_pr
        score += 12.0

    title_labels = f"{item.title} {' '.join(item.labels)}".lower()
    keyword_hits = sum(1 for kw in HIGH_SIGNAL_KEYWORDS if kw in title_labels)
    score += min(keyword_hits * 6.0, 24.0)

    if is_rfc_item(item.title, item.labels):
        score += 12.0

    score += min(item.comments * 1.5, 18.0)
    score += min(item.reactions * 2.0, 20.0)
    return score


def select_balanced_items(items: list[CommunityItem], max_items: int) -> list[CommunityItem]:
    """Select top items with balanced per-kind quotas."""
    if len(items) <= max_items:
        return sorted(items, key=lambda x: (x.score, x.updated_at), reverse=True)

    has_rfc = any(x.kind == "rfc" for x in items)
    if has_rfc:
        rfc_cap = max(2, round(max_items * 0.25))
        open_cap = max(2, round(max_items * 0.20))
        merged_cap = max(2, max_items - rfc_cap - open_cap)
        quotas = {"merged_pr": merged_cap, "rfc": rfc_cap, "open_pr": open_cap}
    else:
        # PR-only mode: ~70% merged PRs, ~30% high-signal open PRs
        open_cap = max(2, round(max_items * 0.30))
        merged_cap = max(2, max_items - open_cap)
        quotas = {"merged_pr": merged_cap, "open_pr": open_cap}

    by_kind: dict[str, list[CommunityItem]] = {"merged_pr": [], "rfc": [], "open_pr": []}
    for item in sorted(items, key=lambda x: (x.score, x.updated_at), reverse=True):
        by_kind.setdefault(item.kind, []).append(item)

    selected: list[CommunityItem] = []
    leftovers: list[CommunityItem] = []
    for kind, bucket in by_kind.items():
        cap = quotas.get(kind, max_items)
        selected.extend(bucket[:cap])
        leftovers.extend(bucket[cap:])

    if len(selected) < max_items and leftovers:
        leftovers.sort(key=lambda x: (x.score, x.updated_at), reverse=True)
        selected.extend(leftovers[: max_items - len(selected)])

    selected.sort(key=lambda x: (x.score, x.updated_at), reverse=True)
    return selected[:max_items]


class GitHubFetcher:
    """Fetches recent PRs (and optionally RFCs) from GitHub Search API with rate-limit handling."""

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
            "User-Agent": "llm-community-digest/0.1",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.session.headers.update(headers)

    def _search_issues(
        self,
        query: str,
        *,
        sort: str = "updated",
        order: str = "desc",
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        url = f"{GITHUB_API_BASE}/search/issues"
        params = {
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": min(per_page, 100),
        }

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                    reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0"))
                    wait_sec = max(1, min(reset_ts - int(time.time()) + 1, 30))
                    logger.warning("GitHub search rate limit hit; waiting %ds", wait_sec)
                    time.sleep(wait_sec)
                    continue
                if resp.status_code in {429, 500, 502, 503, 504}:
                    wait_sec = 2 ** (attempt + 1)
                    logger.warning(
                        "GitHub API transient status %s; retrying in %ds",
                        resp.status_code,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                return list(payload.get("items", []))
            except requests.RequestException as exc:
                last_err = exc
                wait_sec = 2 ** (attempt + 1)
                logger.warning("GitHub request error (%s); retrying in %ds", exc, wait_sec)
                time.sleep(wait_sec)

        raise RuntimeError(f"GitHub search failed for query {query!r}: {last_err}")

    def fetch_repo_items(
        self,
        repo: str,
        *,
        lookback_hours: int = 48,
        max_items: int = 40,
        include_rfc: bool = False,
        now: datetime | None = None,
    ) -> list[CommunityItem]:
        """Fetch, filter, deduplicate, and rank recent PRs (and optional RFCs) for a repo."""
        current = now or datetime.now(timezone.utc)
        since_dt = current - timedelta(hours=lookback_hours)
        since_iso = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        queries: list[tuple[str, str, int]] = [
            ("merged_pr", f"repo:{repo} is:pr is:merged merged:>={since_iso}", 80),
            ("open_pr", f"repo:{repo} is:pr is:open created:>={since_iso}", 50),
        ]
        if include_rfc:
            rfc_since_iso = (current - timedelta(hours=max(lookback_hours, 48))).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            queries.extend(
                [
                    (
                        "rfc",
                        f'repo:{repo} is:issue is:open updated:>={rfc_since_iso} ("RFC" OR "Roadmap" OR "Design") in:title',
                        25,
                    ),
                    (
                        "rfc",
                        f"repo:{repo} is:issue is:open label:rfc updated:>={rfc_since_iso}",
                        25,
                    ),
                ]
            )

        dedup: dict[int, CommunityItem] = {}
        for kind, query, per_page in queries:
            logger.info("Querying %s [%s]: %s", repo, kind, query)
            raw_items = self._search_issues(query, per_page=per_page)
            for raw in raw_items:
                item = self._normalize(
                    repo,
                    raw,
                    default_kind=kind,
                    allow_rfc_kind=include_rfc,
                )
                if item is None:
                    continue
                if is_noise_item(item.title, item.author, item.labels, item.body_excerpt):
                    continue
                # For newly opened PRs, require either high-signal domain match or community discussion
                if item.kind == "open_pr" and not (
                    has_high_signal(item.title, item.labels, item.body_excerpt)
                    or item.comments >= 3
                ):
                    continue

                item.score = compute_signal_score(item)
                existing = dedup.get(item.number)
                if existing is None or item.score > existing.score:
                    dedup[item.number] = item

        return select_balanced_items(list(dedup.values()), max_items=max_items)

    @staticmethod
    def _normalize(
        repo: str,
        raw: dict[str, Any],
        *,
        default_kind: str,
        allow_rfc_kind: bool = True,
    ) -> CommunityItem | None:
        number = raw.get("number")
        title = (raw.get("title") or "").strip()
        url = (raw.get("html_url") or "").strip()
        if not number or not title or not url:
            return None

        labels = [
            lbl.get("name", "").strip()
            for lbl in (raw.get("labels") or [])
            if isinstance(lbl, dict) and lbl.get("name")
        ]
        author = ((raw.get("user") or {}).get("login") or "unknown").strip()
        reactions_obj = raw.get("reactions") or {}
        reactions = int(reactions_obj.get("total_count", 0)) if isinstance(reactions_obj, dict) else 0

        kind = "rfc" if (allow_rfc_kind and is_rfc_item(title, labels)) else default_kind
        return CommunityItem(
            repo=repo,
            number=int(number),
            title=title,
            url=url,
            kind=kind,
            state=(raw.get("state") or "").strip(),
            author=author,
            created_at=(raw.get("created_at") or "").strip(),
            updated_at=(raw.get("updated_at") or "").strip(),
            comments=int(raw.get("comments") or 0),
            reactions=reactions,
            labels=labels,
            body_excerpt=clean_body(raw.get("body")),
        )
