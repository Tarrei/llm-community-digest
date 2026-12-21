"""Unit tests for GitHub fetching, summarization, Feishu card building, and CLI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from digest.feishu import (
    FEISHU_MAX_PAYLOAD_BYTES,
    FeishuPusher,
    build_feishu_card_payload,
    generate_feishu_sign,
    split_markdown_chunks,
)
from digest.github_fetcher import (
    CommunityItem,
    GitHubFetcher,
    clean_body,
    compute_signal_score,
    is_noise_item,
    is_rfc_item,
)
from digest.main import main as cli_main
from digest.summarizer import (
    _strip_outer_markdown_fence,
    build_fallback_digest,
    format_items_for_prompt,
    summarize_repos,
)


def test_clean_body_strips_comments_and_checklists() -> None:
    raw = (
        "<!-- PR template comment\nmulti-line -->\n"
        "- [x] Added unit tests\n"
        "- [ ] Updated docs\n\n"
        "### Summary\nSpeeds up FP8 GEMM kernel by 1.35x on H200.\n"
    )
    cleaned = clean_body(raw, max_chars=200)
    assert "PR template" not in cleaned
    assert "Added unit tests" not in cleaned
    assert "1.35x on H200" in cleaned


def test_rfc_and_noise_classification() -> None:
    assert is_rfc_item("[RFC]: Disaggregated Prefill-Decode KV Transfer", [])
    assert is_rfc_item("Unified Scheduler Design", ["RFC", "core"])
    assert not is_noise_item("[RFC]: Update docs architecture", "alice", ["documentation"])
    assert is_noise_item("[Doc] Fix typo in installation guide", "alice", ["documentation"])
    assert is_noise_item("Bump actions/checkout from 4 to 5", "dependabot[bot]", [])
    assert not is_noise_item("[Kernel] Fuse RMSNorm + FP8 quant", "bob", ["performance"])


def test_github_fetcher_filters_dedups_and_ranks() -> None:
    mock_session = MagicMock()

    def fake_get(url: str, params: dict[str, Any], timeout: int) -> MagicMock:
        q = params["q"]
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}
        if "is:merged" in q:
            resp.json.return_value = {
                "items": [
                    {
                        "number": 101,
                        "title": "[Kernel] Optimize FlashInfer MLA decode kernel (+18% throughput)",
                        "html_url": "https://github.com/vllm-project/vllm/pull/101",
                        "state": "closed",
                        "user": {"login": "core_dev"},
                        "created_at": "2026-12-20T01:00:00Z",
                        "updated_at": "2026-12-20T06:00:00Z",
                        "comments": 8,
                        "reactions": {"total_count": 5},
                        "labels": [{"name": "performance"}],
                        "body": "Improves decode throughput by 18%.",
                    },
                    {
                        "number": 102,
                        "title": "[Doc] Fix typo in README",
                        "html_url": "https://github.com/vllm-project/vllm/pull/102",
                        "state": "closed",
                        "user": {"login": "someone"},
                        "created_at": "2026-12-20T02:00:00Z",
                        "updated_at": "2026-12-20T03:00:00Z",
                        "comments": 0,
                        "reactions": {"total_count": 0},
                        "labels": [{"name": "documentation"}],
                        "body": "typo",
                    },
                ]
            }
        elif "is:pr is:open" in q:
            resp.json.return_value = {
                "items": [
                    {
                        "number": 201,
                        "title": "Minor refactor of helper name",
                        "html_url": "https://github.com/vllm-project/vllm/pull/201",
                        "state": "open",
                        "user": {"login": "dev2"},
                        "created_at": "2026-12-20T04:00:00Z",
                        "updated_at": "2026-12-20T04:00:00Z",
                        "comments": 0,
                        "reactions": {"total_count": 0},
                        "labels": [],
                        "body": "Rename variable.",
                    },
                    {
                        "number": 202,
                        "title": "[Speculative] Add EAGLE-3 tree verification support",
                        "html_url": "https://github.com/vllm-project/vllm/pull/202",
                        "state": "open",
                        "user": {"login": "dev3"},
                        "created_at": "2026-12-20T05:00:00Z",
                        "updated_at": "2026-12-20T05:30:00Z",
                        "comments": 4,
                        "reactions": {"total_count": 2},
                        "labels": [{"name": "speculative"}],
                        "body": "Adds EAGLE-3 verification kernel.",
                    },
                ]
            }
        else:  # RFC queries (return duplicate #301 across both queries)
            resp.json.return_value = {
                "items": [
                    {
                        "number": 301,
                        "title": "[RFC] Zero-overhead async scheduler and PD disaggregation",
                        "html_url": "https://github.com/vllm-project/vllm/issues/301",
                        "state": "open",
                        "user": {"login": "maintainer"},
                        "created_at": "2026-12-19T12:00:00Z",
                        "updated_at": "2026-12-20T07:00:00Z",
                        "comments": 12,
                        "reactions": {"total_count": 15},
                        "labels": [{"name": "RFC"}],
                        "body": "Design proposal for unified async scheduling.",
                    }
                ]
            }
        return resp

    mock_session.get.side_effect = fake_get
    fetcher = GitHubFetcher(token="fake-token", session=mock_session)

    # Default (include_rfc=False): fetches PRs only
    pr_only_items = fetcher.fetch_repo_items(
        "vllm-project/vllm",
        lookback_hours=48,
        max_items=10,
        now=datetime(2026, 12, 21, 2, 30, tzinfo=timezone.utc),
    )
    assert [i.number for i in pr_only_items] == [101, 202]
    assert all(i.kind in {"merged_pr", "open_pr"} for i in pr_only_items)

    # Explicit include_rfc=True: also includes RFC issues
    items = fetcher.fetch_repo_items(
        "vllm-project/vllm",
        lookback_hours=48,
        max_items=10,
        include_rfc=True,
        now=datetime(2026, 12, 21, 2, 30, tzinfo=timezone.utc),
    )

    numbers = [i.number for i in items]
    assert numbers == [301, 101, 202]
    assert items[0].kind == "rfc"
    assert items[1].kind == "merged_pr"
    assert items[2].kind == "open_pr"
    assert compute_signal_score(items[0]) > compute_signal_score(items[2])


def test_feishu_sign_matches_official_spec() -> None:
    ts = "1599360473"
    secret = "demo"
    expected_digest = hmac.new(f"{ts}\n{secret}".encode("utf-8"), b"", hashlib.sha256).digest()
    expected = base64.b64encode(expected_digest).decode("utf-8")
    assert generate_feishu_sign(ts, secret) == expected


def test_feishu_chunking_stays_strictly_under_20kb() -> None:
    # Construct a large Chinese Markdown digest (~35 KB UTF-8)
    section_body = "\n".join(
        f"- [#{i}](https://github.com/vllm-project/vllm/pull/{i}) "
        f"**性能优化专项**：优化了 FlashInfer MLA 与 FP8 MoE 融合算子，减少显存拷贝并显著降低 P99 延迟。"
        for i in range(1, 180)
    )
    big_md = f"### 🔥 今日核心看点\n{section_body}\n\n### ⚡ SGLang 社区动态\n{section_body}"

    chunks = split_markdown_chunks(big_md)
    assert len(chunks) >= 3

    pusher = FeishuPusher("https://open.feishu.cn/open-apis/bot/v2/hook/test", secret="sec")
    cards = pusher.build_cards(
        title="vLLM & SGLang 社区优化日报 · 2026-12-21",
        subtitle="过去 24h 精选 · vLLM 30 条 · SGLang 20 条",
        markdown_content=big_md,
        footer_markdown="数据来源：GitHub",
    )
    assert len(cards) == len(chunks)
    for idx, card in enumerate(cards, start=1):
        assert card["msg_type"] == "interactive"
        assert card["card"]["schema"] == "2.0"
        assert "timestamp" in card and "sign" in card
        assert f"({idx}/{len(cards)})" in card["card"]["header"]["title"]["content"]
        raw_bytes = len(json.dumps(card, ensure_ascii=False).encode("utf-8"))
        assert raw_bytes < FEISHU_MAX_PAYLOAD_BYTES


def test_feishu_pusher_checks_business_error_code() -> None:
    mock_session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"code": 19021, "msg": "sign match fail"}
    mock_session.post.return_value = resp

    pusher = FeishuPusher("https://open.feishu.cn/open-apis/bot/v2/hook/test", session=mock_session)
    with pytest.raises(RuntimeError, match="19021"):
        pusher.send_digest(title="T", subtitle="S", markdown_content="hello")


def test_summarizer_fallback_and_fence_stripping() -> None:
    from digest.summarizer import BRIEF_END, BRIEF_START, DETAIL_END, DETAIL_START, parse_dual_digest

    item = CommunityItem(
        repo="sgl-project/sglang",
        number=4242,
        title="[RFC] HiCache L3 KV Offloading (+25% hit rate)",
        url="https://github.com/sgl-project/sglang/issues/4242",
        kind="rfc",
        state="open",
        author="sgl_dev",
        created_at="2026-12-20T01:00:00Z",
        updated_at="2026-12-20T08:00:00Z",
        comments=6,
        reactions=9,
        labels=["RFC", "kv-cache"],
        body_excerpt="Proposes tiered KV cache offloading.",
    )
    prompt = format_items_for_prompt(
        {"sgl-project/sglang": [item]},
        date_label="2026-12-21",
        lookback_hours=48,
    )
    assert "#4242" in prompt
    assert "HiCache" in prompt

    res = summarize_repos(
        {"sgl-project/sglang": [item]},
        date_label="2026-12-21",
        lookback_hours=48,
        api_key=None,
        model="gemini-3.8-flash",
        use_llm=True,
    )
    assert "[#4242](https://github.com/sgl-project/sglang/issues/4242)" in res.brief_md
    assert "<text_tag color='red'>P0</text_tag>" in res.brief_md
    assert "<text_tag color='turquoise'>适用：" in res.brief_md
    assert "<font color='red'>**+25%**</font>" in res.brief_md
    assert "适用主流模型" in res.detail_md
    assert "优先级总览表" in res.detail_md
    assert build_fallback_digest({}, date_label="2026-12-21", lookback_hours=48).brief_md
    assert _strip_outer_markdown_fence("```markdown\n### Hello\n```") == "### Hello"

    parsed = parse_dual_digest(
        f"{BRIEF_START}\n1. Brief item\n{BRIEF_END}\n\n{DETAIL_START}\n# Full report\n{DETAIL_END}"
    )
    assert parsed.brief_md == "1. Brief item"
    assert parsed.detail_md == "# Full report"


def test_cli_dry_run_and_send_spec_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_item = CommunityItem(
        repo="vllm-project/vllm",
        number=9999,
        title="[Perf] Reduce scheduler CPU overhead by 25%",
        url="https://github.com/vllm-project/vllm/pull/9999",
        kind="merged_pr",
        state="closed",
        author="perf_eng",
        created_at="2026-12-20T05:00:00Z",
        updated_at="2026-12-20T10:00:00Z",
        comments=5,
        reactions=10,
        labels=["performance"],
        body_excerpt="Cuts Python scheduling overhead by 25%.",
    )
    out_brief = tmp_path / "brief.md"
    out_detail = tmp_path / "detail.md"
    out_cards = tmp_path / "cards.json"
    out_spec = tmp_path / "card_spec.json"
    report_url = "https://github.com/Tarrei/llm-community-digest/blob/main/reports/2026-12-21.md"

    with patch.object(GitHubFetcher, "fetch_repo_items", return_value=[sample_item]):
        rc = cli_main(
            [
                "--hours",
                "48",
                "--dry-run",
                "--no-llm",
                "--output-brief",
                str(out_brief),
                "--output-detail",
                str(out_detail),
                "--dump-card-json",
                str(out_cards),
                "--dump-card-spec",
                str(out_spec),
                "--report-url",
                report_url,
            ]
        )

    assert rc == 0
    assert out_brief.exists() and out_detail.exists() and out_spec.exists()
    assert "#9999" in out_brief.read_text(encoding="utf-8")
    assert "优先级总览表" in out_detail.read_text(encoding="utf-8")
    cards = json.loads(out_cards.read_text(encoding="utf-8"))
    assert len(cards) == 1
    assert cards[0]["card"]["schema"] == "2.0"
    all_elem_text = " ".join(e.get("content", "") for e in cards[0]["card"]["body"]["elements"])
    assert report_url in all_elem_text

    # Verify deferred --send-spec path posts with fresh signature
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://open.feishu.cn/open-apis/bot/v2/hook/test")
    with patch.object(FeishuPusher, "send_digest", return_value=[{"code": 0}]) as mock_send:
        rc2 = cli_main(["--send-spec", str(out_spec)])
    assert rc2 == 0
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["detail_url"] == report_url


def test_build_card_without_secret_omits_sign() -> None:
    payload = build_feishu_card_payload(
        title="Title",
        subtitle="Subtitle",
        markdown_body="Body",
    )
    assert "sign" not in payload
    assert "timestamp" not in payload


def test_balanced_quota_and_stale_filtering() -> None:
    from digest.github_fetcher import select_balanced_items

    assert is_noise_item("[RFC] Old inactive RFC", "alice", ["RFC", "inactive"])
    assert is_noise_item("[RFC] Stale RFC", "alice", ["RFC", "stale"])

    items: list[CommunityItem] = []
    # 20 high-score RFCs + 15 merged PRs + 10 open PRs -> max_items=20 should keep ~11 merged PRs
    for i in range(20):
        items.append(
            CommunityItem(
                repo="vllm-project/vllm",
                number=1000 + i,
                title=f"[RFC] Design {i}",
                url=f"https://github.com/vllm-project/vllm/issues/{1000 + i}",
                kind="rfc",
                state="open",
                author="dev",
                created_at="2026-12-19T00:00:00Z",
                updated_at="2026-12-20T00:00:00Z",
                score=90.0 - i * 0.1,
            )
        )
    for i in range(15):
        items.append(
            CommunityItem(
                repo="vllm-project/vllm",
                number=2000 + i,
                title=f"[Perf] Merged PR {i}",
                url=f"https://github.com/vllm-project/vllm/pull/{2000 + i}",
                kind="merged_pr",
                state="closed",
                author="dev",
                created_at="2026-12-20T00:00:00Z",
                updated_at="2026-12-20T01:00:00Z",
                score=60.0 - i * 0.1,
            )
        )
    for i in range(10):
        items.append(
            CommunityItem(
                repo="vllm-project/vllm",
                number=3000 + i,
                title=f"[Kernel] Open PR {i}",
                url=f"https://github.com/vllm-project/vllm/pull/{3000 + i}",
                kind="open_pr",
                state="open",
                author="dev",
                created_at="2026-12-20T00:00:00Z",
                updated_at="2026-12-20T01:00:00Z",
                score=50.0 - i * 0.1,
            )
        )

    selected = select_balanced_items(items, max_items=20)
    assert len(selected) == 20
    counts = {k: sum(1 for x in selected if x.kind == k) for k in ("merged_pr", "rfc", "open_pr")}
    assert counts["merged_pr"] == 11
    assert counts["rfc"] == 5
    assert counts["open_pr"] == 4


def test_default_mon_wed_fri_pr_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from digest.config import DEFAULT_RELEASE_REPOS, DigestConfig

    monkeypatch.delenv("TARGET_REPOS", raising=False)
    monkeypatch.delenv("LOOKBACK_HOURS", raising=False)
    monkeypatch.delenv("INCLUDE_RFC", raising=False)

    # Monday 10:30 Asia/Shanghai == 02:30 UTC -> 72h (Fri -> Mon)
    mon_cfg = DigestConfig.from_env(now_utc=datetime(2026, 12, 21, 2, 30, tzinfo=timezone.utc))
    assert mon_cfg.repos == ("vllm-project/vllm", "sgl-project/sglang")
    assert DEFAULT_RELEASE_REPOS == ("vllm-project/vllm",)
    assert mon_cfg.include_rfc is False
    assert mon_cfg.lookback_hours == 72

    # Wednesday & Friday 10:30 Asia/Shanghai -> 48h each
    wed_cfg = DigestConfig.from_env(now_utc=datetime(2026, 12, 23, 2, 30, tzinfo=timezone.utc))
    fri_cfg = DigestConfig.from_env(now_utc=datetime(2026, 12, 25, 2, 30, tzinfo=timezone.utc))
    assert wed_cfg.lookback_hours == 48
    assert fri_cfg.lookback_hours == 48

    monkeypatch.setenv("LOOKBACK_HOURS", "auto")
    assert DigestConfig.from_env(now_utc=datetime(2026, 12, 21, 2, 30, tzinfo=timezone.utc)).lookback_hours == 72
    assert DigestConfig.from_env(lookback_hours=24).lookback_hours == 24


def test_cuda_only_hardware_filtering() -> None:
    from digest.github_fetcher import is_non_cuda_item

    # Non-CUDA PRs must be filtered out
    assert is_non_cuda_item("[ROCm][Perf] Use larger MXFP4 MoE tiles on gfx950", ["rocm", "ready"])
    assert is_non_cuda_item("[AMD] diffusion/wan: Fuse RMSNorm into RoPE on ROCm", ["amd"])
    assert is_non_cuda_item("[XPU][Kernel] Add TorchInt4W4A16LinearKernel", ["intel-gpu"])
    assert is_non_cuda_item("[Perf] [CPU] cpu-kernels: Add MXFP4 W4A8 INT8 fast path", ["intel", "cpu"])
    assert is_non_cuda_item("[Fix] [NPU] attention: Use shared index length for A5 FP8", ["npu"])
    assert is_non_cuda_item("[TPU] Optimize Pallas flash attention kernel", ["tpu"])
    assert is_non_cuda_item("Add Ascend 910B CANN kernel", [])
    assert is_noise_item("[ROCm][Perf] Add fused_moe config for MI300X", "dev", ["rocm"])

    # CUDA & hardware-agnostic CUDA-applicable PRs must be kept
    assert not is_non_cuda_item("[Perf][MoE] Prefer Humming over Marlin on SM12x", ["ready", "gpt-oss"])
    assert not is_non_cuda_item("[Perf][NVIDIA] fa4: Bound varlen split-KV combine", ["jit-kernel"])
    assert not is_non_cuda_item("[Perf][GDN] Slice spec-prefix mixed batches for fused MTP", ["ready"])
    # Cross-platform RFC that explicitly targets NVIDIA alongside ROCm is kept
    assert not is_non_cuda_item("[RFC]: Live engine reconfiguration", ["rocm", "RFC", "nvidia"])
    # SGLang CUDA Graph PR with noisy auto-applied 'npu' label is kept when body targets CUDA
    assert not is_non_cuda_item(
        "[Perf] dspark: Reduce decode host CPU overhead and inter-graph GPU bubbles",
        ["npu", "jit-kernel"],
        "In low-latency DSpark speculative decoding with CUDA graphs...",
    )




