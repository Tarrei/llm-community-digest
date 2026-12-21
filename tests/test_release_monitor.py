"""Unit tests for the daily vLLM & SGLang GitHub Release monitor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from digest.feishu import FeishuPusher
from digest.release_monitor import (
    GitHubReleaseClient,
    ReleaseInfo,
    ReleaseUpdate,
    build_release_alert_markdown,
    detect_new_releases,
    extract_release_excerpt,
    load_release_state,
    main as release_cli_main,
    save_release_state,
)


def _sample_release(repo: str, tag: str, *, rel_id: int = 100, prerelease: bool = False) -> ReleaseInfo:
    return ReleaseInfo(
        repo=repo,
        release_id=rel_id,
        tag_name=tag,
        name=f"Release {tag}",
        url=f"https://github.com/{repo}/releases/tag/{tag}",
        published_at="2026-12-21T01:30:00Z",
        prerelease=prerelease,
        body="## Highlights\n- Improved FP8 decode throughput by +18.5% on Blackwell.\n## New Contributors\n- @someone",
    )


def test_pick_latest_skips_drafts_and_prereleases() -> None:
    raw = [
        {"id": 1, "tag_name": "v0.36.0-draft", "draft": True, "prerelease": False, "html_url": "https://x/1", "published_at": "2026-12-21T05:00:00Z"},
        {"id": 2, "tag_name": "v0.36.0rc1", "draft": False, "prerelease": True, "html_url": "https://x/2", "published_at": "2026-12-21T04:00:00Z"},
        {"id": 3, "tag_name": "v0.35.1", "draft": False, "prerelease": False, "html_url": "https://x/3", "published_at": "2026-12-20T10:00:00Z"},
        {"id": 4, "tag_name": "v0.35.0", "draft": False, "prerelease": False, "html_url": "https://x/4", "published_at": "2026-12-08T10:00:00Z"},
    ]
    stable = GitHubReleaseClient._pick_latest("vllm-project/vllm", raw, include_prerelease=False)
    assert stable is not None
    assert stable.tag_name == "v0.35.1"

    with_pre = GitHubReleaseClient._pick_latest("vllm-project/vllm", raw, include_prerelease=True)
    assert with_pre is not None
    assert with_pre.tag_name == "v0.36.0rc1"


def test_detect_new_releases_handles_init_new_and_duplicate_tags() -> None:
    rel_v35 = _sample_release("vllm-project/vllm", "v0.35.0", rel_id=1)
    # Initial run without state does not alert unless notify_on_init=True
    updates, state = detect_new_releases({"vllm-project/vllm": rel_v35}, {})
    assert updates == []
    assert state["vllm-project/vllm"]["latest_tag"] == "v0.35.0"

    # Same release again -> no alert
    updates2, state2 = detect_new_releases({"vllm-project/vllm": rel_v35}, state)
    assert updates2 == []

    # Newer release -> alerts with previous_tag
    rel_v36 = _sample_release("vllm-project/vllm", "v0.36.0", rel_id=2)
    updates3, state3 = detect_new_releases({"vllm-project/vllm": rel_v36}, state2)
    assert len(updates3) == 1
    assert updates3[0].previous_tag == "v0.35.0"
    assert updates3[0].release.tag_name == "v0.36.0"
    assert "v0.36.0" in state3["vllm-project/vllm"]["seen_tags"]
    assert "v0.35.0" in state3["vllm-project/vllm"]["seen_tags"]

    # Previously seen older tag resurfacing -> no duplicate alert
    updates4, _ = detect_new_releases({"vllm-project/vllm": rel_v35}, state3)
    assert updates4 == []


def test_release_excerpt_and_card_markdown_highlight_perf() -> None:
    rel = _sample_release("sgl-project/sglang", "v1.1.0", rel_id=9)
    excerpt = extract_release_excerpt(
        "# v1.1.0\n## Highlights\n- +18.5% throughput and 1.35x speedup on MI355X; returns 4xx on bad config.\n## New Contributors\n- @someone"
    )
    assert "New Contributors" not in excerpt
    assert not excerpt.startswith("# v1.1.0")
    assert "<font color='red'>**+18.5%**</font>" in excerpt
    assert "<font color='red'>**1.35x**</font>" in excerpt
    assert "MI355X" in excerpt and "MI<font" not in excerpt
    assert "4xx" in excerpt and "<font color='red'>**4x**</font>" not in excerpt

    title, subtitle, body = build_release_alert_markdown(
        [ReleaseUpdate(release=rel, previous_tag="v1.0.0")]
    )
    assert "SGLang v1.1.0" in title
    assert "v1.0.0 → v1.1.0" in subtitle
    assert "compare/v1.0.0...v1.1.0" in body
    assert "<text_tag color='orange'>NEW RELEASE</text_tag>" in body


def test_release_cli_sends_alert_and_updates_state(tmp_path: Path, monkeypatch) -> None:
    state_path = tmp_path / "releases.json"
    save_release_state(
        state_path,
        {
            "vllm-project/vllm": {
                "latest_tag": "v0.35.0",
                "seen_tags": ["v0.35.0"],
            },
            "sgl-project/sglang": {
                "latest_tag": "v1.0.0",
                "seen_tags": ["v1.0.0"],
            },
        },
    )

    def fake_fetch(self, repo: str, include_prerelease: bool = False) -> ReleaseInfo:
        if "vllm" in repo:
            return _sample_release(repo, "v0.36.0", rel_id=500)
        return _sample_release(repo, "v1.0.0", rel_id=400)

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://open.feishu.cn/open-apis/bot/v2/hook/test")
    card_dump = tmp_path / "cards.json"

    with (
        patch.object(GitHubReleaseClient, "fetch_latest_release", fake_fetch),
        patch.object(FeishuPusher, "send_digest", return_value=[{"code": 0}]) as mock_send,
    ):
        rc = release_cli_main(["--state-file", str(state_path), "--dump-card-json", str(card_dump)])

    assert rc == 0
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["template"] == "orange"
    assert "v0.36.0" in mock_send.call_args.kwargs["title"]

    updated = load_release_state(state_path)
    assert updated["vllm-project/vllm"]["latest_tag"] == "v0.36.0"
    assert updated["sgl-project/sglang"]["latest_tag"] == "v1.0.0"

    cards = json.loads(card_dump.read_text(encoding="utf-8"))
    assert len(cards) == 1
    assert cards[0]["card"]["header"]["template"] == "orange"
