"""Feishu custom bot webhook pusher using Card JSON 2.0 with size-safe chunking."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

# Feishu custom bot webhook payload limit is 20 KB.
# Keep each markdown chunk comfortably under 11 KB UTF-8 bytes so the wrapped
# JSON payload (including header/footer/signature/escaping) stays well below 20 KB.
DEFAULT_MAX_CHUNK_BYTES = 11_000
FEISHU_MAX_PAYLOAD_BYTES = 20_000


def generate_feishu_sign(timestamp: str, secret: str) -> str:
    """Compute Feishu custom bot HMAC-SHA256 signature.

    Per Feishu Open Platform spec:
      string_to_sign = f"{timestamp}\\n{secret}"
      sign = base64(HMAC-SHA256(key=string_to_sign, msg=b""))
    """
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(
        string_to_sign.encode("utf-8"),
        b"",
        digestmod=hashlib.sha256,
    ).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _split_long_block(block: str, max_bytes: int) -> list[str]:
    """Split a single oversized block by lines, then by safe character slices."""
    if _utf8_len(block) <= max_bytes:
        return [block]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_bytes = 0

    for line in block.splitlines():
        line_bytes = _utf8_len(line) + 1
        if line_bytes > max_bytes:
            if current_lines:
                chunks.append("\n".join(current_lines).strip())
                current_lines = []
                current_bytes = 0
            # Slice oversized single line safely without splitting UTF-8 code points
            buf: list[str] = []
            buf_bytes = 0
            for ch in line:
                ch_b = _utf8_len(ch)
                if buf_bytes + ch_b > max_bytes and buf:
                    chunks.append("".join(buf))
                    buf = [ch]
                    buf_bytes = ch_b
                else:
                    buf.append(ch)
                    buf_bytes += ch_b
            if buf:
                chunks.append("".join(buf))
            continue

        if current_bytes + line_bytes > max_bytes and current_lines:
            chunks.append("\n".join(current_lines).strip())
            current_lines = [line]
            current_bytes = line_bytes
        else:
            current_lines.append(line)
            current_bytes += line_bytes

    if current_lines:
        chunks.append("\n".join(current_lines).strip())
    return [c for c in chunks if c]


def split_markdown_chunks(
    markdown_text: str,
    *,
    max_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> list[str]:
    """Split Markdown content cleanly on section/paragraph boundaries under max_bytes."""
    text = markdown_text.strip()
    if not text:
        return []
    if _utf8_len(text) <= max_bytes:
        return [text]

    # Split primarily on level-2/level-3 headings, preserving the heading marker
    raw_sections: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if (line.startswith("### ") or line.startswith("## ")) and buf:
            raw_sections.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)
    if buf:
        raw_sections.append("\n".join(buf).strip())

    # Break any section larger than max_bytes into paragraphs/lines
    units: list[str] = []
    for sec in raw_sections:
        if _utf8_len(sec) <= max_bytes:
            units.append(sec)
        else:
            for para in sec.split("\n\n"):
                para = para.strip()
                if not para:
                    continue
                units.extend(_split_long_block(para, max_bytes))

    # Greedily pack units into chunks <= max_bytes
    chunks: list[str] = []
    current: list[str] = []
    current_bytes = 0
    sep_bytes = 2  # "\n\n"

    for unit in units:
        u_bytes = _utf8_len(unit)
        added = u_bytes if not current else u_bytes + sep_bytes
        if current and current_bytes + added > max_bytes:
            chunks.append("\n\n".join(current))
            current = [unit]
            current_bytes = u_bytes
        else:
            current.append(unit)
            current_bytes += added

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def build_feishu_card_payload(
    *,
    title: str,
    subtitle: str,
    markdown_body: str,
    detail_url: str | None = None,
    detail_link_label: str | None = None,
    footer_markdown: str | None = None,
    template: str = "blue",
    secret: str | None = None,
    timestamp: int | None = None,
) -> dict[str, Any]:
    """Construct a Feishu custom bot interactive card payload (Card JSON 2.0)."""
    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": markdown_body,
        }
    ]
    if detail_url:
        link_text = (
            detail_link_label
            or "点击查看本期完整深度报告（含原理拆解、Benchmark 与自研芯片迁移评估） →"
        )
        elements.append({"tag": "hr"})
        elements.append(
            {
                "tag": "markdown",
                "content": f"📖 **[{link_text}]({detail_url})**",
            }
        )
    if footer_markdown:
        if not detail_url:
            elements.append({"tag": "hr"})
        elements.append(
            {
                "tag": "markdown",
                "content": f"<font color='grey'>{footer_markdown}</font>",
            }
        )

    payload: dict[str, Any] = {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "wide_screen_mode": True,
            },
            "header": {
                "template": template,
                "title": {
                    "tag": "plain_text",
                    "content": title,
                },
                "subtitle": {
                    "tag": "plain_text",
                    "content": subtitle,
                },
            },
            "body": {
                "elements": elements,
            },
        },
    }

    if secret:
        ts_str = str(timestamp if timestamp is not None else int(time.time()))
        payload["timestamp"] = ts_str
        payload["sign"] = generate_feishu_sign(ts_str, secret)

    return payload


class FeishuPusher:
    """Sends one or more Feishu interactive cards via a custom group bot webhook."""

    def __init__(
        self,
        webhook_url: str,
        *,
        secret: str | None = None,
        timeout: int = 15,
        session: requests.Session | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self.secret = secret
        self.timeout = timeout
        self.session = session or requests.Session()

    def build_cards(
        self,
        *,
        title: str,
        subtitle: str,
        markdown_content: str,
        detail_url: str | None = None,
        detail_link_label: str | None = None,
        footer_markdown: str | None = None,
        template: str = "blue",
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    ) -> list[dict[str, Any]]:
        """Build one or more Card 2.0 payloads respecting Feishu's 20 KB limit."""
        chunks = split_markdown_chunks(markdown_content, max_bytes=max_chunk_bytes)
        if not chunks:
            chunks = ["（暂无内容）"]

        total = len(chunks)
        payloads: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks, start=1):
            card_title = title if total == 1 else f"{title} ({idx}/{total})"
            is_last = idx == total
            payload = build_feishu_card_payload(
                title=card_title,
                subtitle=subtitle,
                markdown_body=chunk,
                detail_url=detail_url if is_last else None,
                detail_link_label=detail_link_label if is_last else None,
                footer_markdown=footer_markdown if is_last else None,
                template=template,
                secret=self.secret,
            )
            payload_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            if payload_bytes >= FEISHU_MAX_PAYLOAD_BYTES:
                raise ValueError(
                    f"Feishu card payload #{idx} is {payload_bytes} bytes "
                    f"(limit: {FEISHU_MAX_PAYLOAD_BYTES} bytes)"
                )
            payloads.append(payload)

        return payloads

    def send_digest(
        self,
        *,
        title: str,
        subtitle: str,
        markdown_content: str,
        detail_url: str | None = None,
        detail_link_label: str | None = None,
        footer_markdown: str | None = None,
        template: str = "blue",
    ) -> list[dict[str, Any]]:
        """Send digest cards sequentially to Feishu webhook with retries."""
        payloads = self.build_cards(
            title=title,
            subtitle=subtitle,
            markdown_content=markdown_content,
            detail_url=detail_url,
            detail_link_label=detail_link_label,
            footer_markdown=footer_markdown,
            template=template,
        )

        responses: list[dict[str, Any]] = []
        for idx, payload in enumerate(payloads, start=1):
            logger.info("Sending Feishu card %d/%d", idx, len(payloads))
            resp_json = self._post_with_retry(payload)
            responses.append(resp_json)
            if idx < len(payloads):
                time.sleep(0.5)

        return responses

    def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.session.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                code = data.get("code", data.get("StatusCode", 0))
                if code != 0:
                    msg = data.get("msg", data.get("StatusMessage", "unknown error"))
                    raise RuntimeError(f"Feishu webhook rejected payload (code={code}): {msg}")
                return data
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < 2:
                    wait_sec = 2 ** (attempt + 1)
                    logger.warning("Feishu POST failed (%s); retrying in %ds", exc, wait_sec)
                    time.sleep(wait_sec)
            except RuntimeError:
                raise

        raise RuntimeError(f"Feishu webhook delivery failed after 3 attempts: {last_err}")
