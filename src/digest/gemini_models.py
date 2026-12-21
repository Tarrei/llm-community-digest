"""Dynamic Gemini model discovery, capability ranking, and resilient invocation.

Before each summarization run, queries `client.models.list()` to inspect all
models currently accessible to the configured `GEMINI_API_KEY`, filters to
general text-generation Gemini models, ranks them from strongest to lightest,
and invokes the highest-ranked usable model (automatically stepping down if a
model is unavailable on the key's quota tier or hits transient 503 peaks).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Used only if `client.models.list()` itself fails or returns no eligible models.
STATIC_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-pro",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

# Non-text, specialized, or unsuitable model patterns for structured Chinese digests.
EXCLUDED_MODEL_RE = re.compile(
    r"(?i)(?:"
    r"embedding|embed-|imagen|veo|tts|audio|live|image|vision|"
    r"aqa|bisection|robotics|computer-use|deep-research|learnlm|"
    r"gemma|palm|bison|gecko|text-|chat-|code-"
    r")"
)

NUMERIC_VERSION_RE = re.compile(r"gemini-(\d+(?:\.\d+)?)")
DATED_SUFFIX_RE = re.compile(r"-(?:\d{3}|00\d|exp-\d{2}-\d{2}|\d{2}-\d{4})$")
PREVIEW_RE = re.compile(r"(?i)(?:preview|exp|experimental)")


@dataclass(frozen=True)
class ModelCandidate:
    """Normalized metadata for a discovered Gemini model."""

    model_id: str
    display_name: str = ""
    input_token_limit: int = 0
    output_token_limit: int = 0
    thinking: bool = False
    supported_actions: tuple[str, ...] = ()


def normalize_model_id(raw_name: str) -> str:
    """Strip leading 'models/' prefix from Gemini API model resource names."""
    name = (raw_name or "").strip()
    if name.startswith("models/"):
        return name[len("models/") :]
    return name


def is_eligible_text_model(candidate: ModelCandidate) -> bool:
    """Return True if a discovered model is suitable for technical text summarization."""
    mid = candidate.model_id.lower()
    if not mid.startswith("gemini-"):
        return False
    if EXCLUDED_MODEL_RE.search(mid):
        return False
    # If API advertises supported_actions, require generateContent
    if candidate.supported_actions and not any(
        a.lower() == "generatecontent" for a in candidate.supported_actions
    ):
        return False
    # Require comfortable context window (>= 32K) when metadata is available
    if candidate.input_token_limit and candidate.input_token_limit < 32_000:
        return False
    return True


def score_gemini_model(candidate: ModelCandidate) -> tuple[float, int, int, int, str]:
    """Compute a deterministic capability ranking tuple (higher = better model).

    Ranking prioritizes:
    1. Overall capability score = generation_weight + model_tier_bonus + thinking/stability adjustments.
       - Newer major/minor generations outrank older ones of the same tier.
       - Within the same generation: ultra/neon > pro > carbon > helium > flash > hydrogen > lite.
    2. Output token capacity (favors models able to generate rich detailed Markdown reports).
    3. Input token capacity (favors 1M+ context models).
    4. Canonical/stable alias over dated snapshot or experimental suffix.
    """
    mid = candidate.model_id.lower()

    # 1. Generation score
    ver_match = NUMERIC_VERSION_RE.search(mid)
    if ver_match:
        gen_num = float(ver_match.group(1))
    elif "neon" in mid or "carbon" in mid or "helium" in mid or "hydrogen" in mid:
        gen_num = 4.0
    else:
        gen_num = 1.0

    # 2. Tier bonus within generation
    if "ultra" in mid:
        tier_bonus = 36.0
    elif "neon" in mid:
        tier_bonus = 35.0
    elif re.search(r"(?:^|-)pro(?:$|-)", mid):
        tier_bonus = 32.0
    elif "carbon" in mid:
        tier_bonus = 30.0
    elif "helium" in mid:
        tier_bonus = 26.0
    elif "flash-lite" in mid or re.search(r"(?:^|-)lite(?:$|-)", mid) or "nano" in mid:
        tier_bonus = 10.0
    elif "flash" in mid:
        tier_bonus = 22.0
    elif "hydrogen" in mid:
        tier_bonus = 20.0
    else:
        tier_bonus = 15.0

    # 3. Small refinements
    thinking_bonus = 1.5 if candidate.thinking else 0.0
    is_dated_or_exp = bool(DATED_SUFFIX_RE.search(mid))
    is_preview = bool(PREVIEW_RE.search(mid))
    is_latest_alias = mid.endswith("-latest")

    # Prefer canonical name over dated snapshot or -latest alias when same family/tier
    stability_bonus = 0.0
    if is_dated_or_exp:
        stability_bonus -= 0.8
    if is_preview:
        stability_bonus -= 0.3
    if is_latest_alias:
        stability_bonus -= 0.2

    overall = round(gen_num * 10.0 + tier_bonus + thinking_bonus + stability_bonus, 3)
    canonical_rank = 0 if (is_dated_or_exp or is_latest_alias) else 1

    return (
        overall,
        candidate.output_token_limit,
        candidate.input_token_limit,
        canonical_rank,
        mid,
    )


def _extract_candidate(raw_model: Any) -> ModelCandidate | None:
    """Convert a google-genai Model object (or dict) into a ModelCandidate."""
    if isinstance(raw_model, dict):
        name = raw_model.get("name", "")
        display_name = raw_model.get("display_name") or ""
        in_lim = int(raw_model.get("input_token_limit") or 0)
        out_lim = int(raw_model.get("output_token_limit") or 0)
        thinking = bool(raw_model.get("thinking"))
        actions = tuple(str(a) for a in (raw_model.get("supported_actions") or ()))
    else:
        name = getattr(raw_model, "name", "") or ""
        display_name = getattr(raw_model, "display_name", "") or ""
        in_lim = int(getattr(raw_model, "input_token_limit", 0) or 0)
        out_lim = int(getattr(raw_model, "output_token_limit", 0) or 0)
        thinking = bool(getattr(raw_model, "thinking", False))
        raw_actions = getattr(raw_model, "supported_actions", None) or ()
        actions = tuple(str(a) for a in raw_actions)

    model_id = normalize_model_id(name)
    if not model_id:
        return None
    return ModelCandidate(
        model_id=model_id,
        display_name=display_name,
        input_token_limit=in_lim,
        output_token_limit=out_lim,
        thinking=thinking,
        supported_actions=actions,
    )


def _family_dedup_key(model_id: str) -> str:
    """Collapse numeric pinned snapshots (e.g. -001, -002) onto their canonical family."""
    key = re.sub(r"-\d{3}$", "", model_id.lower())
    key = re.sub(r"-latest$", "", key)
    return key


def rank_discovered_models(
    raw_models: list[Any],
    *,
    preferred_model: str = "auto",
    fallback_models: tuple[str, ...] = STATIC_FALLBACK_MODELS,
    max_candidates: int = 10,
) -> list[str]:
    """Filter, score, deduplicate, and order available Gemini models from best to fallback."""
    eligible: list[ModelCandidate] = []
    for raw in raw_models:
        cand = _extract_candidate(raw)
        if cand is not None and is_eligible_text_model(cand):
            eligible.append(cand)

    eligible.sort(key=score_gemini_model, reverse=True)

    # Deduplicate pinned numeric snapshots when canonical alias already ranks higher
    ranked_ids: list[str] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()
    for cand in eligible:
        fam = _family_dedup_key(cand.model_id)
        if cand.model_id in seen_ids or fam in seen_families:
            continue
        ranked_ids.append(cand.model_id)
        seen_ids.add(cand.model_id)
        seen_families.add(fam)

    ordered: list[str] = []
    pref = (preferred_model or "").strip()
    if pref and pref.lower() != "auto":
        ordered.append(normalize_model_id(pref))

    for mid in ranked_ids:
        if mid not in ordered:
            ordered.append(mid)

    # Append static fallbacks only if discovery returned nothing
    if not ranked_ids:
        for mid in fallback_models:
            if mid not in ordered:
                ordered.append(mid)

    return ordered[: max(1, max_candidates)]


def discover_best_models(
    client: Any,
    *,
    preferred_model: str = "auto",
    fallback_models: tuple[str, ...] = STATIC_FALLBACK_MODELS,
    max_candidates: int = 10,
) -> list[str]:
    """Query `client.models.list()` and return ranked available Gemini model IDs."""
    try:
        raw_models = list(client.models.list())
        ranked = rank_discovered_models(
            raw_models,
            preferred_model=preferred_model,
            fallback_models=fallback_models,
            max_candidates=max_candidates,
        )
        logger.info(
            "Discovered %d total API models; selected %d ranked text Gemini candidate(s): %s",
            len(raw_models),
            len(ranked),
            ", ".join(ranked),
        )
        return ranked
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to list available Gemini models (%s); falling back to static model list.",
            exc,
        )
        return rank_discovered_models(
            [],
            preferred_model=preferred_model,
            fallback_models=fallback_models,
            max_candidates=max_candidates,
        )


def _is_fatal_auth_or_billing_error(err_str: str) -> bool:
    return any(
        token in err_str
        for token in ("401", "402", "403", "API_KEY_INVALID", "PERMISSION_DENIED")
    )


def _is_non_retryable_model_error(err_str: str) -> bool:
    """Return True if this specific model cannot serve the request and we should skip immediately."""
    lower = err_str.lower()
    if any(token in lower for token in ("404", "not_found", "is not found", "not supported for generatecontent")):
        return True
    # Free Tier zero-quota for a specific high-tier model (e.g., "limit: 0") -> skip immediately
    if ("429" in lower or "resource_exhausted" in lower) and (
        "limit: 0" in lower or "limit=0" in lower or "free_tier" in lower
    ):
        return True
    return False


def generate_content_with_best_model(
    *,
    api_key: str,
    system_instruction: str,
    user_prompt: str,
    preferred_model: str = "auto",
    fallback_models: tuple[str, ...] = STATIC_FALLBACK_MODELS,
    max_retries_per_model: int = 2,
    max_candidates: int = 10,
    context_label: str = "digest",
) -> tuple[str, str]:
    """Discover available Gemini models, rank by quality, and call the best usable model.

    Returns `(response_text, model_used)`.
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    candidates = discover_best_models(
        client,
        preferred_model=preferred_model,
        fallback_models=fallback_models,
        max_candidates=max_candidates,
    )

    last_err: Exception | None = None
    for candidate in candidates:
        for attempt in range(max_retries_per_model):
            try:
                logger.info(
                    "Calling Gemini model %s for %s (attempt %d/%d)",
                    candidate,
                    context_label,
                    attempt + 1,
                    max_retries_per_model,
                )
                response = client.models.generate_content(
                    model=candidate,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    logger.info("Successfully generated %s with model %s", context_label, candidate)
                    return text, candidate
                raise RuntimeError("Gemini returned empty response text")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_str = str(exc)
                if _is_fatal_auth_or_billing_error(err_str):
                    raise RuntimeError(f"Gemini API rejected request: {exc}") from exc
                if _is_non_retryable_model_error(err_str):
                    logger.warning(
                        "Gemini model %s unavailable/zero-quota for this key (%s); trying next best model immediately.",
                        candidate,
                        exc,
                    )
                    break
                if attempt + 1 < max_retries_per_model:
                    wait_sec = 3 * (attempt + 1)
                    logger.warning(
                        "Gemini model %s transient error (%s); retrying in %ds",
                        candidate,
                        exc,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                else:
                    logger.warning(
                        "Gemini model %s exhausted retries (%s); trying next best model.",
                        candidate,
                        exc,
                    )

    raise RuntimeError(
        f"Gemini generation failed across discovered models {candidates}: {last_err}"
    )
