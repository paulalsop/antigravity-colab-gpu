"""Secret redaction helpers to prevent accidental credential leakage into LLM context."""

from __future__ import annotations

import re

# Patterns matching common cloud / AI / OAuth / tunnel secrets.
_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Cloudflare API tokens (account/user tokens)
    (re.compile(r"\bcfat_[A-Za-z0-9_-]{20,}\b"), "cfat_[REDACTED]"),
    # Anthropic / OpenAI / generic sk- keys (including sk-colab- unless redaction is disabled)
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "sk-[REDACTED]"),
    # Google OAuth access & refresh tokens
    (re.compile(r"\bya29\.[A-Za-z0-9._-]{20,}\b"), "ya29.[REDACTED]"),
    (re.compile(r"\b1//[A-Za-z0-9._-]{25,}\b"), "1//[REDACTED]"),
    # Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "AIza[REDACTED]"),
    # GitHub tokens
    (re.compile(r"\b(?:gho|ghp|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "gh_[REDACTED]"),
    # Hugging Face tokens
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "hf_[REDACTED]"),
    # Base64-encoded Cloudflare Tunnel tokens & JWTs
    (re.compile(r"\beyJ[A-Za-z0-9_-]{30,}(?:\.[A-Za-z0-9_-]{10,}){0,2}\b"), "eyJ[REDACTED_TOKEN]"),
    # Standalone Bearer tokens
    (re.compile(r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/=-]{16,})"), r"\1[REDACTED]"),
    # Explicit HTTP auth headers
    (
        re.compile(
            r"(?i)(\b(?:authorization|x-api-key|x-goog-colab-token|x-colab-runtime-proxy-token)\s*[:=]\s*(?:bearer\s+)?)([A-Za-z0-9._~+/=-]{16,})"
        ),
        r"\1[REDACTED]",
    ),
    # Env assignment of common secret variables
    (
        re.compile(
            r"(?i)(\b(?:CF_API_TOKEN|CLOUDFLARE_API_TOKEN|TUNNEL_TOKEN|ANTHROPIC_API_KEY|OPENAI_API_KEY|HF_TOKEN|GITHUB_TOKEN|REFRESH_TOKEN)\s*=\s*['\"]?)([^\s'\"]{12,})"
        ),
        r"\1[REDACTED]",
    ),
]


def redact_secrets(text: str) -> str:
    """Mask recognized credentials/tokens in text output."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out
