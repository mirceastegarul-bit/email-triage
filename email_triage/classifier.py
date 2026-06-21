"""Email classifier — deterministic (offline) and optional LLM-backed modes."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from email_triage.models import Classification, Email, VALID_CATEGORIES

if TYPE_CHECKING:
    pass  # anthropic imported lazily at call-time only


# ---------------------------------------------------------------------------
# Keyword rules for the deterministic classifier
# ---------------------------------------------------------------------------

_RULES: list[tuple[str, list[str]]] = [
    (
        "Spam",
        [
            "congratulations you won",
            "you have been selected",
            "click here to claim",
            "free gift",
            "limited time offer",
            "act now",
            "earn money fast",
            "unsubscribe",
            "no risk",
            "100% free",
            "winner",
        ],
    ),
    (
        "Careers",
        [
            "job application",
            "apply for",
            "open position",
            "hiring",
            "resume",
            "cv attached",
            "cover letter",
            "software engineer",
            "candidate",
            "referral",
            "talent",
            "recruiter",
        ],
    ),
    (
        "Billing",
        [
            "invoice",
            "payment",
            "overdue",
            "charge",
            "refund",
            "subscription fee",
            "billing",
            "credit card",
            "transaction",
            "receipt",
            "outstanding balance",
        ],
    ),
    (
        "Legal",
        [
            "legal notice",
            "cease and desist",
            "lawsuit",
            "litigation",
            "attorney",
            "counsel",
            "intellectual property",
            "breach of contract",
            "gdpr",
            "data protection",
            "compliance",
            "subpoena",
        ],
    ),
    (
        "Partnership",
        [
            "partnership",
            "collaborate",
            "joint venture",
            "co-market",
            "strategic alliance",
            "reseller",
            "affiliate",
            "integration",
            "api access",
            "white label",
        ],
    ),
    (
        "Sales",
        [
            "pricing",
            "demo",
            "quote",
            "trial",
            "upgrade",
            "enterprise plan",
            "buy",
            "purchase",
            "interested in your product",
            "sales team",
            "discount",
        ],
    ),
    (
        "Support",
        [
            "not working",
            "error",
            "bug",
            "issue",
            "help",
            "problem",
            "broken",
            "crash",
            "can't log in",
            "reset password",
            "unexpected behavior",
            "support ticket",
        ],
    ),
]


def _normalize(text: str) -> str:
    """Return lowercased, whitespace-normalized version of *text*.

    Args:
        text: Raw input string.

    Returns:
        Lowercase string with runs of whitespace collapsed to a single space.
    """
    return re.sub(r"\s+", " ", text.lower()).strip()


def _keyword_score(haystack: str, keywords: list[str]) -> int:
    """Count how many keywords from *keywords* appear in *haystack*.

    Args:
        haystack: Normalized text to search within.
        keywords: List of lowercase keyword phrases.

    Returns:
        Number of matching keywords.
    """
    return sum(1 for kw in keywords if kw in haystack)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_deterministic(email: Email) -> Classification:
    """Classify an email using keyword/rule-based heuristics (offline).

    Scans the combined subject and body for keyword matches against each
    category's rule set. The category with the most matches wins. Ties are
    broken by rule-list order. Falls back to "Other" when no keywords match.

    Args:
        email: The email to classify.

    Returns:
        A Classification with the predicted category and a short reason.
    """
    combined = _normalize(f"{email.subject} {email.body}")

    best_category = "Other"
    best_score = 0
    matched_kw: str = ""

    for category, keywords in _RULES:
        score = _keyword_score(combined, keywords)
        if score > best_score:
            best_score = score
            best_category = category
            # Record the first matching keyword for the reason string
            for kw in keywords:
                if kw in combined:
                    matched_kw = kw
                    break

    reason = (
        f"Matched {best_score} keyword(s) for '{best_category}'"
        + (f" (e.g. '{matched_kw}')" if matched_kw else "")
        if best_score > 0
        else "No category keywords matched; defaulting to 'Other'"
    )

    confidence = min(1.0, best_score / 3.0) if best_score > 0 else 0.0

    return Classification(
        email_id=email.id,
        category=best_category,
        confidence=round(confidence, 2),
        reason=reason,
    )


def classify_llm(email: Email) -> Classification:
    """Classify an email using a Claude language model (requires API key).

    This path lazily imports the ``anthropic`` package and reads
    ``ANTHROPIC_API_KEY`` from the environment at call time. It will raise
    ``ImportError`` if the ``anthropic`` package is not installed and
    ``EnvironmentError`` if the API key is absent.

    Args:
        email: The email to classify.

    Returns:
        A Classification derived from the model's structured response.

    Raises:
        ImportError: If the ``anthropic`` package is not installed.
        EnvironmentError: If ``ANTHROPIC_API_KEY`` is not set.
    """
    try:
        import anthropic  # noqa: PLC0415 — intentional lazy import
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for LLM classification. "
            "Install it with: pip install 'email-triage[llm]'"
        ) from exc

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set."
        )

    categories_str = ", ".join(VALID_CATEGORIES)
    prompt = (
        f"You are an email classifier. Classify the following email into "
        f"exactly one of these categories: {categories_str}.\n\n"
        f"Subject: {email.subject}\n\n"
        f"Body:\n{email.body}\n\n"
        f"Reply with ONLY a JSON object in this format:\n"
        f'{{"category": "<one of the categories above>", "reason": "<one sentence>"}}'
    )

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = message.content[0].text.strip()

    # Parse the JSON response
    import json  # noqa: PLC0415

    try:
        parsed = json.loads(raw)
        category = parsed.get("category", "Other")
        reason = parsed.get("reason", "")
        if category not in VALID_CATEGORIES:
            category = "Other"
            reason = f"Model returned unknown category; defaulted. Raw: {raw[:80]}"
    except json.JSONDecodeError:
        category = "Other"
        reason = f"Failed to parse model response. Raw: {raw[:80]}"

    return Classification(
        email_id=email.id,
        category=category,
        confidence=None,
        reason=reason,
    )


def classify(email: Email, mode: str = "deterministic") -> Classification:
    """Classify a single email using the specified mode.

    Args:
        email: The email to classify.
        mode: Either ``'deterministic'`` (default, offline) or ``'llm'``
              (requires ``anthropic`` package and ``ANTHROPIC_API_KEY``).

    Returns:
        A Classification for the email.

    Raises:
        ValueError: If *mode* is not one of the supported values.
    """
    if mode == "deterministic":
        return classify_deterministic(email)
    if mode == "llm":
        return classify_llm(email)
    raise ValueError(f"Unknown classifier mode '{mode}'. Use 'deterministic' or 'llm'.")
