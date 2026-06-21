"""Data models for the email triage pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


VALID_CATEGORIES: tuple[str, ...] = (
    "Sales",
    "Support",
    "Billing",
    "Careers",
    "Partnership",
    "Legal",
    "Spam",
    "Other",
)

VALID_PRIORITIES: tuple[str, ...] = ("high", "normal", "low")


@dataclass
class Email:
    """Represents an inbound email message.

    Attributes:
        id: Unique identifier for the email.
        sender: Email address of the sender.
        subject: Subject line of the email.
        body: Full plain-text body of the email.
        true_label: Ground-truth category label (used for evaluation).
    """

    id: str
    sender: str
    subject: str
    body: str
    true_label: Optional[str] = None


@dataclass
class Classification:
    """Result of classifying a single email.

    Attributes:
        email_id: ID of the email that was classified.
        category: Predicted category (one of VALID_CATEGORIES).
        confidence: Optional confidence score in [0.0, 1.0].
        reason: Short human-readable explanation of the classification.
    """

    email_id: str
    category: str
    confidence: Optional[float] = None
    reason: str = ""

    def __post_init__(self) -> None:
        """Validate category on construction."""
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{self.category}'. "
                f"Must be one of: {VALID_CATEGORIES}"
            )


@dataclass
class RouteDecision:
    """Routing decision for a classified email.

    Attributes:
        email_id: ID of the email being routed.
        category: The category used to determine the route.
        team: Name of the team or queue to route to.
        priority: Urgency level — 'high', 'normal', or 'low'.
    """

    email_id: str
    category: str
    team: str
    priority: str

    def __post_init__(self) -> None:
        """Validate priority on construction."""
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(
                f"Invalid priority '{self.priority}'. "
                f"Must be one of: {VALID_PRIORITIES}"
            )


@dataclass
class CategoryMetrics:
    """Precision, recall, and support for a single category.

    Attributes:
        category: The category name.
        precision: TP / (TP + FP).
        recall: TP / (TP + FN).
        support: Number of true instances of this category in the dataset.
    """

    category: str
    precision: float
    recall: float
    support: int


@dataclass
class EvalReport:
    """Aggregated evaluation report across all categories.

    Attributes:
        total: Total number of emails evaluated.
        correct: Number of correctly classified emails.
        accuracy: Overall accuracy in [0.0, 1.0].
        per_category: Per-category precision/recall metrics.
        confusion: Mapping of true_label -> predicted_label -> count.
    """

    total: int
    correct: int
    accuracy: float
    per_category: list[CategoryMetrics] = field(default_factory=list)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
