"""Route classified emails to teams and assign priority levels."""

from __future__ import annotations

from email_triage.models import Classification, RouteDecision


# ---------------------------------------------------------------------------
# Routing table: category -> (team/queue, priority)
# ---------------------------------------------------------------------------

_ROUTING_TABLE: dict[str, tuple[str, str]] = {
    "Sales":       ("sales-inbox",      "normal"),
    "Support":     ("support-queue",    "high"),
    "Billing":     ("billing-queue",    "high"),
    "Careers":     ("hr-inbox",         "low"),
    "Partnership": ("partnerships-inbox", "normal"),
    "Legal":       ("legal-inbox",      "high"),
    "Spam":        ("spam-folder",      "low"),
    "Other":       ("general-inbox",    "normal"),
}


def route(classification: Classification) -> RouteDecision:
    """Determine the destination team and priority for a classified email.

    Looks up the category in the routing table. Falls back to the "Other"
    row if the category is somehow absent (defensive coding).

    Args:
        classification: The classification result for an email.

    Returns:
        A RouteDecision with the assigned team and priority.
    """
    team, priority = _ROUTING_TABLE.get(
        classification.category,
        _ROUTING_TABLE["Other"],
    )
    return RouteDecision(
        email_id=classification.email_id,
        category=classification.category,
        team=team,
        priority=priority,
    )


def routing_table() -> dict[str, tuple[str, str]]:
    """Return a copy of the full routing table.

    Returns:
        Mapping of category name to ``(team, priority)`` tuples.
    """
    return dict(_ROUTING_TABLE)
