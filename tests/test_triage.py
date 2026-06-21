"""Tests for the email triage pipeline.

Run without pytest:
    PYTHONPATH=<repo_dir>:<repo_dir>/tests python3 -c \
        "import test_triage as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('TESTS OK')"

Or with pytest:
    pytest tests/
"""

from __future__ import annotations

from email_triage.classifier import classify_deterministic
from email_triage.evaluator import evaluate
from email_triage.models import (
    Classification,
    Email,
    VALID_CATEGORIES,
    VALID_PRIORITIES,
)
from email_triage.routing import route, routing_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_email(
    email_id: str,
    subject: str,
    body: str,
    true_label: str | None = None,
) -> Email:
    """Create a minimal Email for testing."""
    return Email(
        id=email_id,
        sender="test@example.com",
        subject=subject,
        body=body,
        true_label=true_label,
    )


# ---------------------------------------------------------------------------
# Classifier tests
# ---------------------------------------------------------------------------


def test_classifier_returns_valid_category() -> None:
    """classify_deterministic must always return a category in VALID_CATEGORIES."""
    email = _make_email("t001", "Hello world", "Just a test message.")
    clf = classify_deterministic(email)
    assert clf.category in VALID_CATEGORIES, (
        f"Expected a valid category, got '{clf.category}'"
    )
    assert clf.email_id == "t001"


def test_classifier_detects_spam() -> None:
    """Spam keywords should map to the Spam category."""
    email = _make_email(
        "t002",
        "Congratulations you won a prize",
        "Click here to claim your free gift. Limited time offer. Act now!",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Spam", (
        f"Expected 'Spam', got '{clf.category}'"
    )


def test_classifier_detects_support() -> None:
    """Support keywords should map to the Support category."""
    email = _make_email(
        "t003",
        "Bug report: app crashes on login",
        "There is an error when I try to log in. The app crashes every time. Please help.",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Support", (
        f"Expected 'Support', got '{clf.category}'"
    )


def test_classifier_detects_billing() -> None:
    """Billing keywords should map to the Billing category."""
    email = _make_email(
        "t004",
        "Invoice overdue — please action",
        "Your invoice is overdue. The payment of $500 is outstanding. Please pay now.",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Billing", (
        f"Expected 'Billing', got '{clf.category}'"
    )


def test_classifier_detects_careers() -> None:
    """Careers keywords should map to the Careers category."""
    email = _make_email(
        "t005",
        "Job application for Software Engineer role",
        "I am writing to apply for the position. Please find my resume and cover letter attached.",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Careers", (
        f"Expected 'Careers', got '{clf.category}'"
    )


def test_classifier_detects_legal() -> None:
    """Legal keywords should map to the Legal category."""
    email = _make_email(
        "t006",
        "Legal notice regarding breach of contract",
        "We act as legal counsel. This is a formal legal notice about a breach of contract.",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Legal", (
        f"Expected 'Legal', got '{clf.category}'"
    )


def test_classifier_defaults_to_other() -> None:
    """Emails with no keyword matches should default to 'Other'."""
    email = _make_email(
        "t007",
        "Regarding tomorrow's meeting",
        "Could we move the Tuesday sync to Wednesday morning instead?",
    )
    clf = classify_deterministic(email)
    assert clf.category == "Other", (
        f"Expected 'Other' for no-match email, got '{clf.category}'"
    )


def test_classifier_confidence_in_range() -> None:
    """Confidence score must be in [0.0, 1.0] when present."""
    email = _make_email(
        "t008",
        "Pricing and demo request",
        "We want to buy the enterprise plan and would like a demo and a quote.",
    )
    clf = classify_deterministic(email)
    assert clf.confidence is not None
    assert 0.0 <= clf.confidence <= 1.0, (
        f"Confidence out of range: {clf.confidence}"
    )


# ---------------------------------------------------------------------------
# Routing tests
# ---------------------------------------------------------------------------


def test_routing_maps_all_categories() -> None:
    """Every valid category must map to a team and a valid priority."""
    table = routing_table()
    for category in VALID_CATEGORIES:
        assert category in table, f"Category '{category}' missing from routing table"
        team, priority = table[category]
        assert isinstance(team, str) and team, (
            f"Team for '{category}' must be a non-empty string"
        )
        assert priority in VALID_PRIORITIES, (
            f"Priority '{priority}' for '{category}' is not valid"
        )


def test_routing_support_is_high_priority() -> None:
    """Support emails must be routed as high priority."""
    clf = Classification(email_id="r001", category="Support", reason="test")
    decision = route(clf)
    assert decision.priority == "high", (
        f"Support should be high priority, got '{decision.priority}'"
    )
    assert decision.team == "support-queue"


def test_routing_spam_is_low_priority() -> None:
    """Spam emails must be routed as low priority."""
    clf = Classification(email_id="r002", category="Spam", reason="test")
    decision = route(clf)
    assert decision.priority == "low", (
        f"Spam should be low priority, got '{decision.priority}'"
    )


def test_routing_legal_is_high_priority() -> None:
    """Legal emails must be routed as high priority."""
    clf = Classification(email_id="r003", category="Legal", reason="test")
    decision = route(clf)
    assert decision.priority == "high", (
        f"Legal should be high priority, got '{decision.priority}'"
    )


def test_routing_careers_is_low_priority() -> None:
    """Careers emails must be routed as low priority."""
    clf = Classification(email_id="r004", category="Careers", reason="test")
    decision = route(clf)
    assert decision.priority == "low", (
        f"Careers should be low priority, got '{decision.priority}'"
    )


def test_routing_preserves_email_id() -> None:
    """Route decision must carry the same email_id as the classification."""
    clf = Classification(email_id="r005", category="Sales", reason="test")
    decision = route(clf)
    assert decision.email_id == "r005"


# ---------------------------------------------------------------------------
# Evaluator tests
# ---------------------------------------------------------------------------


def test_evaluator_perfect_accuracy() -> None:
    """Evaluator should report 1.0 accuracy when all predictions are correct."""
    emails = [
        _make_email("e001", "s", "b", true_label="Sales"),
        _make_email("e002", "s", "b", true_label="Support"),
        _make_email("e003", "s", "b", true_label="Spam"),
    ]
    classifications = [
        Classification(email_id="e001", category="Sales"),
        Classification(email_id="e002", category="Support"),
        Classification(email_id="e003", category="Spam"),
    ]
    report = evaluate(emails, classifications)
    assert report.total == 3
    assert report.correct == 3
    assert report.accuracy == 1.0, f"Expected 1.0 accuracy, got {report.accuracy}"


def test_evaluator_partial_accuracy() -> None:
    """Evaluator should report correct fraction when some predictions are wrong."""
    emails = [
        _make_email("e004", "s", "b", true_label="Sales"),
        _make_email("e005", "s", "b", true_label="Billing"),
        _make_email("e006", "s", "b", true_label="Legal"),
        _make_email("e007", "s", "b", true_label="Spam"),
    ]
    # Only the first two are correct
    classifications = [
        Classification(email_id="e004", category="Sales"),
        Classification(email_id="e005", category="Billing"),
        Classification(email_id="e006", category="Support"),   # wrong
        Classification(email_id="e007", category="Other"),     # wrong
    ]
    report = evaluate(emails, classifications)
    assert report.total == 4
    assert report.correct == 2
    assert abs(report.accuracy - 0.5) < 0.001, (
        f"Expected 0.5 accuracy, got {report.accuracy}"
    )


def test_evaluator_zero_accuracy() -> None:
    """Evaluator should report 0.0 accuracy when all predictions are wrong."""
    emails = [
        _make_email("e008", "s", "b", true_label="Sales"),
        _make_email("e009", "s", "b", true_label="Billing"),
    ]
    classifications = [
        Classification(email_id="e008", category="Spam"),
        Classification(email_id="e009", category="Other"),
    ]
    report = evaluate(emails, classifications)
    assert report.accuracy == 0.0, f"Expected 0.0, got {report.accuracy}"


def test_evaluator_skips_unlabeled_emails() -> None:
    """Emails without true_label must not be counted in eval totals."""
    emails = [
        _make_email("e010", "s", "b", true_label="Sales"),
        _make_email("e011", "s", "b", true_label=None),   # unlabeled
    ]
    classifications = [
        Classification(email_id="e010", category="Sales"),
        Classification(email_id="e011", category="Other"),
    ]
    report = evaluate(emails, classifications)
    assert report.total == 1, f"Expected 1 total (unlabeled skipped), got {report.total}"
    assert report.correct == 1


def test_evaluator_per_category_metrics_present() -> None:
    """EvalReport must include per-category metrics for all VALID_CATEGORIES."""
    emails = [_make_email("e012", "s", "b", true_label="Sales")]
    classifications = [Classification(email_id="e012", category="Sales")]
    report = evaluate(emails, classifications)
    reported_cats = {m.category for m in report.per_category}
    for cat in VALID_CATEGORIES:
        assert cat in reported_cats, f"Missing per-category metrics for '{cat}'"


def test_evaluator_precision_recall_correct() -> None:
    """Precision and recall for a known set must be mathematically correct."""
    # 2 true Sales, 1 predicted Sales is wrong (it's Billing), 1 predicted Other
    # Sales: TP=1, FP=0, FN=1 → precision=1.0, recall=0.5
    emails = [
        _make_email("f001", "s", "b", true_label="Sales"),
        _make_email("f002", "s", "b", true_label="Billing"),
        _make_email("f003", "s", "b", true_label="Sales"),
    ]
    classifications = [
        Classification(email_id="f001", category="Sales"),    # TP for Sales
        Classification(email_id="f002", category="Sales"),    # FP for Sales (true=Billing)
        Classification(email_id="f003", category="Other"),    # FN for Sales
    ]
    report = evaluate(emails, classifications)
    sales_metrics = next(m for m in report.per_category if m.category == "Sales")
    # TP=1, FP=1, FN=1 → precision=0.5, recall=0.5
    assert abs(sales_metrics.precision - 0.5) < 0.01, (
        f"Expected Sales precision=0.5, got {sales_metrics.precision}"
    )
    assert abs(sales_metrics.recall - 0.5) < 0.01, (
        f"Expected Sales recall=0.5, got {sales_metrics.recall}"
    )


# ---------------------------------------------------------------------------
# Model validation tests
# ---------------------------------------------------------------------------


def test_classification_rejects_invalid_category() -> None:
    """Classification constructor must raise ValueError for unknown categories."""
    raised = False
    try:
        Classification(email_id="x", category="Nonsense")
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for invalid category"


def test_route_decision_rejects_invalid_priority() -> None:
    """RouteDecision constructor must raise ValueError for unknown priorities."""
    from email_triage.models import RouteDecision

    raised = False
    try:
        RouteDecision(email_id="x", category="Sales", team="sales", priority="urgent")
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for invalid priority"


# ---------------------------------------------------------------------------
# Runner (when executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_functions = [
        name for name in sorted(dir())
        if name.startswith("test_") and callable(globals().get(name))
    ]
    passed = 0
    failed = 0
    for name in test_functions:
        try:
            globals()[name]()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL  {name}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)
