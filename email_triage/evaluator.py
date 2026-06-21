"""Evaluate classifier accuracy against ground-truth labeled emails."""

from __future__ import annotations

from collections import defaultdict

from email_triage.models import (
    CategoryMetrics,
    Classification,
    Email,
    EvalReport,
    VALID_CATEGORIES,
)


def evaluate(
    emails: list[Email],
    classifications: list[Classification],
) -> EvalReport:
    """Compute accuracy, per-category precision/recall, and a confusion summary.

    Only emails that have a non-None ``true_label`` are included in the
    evaluation. Emails without labels are silently skipped.

    Args:
        emails: List of Email objects, some of which carry ``true_label``.
        classifications: Corresponding Classification results (same order is
            not required — matched by ``email_id``).

    Returns:
        An EvalReport with overall accuracy and per-category metrics.
    """
    # Build a lookup: email_id -> true_label
    label_map: dict[str, str] = {
        e.id: e.true_label
        for e in emails
        if e.true_label is not None
    }

    # Build a lookup: email_id -> predicted category
    pred_map: dict[str, str] = {c.email_id: c.category for c in classifications}

    # Confusion matrix: confusion[true][pred] = count
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    total = 0
    correct = 0

    for email_id, true_label in label_map.items():
        if email_id not in pred_map:
            continue  # Skip if no prediction exists for this email
        predicted = pred_map[email_id]
        confusion[true_label][predicted] += 1
        total += 1
        if predicted == true_label:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0

    # Per-category precision and recall
    per_category: list[CategoryMetrics] = []
    for category in VALID_CATEGORIES:
        # True positives: predicted=category AND true=category
        tp = confusion[category].get(category, 0)
        # False positives: predicted=category but true!=category
        fp = sum(
            confusion[true][category]
            for true in confusion
            if true != category
        )
        # False negatives: true=category but predicted!=category
        fn = sum(
            count
            for pred, count in confusion[category].items()
            if pred != category
        )

        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        per_category.append(
            CategoryMetrics(
                category=category,
                precision=round(precision, 3),
                recall=round(recall, 3),
                support=support,
            )
        )

    # Convert defaultdicts to plain dicts for the report
    plain_confusion: dict[str, dict[str, int]] = {
        true: dict(preds) for true, preds in confusion.items()
    }

    return EvalReport(
        total=total,
        correct=correct,
        accuracy=round(accuracy, 4),
        per_category=per_category,
        confusion=plain_confusion,
    )
