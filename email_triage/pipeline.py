"""End-to-end email triage pipeline: classify, route, evaluate, report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from email_triage.classifier import classify
from email_triage.evaluator import evaluate
from email_triage.models import Classification, Email, EvalReport, RouteDecision
from email_triage.routing import route


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_emails(path: Path) -> list[Email]:
    """Load a list of Email objects from a JSON file.

    The JSON file must be a list of objects. Each object must have at minimum
    ``id``, ``sender``, ``subject``, and ``body`` keys. ``true_label`` is
    optional and used only for evaluation.

    Args:
        path: Path to the JSON inbox file.

    Returns:
        List of Email objects.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the JSON is malformed or missing required fields.
    """
    if not path.exists():
        raise FileNotFoundError(f"Inbox file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Inbox JSON must be a list of email objects.")

    emails: list[Email] = []
    for i, item in enumerate(raw):
        try:
            emails.append(
                Email(
                    id=str(item["id"]),
                    sender=str(item["sender"]),
                    subject=str(item["subject"]),
                    body=str(item["body"]),
                    true_label=item.get("true_label"),
                )
            )
        except KeyError as exc:
            raise ValueError(
                f"Email at index {i} is missing required field: {exc}"
            ) from exc

    return emails


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _priority_badge(priority: str) -> str:
    """Return a simple Markdown label for a priority level.

    Args:
        priority: One of 'high', 'normal', or 'low'.

    Returns:
        A short uppercase string label.
    """
    return {"high": "HIGH", "normal": "NORMAL", "low": "LOW"}.get(
        priority, priority.upper()
    )


def render_report(
    emails: list[Email],
    classifications: list[Classification],
    routes: list[RouteDecision],
    eval_report: EvalReport | None,
) -> str:
    """Render a Markdown triage report.

    Args:
        emails: Original emails (used to look up subjects for display).
        classifications: Classification for each email.
        routes: Routing decision for each email.
        eval_report: Optional evaluation report (only present when
            ground-truth labels are available).

    Returns:
        A Markdown-formatted string ready to write to a file.
    """
    email_map = {e.id: e for e in emails}
    class_map = {c.email_id: c for c in classifications}
    route_map = {r.email_id: r for r in routes}

    lines: list[str] = [
        "# Email Triage Report",
        "",
        "## Per-Email Results",
        "",
        "| # | Subject | Category | Priority | Team | Reason |",
        "|---|---------|----------|----------|------|--------|",
    ]

    for idx, email in enumerate(emails, start=1):
        clf = class_map.get(email.id)
        rte = route_map.get(email.id)
        if clf is None or rte is None:
            continue

        subject_short = (email.subject[:48] + "…") if len(email.subject) > 50 else email.subject
        reason_short = (clf.reason[:58] + "…") if len(clf.reason) > 60 else clf.reason
        badge = _priority_badge(rte.priority)

        lines.append(
            f"| {idx} | {subject_short} | {clf.category} | {badge} "
            f"| {rte.team} | {reason_short} |"
        )

    lines += [""]

    if eval_report is not None:
        pct = eval_report.accuracy * 100
        lines += [
            "## Accuracy Summary",
            "",
            f"- **Total evaluated:** {eval_report.total}",
            f"- **Correctly classified:** {eval_report.correct}",
            f"- **Overall accuracy:** {pct:.1f}%",
            "",
            "### Per-Category Metrics",
            "",
            "| Category | Precision | Recall | Support |",
            "|----------|-----------|--------|---------|",
        ]
        for m in eval_report.per_category:
            if m.support > 0:
                lines.append(
                    f"| {m.category} | {m.precision:.3f} | {m.recall:.3f} | {m.support} |"
                )

        if eval_report.confusion:
            lines += [
                "",
                "### Confusion Summary",
                "",
                "Rows = true label, Columns = predicted label.",
                "",
            ]
            all_cats = sorted(
                set(eval_report.confusion.keys())
                | {
                    pred
                    for preds in eval_report.confusion.values()
                    for pred in preds
                }
            )
            header = "| True \\ Pred | " + " | ".join(all_cats) + " |"
            divider = "|" + "---|" * (len(all_cats) + 1)
            lines += [header, divider]
            for true_cat in all_cats:
                row_cells = [
                    str(eval_report.confusion.get(true_cat, {}).get(pred, 0))
                    for pred in all_cats
                ]
                lines.append(f"| {true_cat} | " + " | ".join(row_cells) + " |")

    lines += ["", "---", "_Generated by email-triage pipeline._", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------


def run_pipeline(
    inbox_path: Path,
    out_dir: Path,
    mode: str = "deterministic",
    report_name: str = "triage_report.md",
) -> Path:
    """Run the full triage pipeline on an inbox file.

    Steps: load emails → classify → route → evaluate (if labels present)
    → render and write Markdown report.

    Args:
        inbox_path: Path to the JSON inbox file.
        out_dir: Directory where the Markdown report is written.
        mode: Classifier mode — ``'deterministic'`` or ``'llm'``.
        report_name: Filename for the output report.

    Returns:
        Path to the written report file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    emails = load_emails(inbox_path)

    classifications: list[Classification] = []
    routes: list[RouteDecision] = []

    for email in emails:
        clf = classify(email, mode=mode)
        classifications.append(clf)
        routes.append(route(clf))

    # Only evaluate if at least one email has a true_label
    labeled = [e for e in emails if e.true_label is not None]
    eval_report: EvalReport | None = None
    if labeled:
        eval_report = evaluate(emails, classifications)

    report_md = render_report(emails, classifications, routes, eval_report)

    report_path = out_dir / report_name
    report_path.write_text(report_md, encoding="utf-8")

    return report_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the email triage pipeline.

    Usage:
        python -m email_triage <inbox.json> [--out <dir>] [--mode <mode>]

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(
        prog="email-triage",
        description="Classify and route inbound emails; evaluate against labels.",
    )
    parser.add_argument(
        "inbox",
        type=Path,
        help="Path to the inbox JSON file (list of email objects).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports"),
        help="Output directory for the Markdown report (default: reports/).",
    )
    parser.add_argument(
        "--mode",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="Classifier mode (default: deterministic).",
    )
    parser.add_argument(
        "--report-name",
        default="triage_report.md",
        help="Filename for the output report (default: triage_report.md).",
    )

    args = parser.parse_args(argv)

    try:
        report_path = run_pipeline(
            inbox_path=args.inbox,
            out_dir=args.out,
            mode=args.mode,
            report_name=args.report_name,
        )
        print(f"Report written to: {report_path}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
