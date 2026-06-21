# email-triage

**Classify inbound emails, route them to the right queue, and measure classifier accuracy — all offline, zero dependencies.**

---

## What it does

`email-triage` is a production-shaped pipeline with three stages and a built-in eval harness:

```
Inbox JSON
    │
    ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ Classify │───▶│  Route   │───▶│ Evaluate │
│          │    │          │    │          │
│ keyword  │    │ category │    │ accuracy │
│ rules or │    │ → team + │    │ precision│
│ LLM path │    │ priority │    │ recall   │
└──────────┘    └──────────┘    └──────────┘
    │
    ▼
Markdown report  (reports/triage_report.md)
```

**Categories:** Sales · Support · Billing · Careers · Partnership · Legal · Spam · Other

**What makes it useful as a portfolio piece:** the eval harness. Drop a labeled inbox JSON in, run the pipeline, and get a per-category precision/recall table and confusion matrix in a Markdown report — ready to compare a deterministic baseline against an LLM-backed classifier.

---

## Quickstart

Requires **Python 3.11+**. No third-party packages needed for the default mode.

```bash
git clone https://github.com/mirceastegaru/email-triage
cd email-triage

# Classify + route + evaluate the sample inbox
python -m email_triage data/sample_inbox.json --out reports

# View the report
cat reports/triage_report.md
```

**Optional: LLM mode** (requires an API key)

```bash
pip install "email-triage[llm]"
export ANTHROPIC_API_KEY=sk-...

python -m email_triage data/sample_inbox.json --out reports --mode llm
```

### Expected output

```
Report written to: reports/triage_report.md
```

---

## Sample output (excerpt)

```
## Per-Email Results

| # | Subject                                | Category    | Priority | Team                |
|---|----------------------------------------|-------------|----------|---------------------|
| 1 | Pricing enquiry — enterprise plan      | Sales       | NORMAL   | sales-inbox         |
| 2 | Dashboard keeps crashing on load       | Support     | HIGH     | support-queue       |
| 3 | Outstanding invoice #INV-2024-889      | Billing     | HIGH     | billing-queue       |
| 7 | Legal notice — potential breach of...  | Legal       | HIGH     | legal-inbox         |
| 6 | Congratulations — you have been sel... | Spam        | LOW      | spam-folder         |

## Accuracy Summary

- **Total evaluated:** 12
- **Correctly classified:** 12
- **Overall accuracy:** 100.0%

| Category    | Precision | Recall | Support |
|-------------|-----------|--------|---------|
| Sales       | 1.000     | 1.000  | 1       |
| Support     | 1.000     | 1.000  | 2       |
| Billing     | 1.000     | 1.000  | 2       |
| Spam        | 1.000     | 1.000  | 2       |
```

See [`reports/sample_triage_report.md`](reports/sample_triage_report.md) for the full committed output.

---

## Project layout

```
email-triage/
├── email_triage/
│   ├── __init__.py        # Package version
│   ├── __main__.py        # python -m email_triage entry point
│   ├── models.py          # Email, Classification, EvalReport dataclasses
│   ├── classifier.py      # Deterministic (offline) + optional LLM classifier
│   ├── routing.py         # Category → team/queue + priority routing table
│   ├── evaluator.py       # Accuracy, precision, recall, confusion matrix
│   └── pipeline.py        # Orchestrator + CLI (argparse)
├── data/
│   └── sample_inbox.json  # 12 synthetic labeled emails
├── reports/
│   └── sample_triage_report.md   # Committed sample output
├── tests/
│   └── test_triage.py     # Tests runnable with or without pytest
├── pyproject.toml
├── LICENSE                # MIT
└── README.md
```

---

## CLI reference

```
python -m email_triage <inbox.json> [--out <dir>] [--mode <mode>] [--report-name <name>]

Arguments:
  inbox             Path to the inbox JSON file (list of email objects)

Options:
  --out DIR         Output directory for the report (default: reports/)
  --mode MODE       Classifier mode: deterministic (default) or llm
  --report-name     Report filename (default: triage_report.md)
```

### Inbox JSON format

```json
[
  {
    "id": "email-001",
    "sender": "someone@example.com",
    "subject": "Pricing enquiry",
    "body": "Could you send us a quote?",
    "true_label": "Sales"
  }
]
```

`true_label` is optional. When present on any email, the pipeline computes
accuracy metrics and adds the eval section to the report.

---

## Running the tests

```bash
# Without pytest (standard library only)
PYTHONPATH=. python3 -c \
  "import tests.test_triage as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('TESTS OK')"

# With pytest
pip install "email-triage[dev]"
pytest
```

---

## Architecture notes

- **Offline by default.** The deterministic classifier uses keyword/rule matching
  — no network calls, no API keys, no dependencies beyond the standard library.
- **Pluggable classifier.** Pass `--mode llm` to use a language model. The
  `anthropic` package is imported lazily at call-time; the deterministic path
  never touches it.
- **Eval harness as a first-class citizen.** Accuracy, per-category
  precision/recall, and a confusion matrix are computed whenever `true_label`
  fields are present. This lets you benchmark any classifier variant against
  the same labeled dataset.
- **Pure dataclasses.** `models.py` carries no framework dependencies —
  `Email`, `Classification`, and `EvalReport` are plain Python and trivially
  serialisable.

---

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Mircea Stegaru
