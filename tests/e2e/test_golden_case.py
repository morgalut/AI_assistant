"""Opt-in real golden-case E2E test.

This test sends the five supplied PDFs through the actual FastAPI composition:

    filesystem PDFs -> PyMuPDF -> OpenAI structured extraction -> consistency
    -> ClinicalFacts -> evidence -> deterministic C1-C4 -> reason -> HTTP

It performs real provider calls and is therefore opt-in.

Run with:

    RUN_GOLDEN_E2E=1 uv run python -m pytest tests/e2e/test_golden_case.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


GOLDEN_DIR = Path("data/input/golden_case")

DOCUMENTS = (
    (
        "01_Prior_Auth_Request_Form",
        "PRIOR_AUTH",
        GOLDEN_DIR / "01_Prior_Auth_Request_Form.pdf",
    ),
    (
        "02_Clinical_Notes_H_and_P",
        "CLINICAL_NOTES",
        GOLDEN_DIR / "02_Clinical_Notes_H_and_P.pdf",
    ),
    (
        "03_CT_Chest_Report",
        "CT_CHEST",
        GOLDEN_DIR / "03_CT_Chest_Report.pdf",
    ),
    (
        "04_Laboratory_Results",
        "LAB_RESULTS",
        GOLDEN_DIR / "04_Laboratory_Results.pdf",
    ),
    (
        "05_Pulmonary_Function_Tests",
        "PFT",
        GOLDEN_DIR / "05_Pulmonary_Function_Tests.pdf",
    ),
)


def _skip_reason() -> str | None:
    if os.getenv("RUN_GOLDEN_E2E") != "1":
        return "Set RUN_GOLDEN_E2E=1 to enable real provider E2E execution."

    missing = [str(path) for _, _, path in DOCUMENTS if not path.is_file()]
    if missing:
        return "Golden-case PDFs are missing: " + ", ".join(missing)

    get_settings.cache_clear()
    if not get_settings().openai_configured:
        return "OPENAI_API_KEY is not configured."

    return None


@pytest.mark.e2e
@pytest.mark.skipif(
    _skip_reason() is not None,
    reason=_skip_reason() or "golden E2E disabled",
)
def test_golden_case_through_actual_system() -> None:
    run_id = "golden-case-e2e"

    application = create_app()

    payload = {
        "run_id": run_id,
        "documents": [
            {
                "document_id": document_id,
                "document_type": document_type,
                "path": str(path),
            }
            for document_id, document_type, path in DOCUMENTS
        ],
    }

    with TestClient(application) as client:
        review_response = client.post(
            "/api/v1/cases/PA-2025-847291/review",
            json=payload,
        )

        assert review_response.status_code == 200, review_response.text

        body = review_response.json()

        assert body["case_id"] == "PA-2025-847291"
        assert body["patient"]["mrn"] == "847291"
        assert body["patient"]["date_of_birth"] == "1952-03-15"
        assert body["request"]["cpt_codes"] == [
            "31629",
            "31632",
            "77012",
        ]
        assert body["clinical_summary"]["nodule_size"] == "18 x 15 mm"
        assert body["clinical_summary"]["lung_rads"] == "4B"
        assert body["clinical_summary"]["suv_max"] == pytest.approx(4.2)
        assert body["clinical_summary"]["fev1_percent"] == pytest.approx(62.0)
        assert body["clinical_summary"]["dlco_percent"] == pytest.approx(58.0)
        assert body["clinical_summary"]["coagulation_status"] == "Normal"
        assert body["recommendation"]["status"] == "APPROVE"

        run_response = client.get(
            f"/api/v1/runs/{run_id}"
        )
        assert run_response.status_code == 200, run_response.text

        run = run_response.json()
        assert run["run_id"] == run_id
        assert run["case_id"] == "PA-2025-847291"
        assert run["status"] == "COMPLETED"
        assert run["document_count"] == 5
        assert run["decision_status"] == body["recommendation"]["status"]

        events_response = client.get(
            f"/api/v1/runs/{run_id}/events"
        )
        assert events_response.status_code == 200, events_response.text

        events_body = events_response.json()
        assert events_body["total"] > 0

        stages = {
            event["stage"]
            for event in events_body["events"]
        }

        assert {
            "review",
            "parsing",
            "parsing_quality",
            "extraction",
            "consistency",
            "assembly",
            "evidence",
            "criteria",
            "decision",
            "reason",
        }.issubset(stages)

        # Operational inspection must not expose patient identity/clinical data.
        forbidden_keys = {
            "patient",
            "patient_name",
            "date_of_birth",
            "dob",
            "mrn",
            "clinical_facts",
            "evidence",
            "prompt",
            "raw_response",
            "document_text",
        }

        for event in events_body["events"]:
            assert forbidden_keys.isdisjoint(event.keys())
            assert forbidden_keys.isdisjoint(event["attributes"].keys())
