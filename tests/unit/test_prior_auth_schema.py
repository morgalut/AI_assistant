"""
Unit tests for the Prior Authorization extraction schema.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from app.extraction.schemas.prior_auth import (
    PriorAuthExtraction,
    PriorAuthFacility,
    PriorAuthPatient,
    PriorAuthProcedure,
    PriorAuthRequestDetails,
    PriorAuthRequestingProvider,
)


def test_empty_extraction_preserves_missing_information() -> None:
    """
    Missing document information must remain unknown rather than fabricated.
    """

    extraction = PriorAuthExtraction()

    assert extraction.patient.name is None
    assert extraction.patient.date_of_birth is None
    assert extraction.patient.mrn is None
    assert extraction.patient.member_id is None

    assert extraction.procedure.procedure_name is None
    assert extraction.procedure.cpt_codes == ()
    assert extraction.procedure.diagnosis_codes == ()
    assert extraction.procedure.requested_date is None


def test_complete_prior_auth_extraction() -> None:
    extraction = PriorAuthExtraction(
        patient=PriorAuthPatient(
            name="Margaret A. Johnson",
            date_of_birth=date(
                1958,
                4,
                12,
            ),
            mrn="847291",
            member_id="MEMBER-001",
        ),
        procedure=PriorAuthProcedure(
            procedure_name=(
                "Robotic-Assisted Transbronchial Lung Biopsy"
            ),
            cpt_codes=(
                "31629",
                "31632",
                "77012",
            ),
            diagnosis_codes=(
                "R91.1",
            ),
        ),
        requesting_provider=PriorAuthRequestingProvider(
            name="Example Physician",
            specialty="Pulmonology",
        ),
        facility=PriorAuthFacility(
            name="Example Medical Center",
        ),
        request=PriorAuthRequestDetails(
            authorization_number="PA-2025-847291",
        ),
    )

    assert extraction.patient.name == "Margaret A. Johnson"

    assert extraction.patient.mrn == "847291"

    assert extraction.procedure.procedure_name == (
        "Robotic-Assisted Transbronchial Lung Biopsy"
    )

    assert extraction.procedure.cpt_codes == (
        "31629",
        "31632",
        "77012",
    )

    assert extraction.procedure.diagnosis_codes == (
        "R91.1",
    )

    assert (
        extraction.request.authorization_number
        == "PA-2025-847291"
    )


def test_code_lists_are_normalized_to_tuples() -> None:
    """
    Structured LLM output commonly arrives as JSON arrays.

    The schema should accept those arrays while storing immutable tuples.
    """

    procedure = PriorAuthProcedure(
        cpt_codes=[
            "31629",
            "31632",
        ],
        diagnosis_codes=[
            "R91.1",
        ],
    )

    assert procedure.cpt_codes == (
        "31629",
        "31632",
    )

    assert procedure.diagnosis_codes == (
        "R91.1",
    )


def test_none_code_collection_becomes_empty_tuple() -> None:
    """
    JSON output may explicitly contain null for a collection.

    At the collection representation level, this becomes an empty immutable
    collection rather than causing downstream iteration failures.
    """

    procedure = PriorAuthProcedure(
        cpt_codes=None,
        diagnosis_codes=None,
    )

    assert procedure.cpt_codes == ()
    assert procedure.diagnosis_codes == ()


def test_schema_forbids_unexpected_fields() -> None:
    """
    Hallucinated or misspelled LLM fields must not silently enter the system.
    """

    with pytest.raises(
        ValidationError,
    ):
        PriorAuthExtraction(
            hallucinated_approval="APPROVE",
        )


def test_nested_schema_forbids_unexpected_fields() -> None:
    with pytest.raises(
        ValidationError,
    ):
        PriorAuthProcedure(
            procedure_name="Biopsy",
            medically_necessary=True,
        )


def test_schema_is_frozen() -> None:
    extraction = PriorAuthExtraction(
        patient=PriorAuthPatient(
            name="Margaret A. Johnson",
        ),
    )

    with pytest.raises(
        ValidationError,
    ):
        extraction.patient = PriorAuthPatient(
            name="Different Patient",
        )


def test_nested_models_are_frozen() -> None:
    patient = PriorAuthPatient(
        name="Margaret A. Johnson",
    )

    with pytest.raises(
        ValidationError,
    ):
        patient.name = "Different Patient"


def test_missing_boolean_decision_is_not_created() -> None:
    """
    The Prior Authorization extraction schema deliberately contains no
    authorization decision.

    Decision ownership belongs to the deterministic rule engine.
    """

    extraction = PriorAuthExtraction()

    assert not hasattr(
        extraction,
        "approved",
    )

    assert not hasattr(
        extraction,
        "decision",
    )

    assert not hasattr(
        extraction,
        "status",
    )


def test_model_dump_is_structured_and_serializable() -> None:
    extraction = PriorAuthExtraction(
        patient=PriorAuthPatient(
            name="Margaret A. Johnson",
            mrn="847291",
        ),
        procedure=PriorAuthProcedure(
            procedure_name="Robotic Lung Biopsy",
            cpt_codes=[
                "31629",
            ],
        ),
    )

    payload = extraction.model_dump(
        mode="json",
    )

    assert payload["patient"]["name"] == (
        "Margaret A. Johnson"
    )

    assert payload["patient"]["mrn"] == "847291"

    assert payload["procedure"]["cpt_codes"] == [
        "31629",
    ]