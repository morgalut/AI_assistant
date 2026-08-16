"""
Unit tests for app.extraction.llm_extractor.

These tests verify the generic structured extraction boundary:

    ParsedDocument
          +
    DocumentType
          +
    registered prompt/schema
          ↓
    LLMDocumentExtractor
          ↓
       LLMRequest
          ↓
      FakeLLMClient
          ↓
      LLMResponse
          ↓
    ExtractedDocument


The most important architectural property tested here is that the same
LLMDocumentExtractor works for all five supported medical document types:

    PRIOR_AUTH
    CLINICAL_NOTES
    CT_CHEST
    LAB_RESULTS
    PFT

The extractor must not contain document-specific medical decision logic.

These tests do not:

- call OpenAI;
- access the network;
- parse real PDFs;
- evaluate C1-C4;
- build evidence;
- make authorization decisions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from app.domain.documents import DocumentType
from app.extraction.base import (
    DocumentExtractor,
    EmptyExtractionInputError,
    ExtractionProviderError,
    ExtractionRequest,
    ExtractionStatus,
    ExtractionValidationError,
    UnsupportedExtractionSchemaError,
)
from app.extraction.llm_extractor import (
    LLMDocumentExtractor,
)
from app.extraction.prompts.clinical_notes import (
    CLINICAL_NOTES_EXTRACTION_PROMPT,
)
from app.extraction.prompts.ct import (
    CT_EXTRACTION_PROMPT,
)
from app.extraction.prompts.labs import (
    LABS_EXTRACTION_PROMPT,
)
from app.extraction.prompts.pft import (
    PFT_EXTRACTION_PROMPT,
)
from app.extraction.prompts.prior_auth import (
    PRIOR_AUTH_EXTRACTION_PROMPT,
)
from app.extraction.schemas.clinical_notes import (
    ClinicalNotesExtraction,
)
from app.extraction.schemas.ct import (
    CTExtraction,
)
from app.extraction.schemas.labs import (
    LaboratoryExtraction,
)
from app.extraction.schemas.pft import (
    PulmonaryFunctionExtraction,
)
from app.extraction.schemas.prior_auth import (
    PriorAuthExtraction,
)
from app.parsing.base import (
    ParsedDocument,
    ParsedPage,
    ParserMetadata,
)
from app.ports.llm import (
    LLMClient,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMUsage,
)


# =============================================================================
# Constants
# =============================================================================


TEST_MODEL = "test-extraction-model"

PROVIDER_MODEL = "provider-reported-model"


# =============================================================================
# Fake LLM Client
# =============================================================================


class FakeLLMClient:
    """
    Minimal in-memory implementation of LLMClient.

    It records every request so tests can inspect the exact normalized
    LLMRequest produced by LLMDocumentExtractor.
    """

    def __init__(
        self,
        *,
        response: LLMResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error

        self.requests: list[LLMRequest] = []

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        self.requests.append(
            request
        )

        if self.error is not None:
            raise self.error

        if self.response is None:
            raise AssertionError(
                "FakeLLMClient has no configured response."
            )

        return self.response


# =============================================================================
# Test Case Definition
# =============================================================================


class ExtractionTestCase:
    """
    Small test-only description of one supported extraction route.
    """

    def __init__(
        self,
        *,
        document_type: DocumentType,
        schema: type[BaseModel],
        prompt: Any,
        make_output: Callable[[], BaseModel],
        document_text: str,
    ) -> None:
        self.document_type = document_type
        self.schema = schema
        self.prompt = prompt
        self.make_output = make_output
        self.document_text = document_text


# =============================================================================
# Schema Output Factories
# =============================================================================


def make_prior_auth_output() -> PriorAuthExtraction:
    """
    Build the smallest valid PriorAuthExtraction supported by the schema.

    model_validate is intentionally used so this test remains focused on the
    extraction boundary rather than constructor syntax.
    """

    return PriorAuthExtraction.model_validate(
        {}
    )


def make_clinical_notes_output() -> ClinicalNotesExtraction:
    return ClinicalNotesExtraction.model_validate(
        {}
    )


def make_ct_output() -> CTExtraction:
    return CTExtraction.model_validate(
        {}
    )


def make_labs_output() -> LaboratoryExtraction:
    return LaboratoryExtraction.model_validate(
        {}
    )


def make_pft_output() -> PulmonaryFunctionExtraction:
    return PulmonaryFunctionExtraction.model_validate(
        {}
    )


# =============================================================================
# Supported Document Cases
# =============================================================================


SUPPORTED_CASES = (
    ExtractionTestCase(
        document_type=DocumentType.PRIOR_AUTH,
        schema=PriorAuthExtraction,
        prompt=PRIOR_AUTH_EXTRACTION_PROMPT,
        make_output=make_prior_auth_output,
        document_text=(
            "PRIOR AUTHORIZATION REQUEST\n"
            "Patient: Margaret A. Johnson\n"
            "Requested procedure: Robotic-Assisted "
            "Transbronchial Lung Biopsy"
        ),
    ),
    ExtractionTestCase(
        document_type=DocumentType.CLINICAL_NOTES,
        schema=ClinicalNotesExtraction,
        prompt=CLINICAL_NOTES_EXTRACTION_PROMPT,
        make_output=make_clinical_notes_output,
        document_text=(
            "CLINICAL NOTES\n"
            "Patient: Margaret A. Johnson\n"
            "Robotic bronchoscopy recommended for tissue sampling."
        ),
    ),
    ExtractionTestCase(
        document_type=DocumentType.CT_CHEST,
        schema=CTExtraction,
        prompt=CT_EXTRACTION_PROMPT,
        make_output=make_ct_output,
        document_text=(
            "CT CHEST\n"
            "Right upper lobe pulmonary nodule measuring "
            "18 x 15 mm."
        ),
    ),
    ExtractionTestCase(
        document_type=DocumentType.LAB_RESULTS,
        schema=LaboratoryExtraction,
        prompt=LABS_EXTRACTION_PROMPT,
        make_output=make_labs_output,
        document_text=(
            "LABORATORY RESULTS\n"
            "PT: 12.1 seconds\n"
            "INR: 1.0\n"
            "PTT: 28.4 seconds"
        ),
    ),
    ExtractionTestCase(
        document_type=DocumentType.PFT,
        schema=PulmonaryFunctionExtraction,
        prompt=PFT_EXTRACTION_PROMPT,
        make_output=make_pft_output,
        document_text=(
            "PULMONARY FUNCTION TESTS\n"
            "FEV1: 62% predicted\n"
            "DLCO: 58% predicted"
        ),
    ),
)


# =============================================================================
# Helpers
# =============================================================================


def case_id(
    case: ExtractionTestCase,
) -> str:
    """
    Stable pytest parameter identifier.
    """

    return case.document_type.value.lower()


def make_parsed_document(
    *,
    document_type: DocumentType,
    text: str,
    document_id: str | None = None,
) -> ParsedDocument:
    """
    Build a canonical ParsedDocument without invoking PDF infrastructure.
    """

    resolved_document_id = (
        document_id
        or f"document-{document_type.value.lower()}"
    )

    page = ParsedPage(
        page_number=1,
        text=text,
        markdown=None,
        character_count=len(text),
    )

    return ParsedDocument(
        document_id=resolved_document_id,
        document_type=document_type,
        filename=f"{resolved_document_id}.pdf",
        page_count=1,
        pages=(
            page,
        ),
        total_character_count=len(text),
        parser=ParserMetadata(
            parser_name="test-parser",
            parser_version="1",
        ),
        source_path=None,
    )


def make_request(
    case: ExtractionTestCase,
) -> ExtractionRequest:
    """
    Build a valid ExtractionRequest for one supported route.
    """

    return ExtractionRequest(
        document=make_parsed_document(
            document_type=case.document_type,
            text=case.document_text,
        ),
        response_schema=case.schema,
    )


def make_response(
    parsed: BaseModel | None,
    *,
    model: str | None = PROVIDER_MODEL,
) -> LLMResponse:
    """
    Build a normalized provider-independent LLM response.
    """

    return LLMResponse(
        raw_text=None,
        parsed=parsed,
        model=model,
        provider="fake",
        request_id="request-123",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        ),
    )


def make_generator(
    *,
    response: LLMResponse | None = None,
    error: Exception | None = None,
    model: str = TEST_MODEL,
) -> tuple[
    LLMDocumentExtractor,
    FakeLLMClient,
]:
    """
    Build the extractor and expose its fake client for request inspection.
    """

    client = FakeLLMClient(
        response=response,
        error=error,
    )

    generator = LLMDocumentExtractor(
        client,
        model=model,
    )

    return generator, client


# =============================================================================
# Protocol / Construction
# =============================================================================


def test_llm_document_extractor_implements_document_extractor_protocol() -> None:
    """
    Structural typing should make the concrete extractor satisfy the
    DocumentExtractor port without inheritance.
    """

    client = FakeLLMClient()

    extractor = LLMDocumentExtractor(
        client,
        model=TEST_MODEL,
    )

    assert isinstance(
        extractor,
        DocumentExtractor,
    )


def test_fake_client_implements_llm_client_protocol() -> None:
    client = FakeLLMClient()

    assert isinstance(
        client,
        LLMClient,
    )


@pytest.mark.parametrize(
    "model",
    [
        "",
        " ",
        "   ",
        "\n",
        "\t",
    ],
)
def test_empty_model_is_rejected(
    model: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="model must not be empty",
    ):
        LLMDocumentExtractor(
            FakeLLMClient(),
            model=model,
        )


def test_extractor_name_is_stable() -> None:
    extractor = LLMDocumentExtractor(
        FakeLLMClient(),
        model=TEST_MODEL,
    )

    assert (
        extractor.extractor_name
        == "structured-llm"
    )


# =============================================================================
# All Five Document Types
# =============================================================================


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_all_supported_document_types_can_be_extracted(
    case: ExtractionTestCase,
) -> None:
    """
    This is the central routing test.

    All five medical document types must pass through the same generic
    LLMDocumentExtractor implementation.
    """

    parsed_output = case.make_output()

    extractor, _ = make_generator(
        response=make_response(
            parsed_output
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert result.document_type == case.document_type
    assert isinstance(
        result.data,
        case.schema,
    )
    assert result.data == parsed_output
    assert result.status == ExtractionStatus.SUCCESS


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_all_supported_documents_use_registered_schema(
    case: ExtractionTestCase,
) -> None:
    """
    The response_schema sent to LLMClient must be the authoritative
    document-specific schema.
    """

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    llm_request = client.requests[0]

    assert (
        llm_request.response_schema
        is case.schema
    )


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_all_supported_documents_use_registered_prompt(
    case: ExtractionTestCase,
) -> None:
    """
    Verify both system and rendered user prompt routing for all five types.
    """

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    llm_request = client.requests[0]

    assert len(llm_request.messages) == 2

    system_message = llm_request.messages[0]
    user_message = llm_request.messages[1]

    assert system_message.role == "system"
    assert user_message.role == "user"

    assert (
        system_message.content
        == case.prompt.system
    )

    expected_user_prompt = case.prompt.render(
        document_text=case.document_text
    )

    assert (
        user_message.content
        == expected_user_prompt
    )


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_original_document_text_is_present_in_prompt(
    case: ExtractionTestCase,
) -> None:
    """
    The parsed source text must survive prompt rendering.

    The extractor must not silently summarize or replace it.
    """

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    user_prompt = (
        client.requests[0]
        .messages[1]
        .content
    )

    assert case.document_text in user_prompt


# =============================================================================
# LLM Request
# =============================================================================


@pytest.mark.asyncio
async def test_exactly_one_llm_request_is_sent() -> None:
    case = SUPPORTED_CASES[2]

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    assert len(client.requests) == 1


@pytest.mark.asyncio
async def test_request_uses_configured_model() -> None:
    case = SUPPORTED_CASES[2]

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        ),
        model="configured-medical-model",
    )

    await extractor.extract(
        make_request(case)
    )

    assert (
        client.requests[0].model
        == "configured-medical-model"
    )


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_temperature_is_zero_for_every_document_type(
    case: ExtractionTestCase,
) -> None:
    """
    Structured medical fact extraction is deterministic-oriented.

    No document type may override temperature.
    """

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    assert (
        client.requests[0].temperature
        == 0.0
    )


@pytest.mark.asyncio
async def test_request_contains_only_system_and_user_messages() -> None:
    case = SUPPORTED_CASES[2]

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    messages = client.requests[0].messages

    assert len(messages) == 2

    assert [
        message.role
        for message in messages
    ] == [
        "system",
        "user",
    ]


# =============================================================================
# Request Metadata
# =============================================================================


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_request_metadata_contains_document_identity(
    case: ExtractionTestCase,
) -> None:
    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    request = make_request(case)

    await extractor.extract(
        request
    )

    metadata = client.requests[0].metadata

    assert (
        metadata["document_id"]
        == request.document.document_id
    )

    assert (
        metadata["document_type"]
        == case.document_type.value
    )

    assert (
        metadata["extractor"]
        == "structured-llm"
    )


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_request_metadata_contains_prompt_version(
    case: ExtractionTestCase,
) -> None:
    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    assert (
        client.requests[0]
        .metadata["prompt_version"]
        == case.prompt.version
    )


# =============================================================================
# Result Identity / Metadata
# =============================================================================


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_result_preserves_document_identity(
    case: ExtractionTestCase,
) -> None:
    request = make_request(case)

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    result = await extractor.extract(
        request
    )

    assert (
        result.document_id
        == request.document.document_id
    )

    assert (
        result.document_type
        == request.document.document_type
    )


@pytest.mark.asyncio
async def test_result_metadata_contains_extractor_name() -> None:
    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert (
        result.metadata.extractor_name
        == "structured-llm"
    )


@pytest.mark.asyncio
async def test_provider_reported_model_is_preserved() -> None:
    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            case.make_output(),
            model=PROVIDER_MODEL,
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert (
        result.metadata.model
        == PROVIDER_MODEL
    )


@pytest.mark.asyncio
async def test_configured_model_is_used_when_provider_model_missing() -> None:
    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            case.make_output(),
            model=None,
        ),
        model=TEST_MODEL,
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert (
        result.metadata.model
        == TEST_MODEL
    )


@pytest.mark.asyncio
async def test_initial_attempt_is_one() -> None:
    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert result.metadata.attempt == 1


@pytest.mark.asyncio
async def test_provenance_is_empty_when_not_established() -> None:
    """
    The extractor must not fabricate page/field provenance.
    """

    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert result.provenance == ()


# =============================================================================
# Empty Input
# =============================================================================


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\n",
        "\n\n",
        "\t",
    ],
)
@pytest.mark.asyncio
async def test_empty_document_text_is_rejected_before_llm_call(
    text: str,
) -> None:
    document = make_parsed_document(
        document_type=DocumentType.CT_CHEST,
        text=text,
    )

    request = ExtractionRequest(
        document=document,
        response_schema=CTExtraction,
    )

    extractor, client = make_generator(
        response=make_response(
            make_ct_output()
        )
    )

    with pytest.raises(
        EmptyExtractionInputError,
        match="no usable text",
    ):
        await extractor.extract(
            request
        )

    assert client.requests == []


# =============================================================================
# Unsupported Document Type
# =============================================================================


@pytest.mark.asyncio
async def test_unknown_document_type_is_rejected() -> None:
    document = make_parsed_document(
        document_type=DocumentType.UNKNOWN,
        text="Unknown medical document.",
    )

    request = ExtractionRequest(
        document=document,
        response_schema=CTExtraction,
    )

    extractor, client = make_generator(
        response=make_response(
            make_ct_output()
        )
    )

    with pytest.raises(
        UnsupportedExtractionSchemaError,
        match="No structured extraction definition",
    ):
        await extractor.extract(
            request
        )

    assert client.requests == []


# =============================================================================
# Schema Mismatch
# =============================================================================


@pytest.mark.asyncio
async def test_schema_mismatch_is_rejected_before_llm_call() -> None:
    """
    A CT document must never accidentally be extracted using the prior-auth
    response schema.
    """

    document = make_parsed_document(
        document_type=DocumentType.CT_CHEST,
        text="CT CHEST\nRUL nodule 18 x 15 mm.",
    )

    request = ExtractionRequest(
        document=document,
        response_schema=PriorAuthExtraction,
    )

    extractor, client = make_generator(
        response=make_response(
            make_ct_output()
        )
    )

    with pytest.raises(
        UnsupportedExtractionSchemaError,
        match="does not match",
    ):
        await extractor.extract(
            request
        )

    assert client.requests == []


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_registered_schema_is_accepted_for_every_document_type(
    case: ExtractionTestCase,
) -> None:
    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    assert len(client.requests) == 1


# =============================================================================
# Structured Response Validation
# =============================================================================


@pytest.mark.asyncio
async def test_missing_parsed_output_is_rejected() -> None:
    case = SUPPORTED_CASES[2]

    extractor, _ = make_generator(
        response=make_response(
            None
        )
    )

    with pytest.raises(
        ExtractionValidationError,
        match="no parsed output",
    ):
        await extractor.extract(
            make_request(case)
        )


@pytest.mark.asyncio
async def test_wrong_structured_output_type_is_rejected() -> None:
    """
    The provider may return a valid Pydantic model that is nevertheless the
    wrong model for the requested document.
    """

    case = SUPPORTED_CASES[2]

    wrong_output = make_prior_auth_output()

    extractor, _ = make_generator(
        response=make_response(
            wrong_output
        )
    )

    with pytest.raises(
        ExtractionValidationError,
        match="unexpected output type",
    ):
        await extractor.extract(
            make_request(case)
        )


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_correct_structured_output_type_is_preserved(
    case: ExtractionTestCase,
) -> None:
    output = case.make_output()

    extractor, _ = make_generator(
        response=make_response(
            output
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    assert result.data is output


# =============================================================================
# Provider Error Normalization
# =============================================================================


@pytest.mark.asyncio
async def test_llm_error_is_normalized_to_extraction_provider_error() -> None:
    case = SUPPORTED_CASES[2]

    extractor, client = make_generator(
        error=LLMProviderError(
            "provider unavailable"
        )
    )

    with pytest.raises(
        ExtractionProviderError,
        match="LLM provider failed",
    ) as exc_info:
        await extractor.extract(
            make_request(case)
        )

    assert isinstance(
        exc_info.value.__cause__,
        LLMProviderError,
    )

    assert len(client.requests) == 1


@pytest.mark.asyncio
async def test_unexpected_client_error_is_normalized() -> None:
    case = SUPPORTED_CASES[2]

    extractor, client = make_generator(
        error=RuntimeError(
            "unexpected adapter failure"
        )
    )

    with pytest.raises(
        ExtractionProviderError,
        match="Unexpected failure",
    ) as exc_info:
        await extractor.extract(
            make_request(case)
        )

    assert isinstance(
        exc_info.value.__cause__,
        RuntimeError,
    )

    assert len(client.requests) == 1


# =============================================================================
# Immutability / Input Preservation
# =============================================================================


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_extractor_does_not_mutate_parsed_document(
    case: ExtractionTestCase,
) -> None:
    request = make_request(case)

    before = request.document.model_dump()

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        request
    )

    after = request.document.model_dump()

    assert after == before


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_extractor_does_not_mutate_extraction_request(
    case: ExtractionTestCase,
) -> None:
    request = make_request(case)

    before_document = request.document.model_dump()
    before_schema = request.response_schema

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        request
    )

    assert (
        request.document.model_dump()
        == before_document
    )

    assert (
        request.response_schema
        is before_schema
    )


# =============================================================================
# Medical / Decision Boundary
# =============================================================================


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_extraction_request_does_not_contain_authorization_status(
    case: ExtractionTestCase,
) -> None:
    """
    Guard against accidentally moving deterministic decision state into the
    extraction request.
    """

    extractor, client = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    await extractor.extract(
        make_request(case)
    )

    request = client.requests[0]

    metadata = dict(
        request.metadata
    )

    assert "status" not in metadata
    assert "decision" not in metadata
    assert "approval" not in metadata


@pytest.mark.parametrize(
    "case",
    SUPPORTED_CASES,
    ids=case_id,
)
@pytest.mark.asyncio
async def test_extracted_document_contains_no_decision_field(
    case: ExtractionTestCase,
) -> None:
    """
    ExtractedDocument belongs before deterministic rule evaluation.
    """

    extractor, _ = make_generator(
        response=make_response(
            case.make_output()
        )
    )

    result = await extractor.extract(
        make_request(case)
    )

    fields = result.__class__.model_fields

    assert "decision" not in fields
    assert "approval" not in fields
    assert "criteria" not in fields
@pytest.mark.asyncio
async def test_explicit_dob_recovers_missing_llm_dob() -> None:
    """An explicit source DOB may fill a missing structured LLM DOB."""

    output = PriorAuthExtraction.model_validate({})
    client = FakeLLMClient(
        response=make_response(output)
    )
    extractor = LLMDocumentExtractor(
        client=client,
        model=TEST_MODEL,
    )
    text = "Patient: Margaret Johnson\nDOB: 03/15/1952"
    document = ParsedDocument(
        document_id="pa-1",
        document_type=DocumentType.PRIOR_AUTH,
        filename="pa.pdf",
        page_count=1,
        pages=(
            ParsedPage(
                page_number=1,
                text=text,
                character_count=len(text),
            ),
        ),
        total_character_count=len(text),
        parser=ParserMetadata(
            parser_name="test",
            parser_version="1",
        ),
        source_path="/tmp/pa.pdf",
    )

    result = await extractor.extract(
        ExtractionRequest(
            document=document,
            response_schema=PriorAuthExtraction,
        )
    )

    assert result.data.patient.date_of_birth.isoformat() == "1952-03-15"
    assert len(result.provenance) == 1
    assert result.provenance[0].field_path == "patient.date_of_birth"


@pytest.mark.asyncio
async def test_explicit_dob_rejects_conflicting_llm_dob() -> None:
    """A wrong LLM DOB must not silently enter cross-document consistency."""

    output = PriorAuthExtraction.model_validate(
        {"patient": {"date_of_birth": "1952-04-15"}}
    )
    client = FakeLLMClient(
        response=make_response(output)
    )
    extractor = LLMDocumentExtractor(
        client=client,
        model=TEST_MODEL,
    )
    text = "Patient: Margaret Johnson\nDOB: 03/15/1952"
    document = ParsedDocument(
        document_id="pa-1",
        document_type=DocumentType.PRIOR_AUTH,
        filename="pa.pdf",
        page_count=1,
        pages=(
            ParsedPage(
                page_number=1,
                text=text,
                character_count=len(text),
            ),
        ),
        total_character_count=len(text),
        parser=ParserMetadata(
            parser_name="test",
            parser_version="1",
        ),
        source_path="/tmp/pa.pdf",
    )

    with pytest.raises(ExtractionValidationError):
        await extractor.extract(
            ExtractionRequest(
                document=document,
                response_schema=PriorAuthExtraction,
            )
        )
