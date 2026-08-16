"""
LLM-backed implementation of the DocumentExtractor port.

This module performs provider-independent structured extraction from an
already parsed medical document.

Architecture:

    ParsedDocument
          │
          ▼
    ExtractionRequest
          │
          ▼
    LLMDocumentExtractor
          │
          ├── ExtractionRegistry
          │       ├── prompt
          │       └── authoritative schema
          │
          └── LLMClient
                  │
                  ▼
             LLMResponse
                  │
                  ▼
          ExtractedDocument


Responsibilities:

- validate that the document contains usable text;
- resolve the document-specific extraction prompt;
- verify that the requested schema matches the registered schema;
- construct a provider-independent LLMRequest;
- request structured output with temperature 0;
- validate the normalized LLM response;
- preserve document identity;
- normalize LLM failures into extraction-layer errors.

This module does NOT:

- open or parse PDFs;
- call OpenAI directly;
- contain provider-specific SDK code;
- classify document types;
- infer a document type from filenames;
- assemble final ClinicalFacts;
- perform cross-document consistency checking;
- build evidence;
- evaluate C1-C4;
- make an authorization decision;
- generate the final authorization reason.

Important safety boundary:

    The LLM extracts facts only.

It does not determine whether authorization should be approved.

Missing information must remain missing according to the document-specific
structured schema. This layer must not fabricate False, 0, NORMAL, PASS, or
other values for facts that are not established by the source document.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.extraction.base import (
    DocumentExtractor,
    EmptyExtractionInputError,
    ExtractedDocument,
    ExtractedFieldReference,
    ExtractionMetadata,
    ExtractionProviderError,
    ExtractionSource,
    ExtractionRequest,
    ExtractionStatus,
    ExtractionValidationError,
    UnsupportedExtractionSchemaError,
)
from app.extraction.identity_preprocessor import find_explicit_dob
from app.extraction.registry import (
    ExtractionDefinition,
    get_extraction_definition,
)
from app.ports.llm import (
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
)


# =============================================================================
# Constants
# =============================================================================


EXTRACTOR_NAME = "structured-llm"


# =============================================================================
# LLM Document Extractor
# =============================================================================


class LLMDocumentExtractor:
    """
    Generic structured medical-document extractor backed by LLMClient.

    The implementation is deliberately independent of OpenAI, Anthropic,
    Azure OpenAI, or any future provider.

    Provider-specific behavior belongs behind:

        app.ports.llm.LLMClient

    Document-specific extraction behavior belongs in:

        app.extraction.prompts
        app.extraction.schemas
        app.extraction.registry

    Therefore this class does not contain document-specific branches such as:

        if CT:
            ...
        elif PFT:
            ...

    The same execution path is used for every supported medical document.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        model: str,
    ) -> None:
        """
        Create the structured LLM extractor.

        Args:
            client:
                Provider-independent LLM client.

            model:
                Model identifier passed through the normalized LLM request.

        Raises:
            ValueError:
                If model is empty or whitespace-only.
        """

        if not model.strip():
            raise ValueError(
                "model must not be empty."
            )

        self._client = client
        self._model = model.strip()

    # =========================================================================
    # Public Identity
    # =========================================================================

    @property
    def extractor_name(self) -> str:
        """
        Return the stable extraction strategy identifier.
        """

        return EXTRACTOR_NAME

    # =========================================================================
    # DocumentExtractor
    # =========================================================================

    async def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractedDocument[BaseModel]:
        """
        Extract validated structured facts from one ParsedDocument.

        Processing:

            ExtractionRequest
                    ↓
            validate document text
                    ↓
            resolve extraction definition
                    ↓
            verify requested schema
                    ↓
            render document prompt
                    ↓
            build LLMRequest
                    ↓
            LLMClient.generate()
                    ↓
            validate parsed response
                    ↓
            ExtractedDocument

        Provider errors are normalized at this boundary.
        """

        document = request.document

        document_text = document.text

        if not document_text.strip():
            raise EmptyExtractionInputError(
                "Parsed document contains no usable text for extraction: "
                f"{document.document_id!r}."
            )

        definition = self._resolve_definition(
            request
        )

        llm_request = self._build_llm_request(
            request=request,
            definition=definition,
            document_text=document_text,
        )

        try:
            response = await self._client.generate(
                llm_request
            )

        except LLMError as exc:
            raise ExtractionProviderError(
                "LLM provider failed during structured document extraction."
            ) from exc

        except Exception as exc:
            # Defense-in-depth:
            #
            # Higher application layers should never become coupled to
            # provider-specific exceptions accidentally leaking through a
            # custom LLMClient implementation.
            raise ExtractionProviderError(
                "Unexpected failure during structured document extraction."
            ) from exc

        parsed = self._validate_response(
            response=response,
            expected_schema=request.response_schema,
        )

        parsed, identity_provenance = self._reconcile_explicit_identity(
            document=document,
            parsed=parsed,
        )

        return ExtractedDocument(
            document_id=document.document_id,
            document_type=document.document_type,
            status=ExtractionStatus.SUCCESS,
            data=parsed,
            provenance=identity_provenance,
            metadata=ExtractionMetadata(
                extractor_name=EXTRACTOR_NAME,
                model=self._response_model(
                    response
                ),
                attempt=1,
            ),
        )


    @staticmethod
    def _reconcile_explicit_identity(
        *,
        document: Any,
        parsed: BaseModel,
    ) -> tuple[BaseModel, tuple[ExtractedFieldReference, ...]]:
        """Reconcile deterministic identity evidence with LLM output.

        The deterministic path is intentionally narrow: it only recognizes an
        explicitly labeled, unambiguous DOB. When such evidence exists it is
        authoritative for the document-local DOB, because the value comes
        directly from the parsed source rather than from model interpretation.

        A disagreement with the LLM is therefore reconciled here instead of
        raising an extraction exception. Identity disagreement is recoverable
        data-quality evidence and must never turn a review request into HTTP 500.
        Ambiguous source DOBs are not reconciled by this function.
        """

        patient = getattr(parsed, "patient", None)
        if patient is None or not hasattr(patient, "date_of_birth"):
            return parsed, ()

        evidence = find_explicit_dob(document)
        if evidence is None:
            return parsed, ()

        extracted_dob = getattr(patient, "date_of_birth", None)

        # The explicit source value is authoritative whenever it is
        # unambiguous. This handles both a missing LLM DOB and an LLM DOB that
        # was confused with another document date. We deliberately do not raise
        # on disagreement: extraction should return usable document-local facts
        # and let later cross-document consistency reason about real conflicts.
        if extracted_dob != evidence.value:
            patient = patient.model_copy(
                update={"date_of_birth": evidence.value}
            )
            parsed = parsed.model_copy(
                update={"patient": patient}
            )

        provenance = (
            ExtractedFieldReference(
                field_path="patient.date_of_birth",
                source=ExtractionSource(
                    document_id=document.document_id,
                    document_type=document.document_type,
                    page_number=evidence.page_number,
                ),
                excerpt=evidence.excerpt,
            ),
        )

        return parsed, provenance

    # =========================================================================
    # Definition Resolution
    # =========================================================================

    @staticmethod
    def _resolve_definition(
        request: ExtractionRequest,
    ) -> ExtractionDefinition:
        """
        Resolve and validate the extraction definition.

        The registry owns:

            DocumentType
                ↓
            prompt + schema

        ExtractionRequest still contains response_schema because the extraction
        port is generic and explicit.

        Both must agree.

        A mismatch indicates application/configuration corruption and must
        never silently continue.
        """

        definition = get_extraction_definition(
            request.document.document_type
        )

        if (
            request.response_schema
            is not definition.response_schema
        ):
            raise UnsupportedExtractionSchemaError(
                "Extraction schema does not match the registered schema for "
                f"document type {request.document.document_type.value!r}. "
                f"Expected {definition.response_schema.__name__!r}, "
                f"received {request.response_schema.__name__!r}."
            )

        return definition

    # =========================================================================
    # LLM Request Construction
    # =========================================================================

    def _build_llm_request(
        self,
        *,
        request: ExtractionRequest,
        definition: ExtractionDefinition,
        document_text: str,
    ) -> LLMRequest:
        """
        Build the normalized provider-independent structured LLM request.

        The prompt is rendered using only ParsedDocument.text.

        Raw PDFs and provider-specific objects never cross this boundary.
        """

        user_prompt = definition.prompt.render(
            document_text=document_text
        )

        return LLMRequest(
            model=self._model,
            messages=(
                LLMMessage(
                    role="system",
                    content=definition.prompt.system,
                ),
                LLMMessage(
                    role="user",
                    content=user_prompt,
                ),
            ),
            temperature=0.0,
            response_schema=request.response_schema,
            metadata={
                "document_id": request.document.document_id,
                "document_type": request.document.document_type.value,
                "extractor": EXTRACTOR_NAME,
                "prompt_version": definition.prompt.version,
            },
        )

    # =========================================================================
    # Response Validation
    # =========================================================================

    @staticmethod
    def _validate_response(
        *,
        response: LLMResponse,
        expected_schema: type[BaseModel],
    ) -> BaseModel:
        """
        Validate normalized structured output returned by LLMClient.

        LLMClient is responsible for provider-level normalization.

        This method protects the extraction boundary from:

        - missing parsed output;
        - wrong Pydantic model type;
        - unexpected unstructured values.

        Raw provider text is never treated as trusted structured extraction.
        """

        parsed = response.parsed

        if parsed is None:
            raise ExtractionValidationError(
                "Structured LLM extraction returned no parsed output."
            )

        if not isinstance(
            parsed,
            expected_schema,
        ):
            raise ExtractionValidationError(
                "Structured LLM extraction returned an unexpected output "
                f"type. Expected {expected_schema.__name__!r}, "
                f"received {type(parsed).__name__!r}."
            )

        return parsed

    # =========================================================================
    # Metadata
    # =========================================================================

    def _response_model(
        self,
        response: LLMResponse,
    ) -> str:
        """
        Determine the model identifier stored in extraction metadata.

        Prefer the provider-reported model when available.

        Otherwise preserve the configured model used for the request.
        """

        provider_model = getattr(
            response,
            "model",
            None,
        )

        if (
            isinstance(provider_model, str)
            and provider_model.strip()
        ):
            return provider_model.strip()

        return self._model