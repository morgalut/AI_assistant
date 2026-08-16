"""Conservative deterministic preprocessing for patient identity fields.

The LLM remains the general-purpose document extractor. This module only
recovers identity values when the source text labels them explicitly enough
that no medical inference is required.

Current scope:

- patient date of birth (DOB / Date of Birth / Birth Date)

Safety rules:

- never derive DOB from age;
- never use encounter/service/request/signature dates;
- never choose between conflicting explicit DOB values;
- return no candidate when the source is ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from app.parsing.base import ParsedDocument


_DOB_LABEL = r"(?:date\s+of\s+birth|birth\s+date|dob)"
_DATE_TOKEN = (
    r"(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})"
)
_DOB_PATTERN = re.compile(
    rf"\b{_DOB_LABEL}\b\s*[:#-]?\s*(?P<value>{_DATE_TOKEN})",
    re.IGNORECASE,
)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%B %d, %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%b %d %Y",
)


@dataclass(frozen=True, slots=True)
class ExplicitDOBEvidence:
    """One unambiguous DOB explicitly labeled in the parsed source text."""

    value: date
    page_number: int
    excerpt: str


def find_explicit_dob(document: ParsedDocument) -> ExplicitDOBEvidence | None:
    """Return an explicit, unambiguous DOB candidate from ``document``.

    Multiple occurrences are allowed when they normalize to the same date.
    If two different explicitly labeled DOB values are present, no candidate
    is returned because choosing one would hide an identity conflict.
    """

    matches: list[ExplicitDOBEvidence] = []

    for page in document.pages:
        searchable = _join_label_continuations(page.text)

        for match in _DOB_PATTERN.finditer(searchable):
            parsed_date = _parse_date(match.group("value"))
            if parsed_date is None:
                continue

            matches.append(
                ExplicitDOBEvidence(
                    value=parsed_date,
                    page_number=page.page_number,
                    excerpt=_safe_excerpt(match.group(0)),
                )
            )

    if not matches:
        return None

    values = {item.value for item in matches}
    if len(values) != 1:
        return None

    return matches[0]


def _join_label_continuations(text: str) -> str:
    """Join only a DOB label followed by a date on the next physical line."""

    return re.sub(
        rf"\b({_DOB_LABEL})\b\s*[:#-]?\s*\n\s*(?={_DATE_TOKEN})",
        r"\1: ",
        text,
        flags=re.IGNORECASE,
    )


def _parse_date(raw: str) -> date | None:
    candidate = " ".join(raw.strip().split())

    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(candidate, date_format).date()
        except ValueError:
            continue

    return None


def _safe_excerpt(value: str) -> str:
    return " ".join(value.split())[:200]
