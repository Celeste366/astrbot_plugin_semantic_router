"""Hybrid CJK/ASCII tokeniser with field-weighted document expansion.

- Chinese: ``jieba.lcut_for_search`` (search-mode: emits overlapping compounds).
- English/identifiers: keep the full token plus snake_case / camelCase parts.
- Document tokens repeat by field weight: name/aliases 3x, use_cases 2x,
  description 1x, parameters_summary 1x.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import jieba

from ..contracts import ResourceDocument

# Pre-compiled patterns; ``_TOKEN_SPLIT`` captures ASCII identifiers and CJK runs.
_TOKEN_SPLIT = re.compile(r"[A-Za-z][A-Za-z0-9_]*|[\u4e00-\u9fff]+|[0-9]+")
_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")
_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)


def _split_identifier(identifier: str) -> list[str]:
    """``bili_watch_video`` -> full token + sub-tokens; camelCase likewise."""
    token = identifier.lower()
    parts: list[str] = [token]

    if "_" in token:
        for segment in token.split("_"):
            if segment and segment not in parts:
                parts.append(segment)

    camel = _CAMEL_BOUNDARY_2.sub(r"\1_\2", _CAMEL_BOUNDARY_1.sub(r"\1_\2", identifier))
    for segment in camel.split("_"):
        lowered = segment.lower()
        if lowered and lowered not in parts:
            parts.append(lowered)

    return parts


def _chinese_tokens(text: str) -> Iterable[str]:
    for token in jieba.lcut_for_search(text):
        clean = token.strip()
        if not clean or _PUNCT.match(clean):
            continue
        yield clean.lower()


def tokenize_identifier(text: str) -> list[str]:
    """Tokenise an arbitrary string into search terms (Chinese + ASCII)."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _TOKEN_SPLIT.finditer(text):
        raw = match.group(0)
        if "\u4e00" <= raw[0] <= "\u9fff":
            tokens.extend(_chinese_tokens(raw))
        elif raw[0].isdigit():
            if raw not in tokens:
                tokens.append(raw)
        else:
            tokens.extend(_split_identifier(raw))
    return tokens


def tokenize_query(text: str) -> list[str]:
    """Query-side tokenisation (no field weighting, de-duplicated)."""
    return tokenize_identifier(text)


def _field_tokens(doc: ResourceDocument, attribute: str) -> list[str]:
    value = getattr(doc, attribute, "")
    if not value:
        return []
    return tokenize_identifier(str(value))


def _enrichment_tokens(doc: ResourceDocument, attribute: str) -> list[str]:
    enrichment = getattr(doc, "enrichment", None)
    if enrichment is None:
        return []
    value = getattr(enrichment, attribute, None)
    if not value:
        return []
    return tokenize_identifier(" ".join(str(v) for v in value))


def build_corpus_tokens(doc: ResourceDocument) -> Sequence[str]:
    """Field-weighted token bag used as one BM25 document."""
    weighted: list[str] = []
    weighted.extend(_field_tokens(doc, "name") * 3)
    weighted.extend(_enrichment_tokens(doc, "aliases") * 3)
    weighted.extend(_enrichment_tokens(doc, "use_cases") * 2)
    weighted.extend(_field_tokens(doc, "description") * 1)
    weighted.extend(_enrichment_tokens(doc, "custom_desc") * 1)
    weighted.extend(_field_tokens(doc, "parameters_summary") * 1)
    # The full canonical resource id keeps exact ``tool:xxx`` lookups working.
    weighted.extend(tokenize_identifier(doc.resource_id))
    return weighted
