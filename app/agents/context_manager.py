"""Bounded conversation context and deterministic medical-reference resolution."""

from dataclasses import dataclass
from typing import Any

from app.agents.constants import (
    EXPLICIT_STUDY_PREFIX,
    FACT_METRIC_KEYWORDS,
    FACT_QUESTION_WORDS,
    LESION_REFERENCES,
    LESION_SUFFIX,
    METRIC_REFERENCES,
    METRIC_SUFFIX,
    STUDY_REFERENCES,
)
from app.agents.messages import (
    CLARIFY_FAILED_FACT,
    CLARIFY_FAILED_LESION,
    CLARIFY_FAILED_STUDY,
    CLARIFY_LESION_CONTEXT,
    CLARIFY_LESION_STUDY,
    CLARIFY_METRIC,
    CLARIFY_MULTIPLE_LESIONS,
    CLARIFY_STUDY,
)


MAX_HISTORY_TURNS = 6


@dataclass(frozen=True)
class ContextResolution:
    """A context-completed query or a clarification request."""

    query: str
    clarification: str = ""


def trim_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only the most recent bounded number of user/assistant turns."""
    return history[-MAX_HISTORY_TURNS:]


def resolve_query(query: str, state: dict[str, Any]) -> ContextResolution:
    """Resolve supported Chinese references from structured conversation slots."""
    resolved = query.strip()
    last_study_id = state.get("last_study_id")
    last_lesion_id = state.get("last_lesion_id")
    last_location = state.get("last_location")
    last_metric = state.get("last_medical_metric")
    last_petct_query_failed = state.get("last_petct_query_failed", False)

    if any(reference in resolved for reference in METRIC_REFERENCES):
        if not last_metric:
            return ContextResolution(query=resolved, clarification=CLARIFY_METRIC)
        for reference in METRIC_REFERENCES:
            resolved = resolved.replace(reference, f"{last_metric} {METRIC_SUFFIX}")

    if any(reference in resolved for reference in LESION_REFERENCES):
        if last_petct_query_failed:
            return ContextResolution(query=resolved, clarification=CLARIFY_FAILED_LESION)
        if not last_study_id or not last_location:
            return ContextResolution(query=resolved, clarification=CLARIFY_LESION_CONTEXT)
        last_result = state.get("last_petct_result") or {}
        if last_result.get("result_count", 0) > 1 and not last_lesion_id:
            return ContextResolution(query=resolved, clarification=CLARIFY_MULTIPLE_LESIONS)
        lesion_context = " ".join(
            part for part in (last_study_id, last_location, last_lesion_id, LESION_SUFFIX) if part
        )
        for reference in LESION_REFERENCES:
            resolved = resolved.replace(reference, lesion_context)

    if any(reference in resolved for reference in STUDY_REFERENCES):
        if last_petct_query_failed:
            return ContextResolution(query=resolved, clarification=CLARIFY_FAILED_STUDY)
        if not last_study_id:
            return ContextResolution(query=resolved, clarification=CLARIFY_STUDY)
        study_context = " ".join(part for part in (last_study_id, last_location) if part)
        for reference in STUDY_REFERENCES:
            resolved = resolved.replace(reference, study_context)

    # A terse factual follow-up such as “SUVmax 是多少？” inherits the last lesion.
    asks_for_previous_fact = (
        any(metric in resolved.lower() for metric in FACT_METRIC_KEYWORDS)
    ) and any(word in resolved for word in FACT_QUESTION_WORDS)
    has_explicit_study = EXPLICIT_STUDY_PREFIX in resolved.lower()
    if asks_for_previous_fact and not has_explicit_study:
        if last_petct_query_failed:
            return ContextResolution(query=resolved, clarification=CLARIFY_FAILED_FACT)
        if not last_study_id or not last_location:
            return ContextResolution(query=resolved, clarification=CLARIFY_LESION_STUDY)
        prefix = " ".join(part for part in (last_study_id, last_location, last_lesion_id) if part)
        resolved = f"{prefix} {resolved}"

    return ContextResolution(query=resolved)
