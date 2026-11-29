from copy import deepcopy

from .contracts import ManualEnrichment, PromptFragment

_fragments = {}
_enrichments = {}
_revision = 0


def register_prompt_fragment(fragment: PromptFragment) -> None:
    """Register a plugin-owned fragment. Re-registering the ID replaces it."""
    global _revision
    _fragments[fragment.fragment_id] = deepcopy(fragment)
    _revision += 1


def register_resource_enrichment(
    resource_id: str, enrichment: ManualEnrichment
) -> None:
    """Register metadata for an existing resource ID."""
    global _revision
    _enrichments[resource_id] = deepcopy(enrichment)
    _revision += 1


def registrations():
    return _revision, deepcopy(_fragments), deepcopy(_enrichments)


def registration_revision():
    return _revision
