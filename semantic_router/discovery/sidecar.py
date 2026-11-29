from pathlib import Path

import yaml

from ..contracts import ManualEnrichment, PromptFragment, ResourcePolicy


def read_sidecars(stars, warn):
    enrichments, prompts = {}, {}
    for star in stars:
        module = getattr(star, "module", None)
        path = getattr(module, "__file__", None)
        if not path or not star.activated:
            continue
        sidecar = Path(path).with_name("semantic_router.yaml")
        if not sidecar.is_file():
            continue
        try:
            data = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
            local = {}
            for rid, item in data.get("resources", {}).items():
                values = dict(item)
                values["policy"] = ResourcePolicy(values.get("policy", "auto"))
                local[rid] = ManualEnrichment(**values)
            fragments = {}
            for item in data.get("prompt_fragments", data.get("prompts", [])):
                fragment = PromptFragment(**{**item, "source_plugin": star.name})
                fragments[fragment.fragment_id] = fragment
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
            warn(
                f"Semantic Router: invalid sidecar for {star.name} ({type(exc).__name__})"
            )
            continue
        enrichments.update(local)
        prompts.update(fragments)
    return enrichments, prompts
