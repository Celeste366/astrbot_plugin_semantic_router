import re
from dataclasses import dataclass

from astrbot.core.skills.skill_manager import build_skills_prompt

from ..contracts import PromptFragment

SKILLS_BLOCK = re.compile(
    r"^## Skills[ \t]*\r?\n(?:(?!^#{1,2}[ \t]).)*?"
    r"^7\. \*\*Failure handling\*\*[^\r\n]*\r?\n?",
    re.M | re.S,
)
INLINE = re.compile(
    r"<!--\s*@sr:bind\s+resources=([^\n]*?)\s*-->(.*?)<!--\s*@sr:end\s*-->", re.S
)


@dataclass(slots=True)
class PromptPlan:
    base: str
    fragments: list[PromptFragment]

    def matching(self, selected, documents, *, include_always=True):
        linked = {
            fragment_id
            for rid in selected
            if rid in documents
            for fragment_id in documents[rid].enrichment.bound_prompt_ids
        }
        return [
            fragment
            for fragment in sorted(
                self.fragments,
                key=lambda f: (
                    tuple(sorted(f.bind_resources)),
                    -f.priority,
                    f.fragment_id,
                ),
            )
            if fragment.enabled
            and (
                (include_always and fragment.always_keep)
                or selected.intersection(fragment.bind_resources)
                or fragment.fragment_id in linked
            )
        ]

    def render(self, skills, selected, documents):
        chosen = [skills[rid] for rid in sorted(skills.keys() & selected)]
        replacement = build_skills_prompt(chosen).rstrip() + "\n\n" if chosen else ""
        base = SKILLS_BLOCK.sub(lambda _: replacement, self.base, count=1)
        return append_text(
            base, [f.content for f in self.matching(selected, documents)]
        )


def append_text(base, parts):
    suffix = "\n\n".join(part.strip() for part in parts if part.strip())
    return (
        base.rstrip() + "\n\n" + suffix if suffix and base.strip() else suffix or base
    )


class PromptRewriter:
    def parse(self, system_prompt, fragments):
        all_fragments = list(fragments)

        def collect(match):
            all_fragments.append(
                PromptFragment(
                    f"inline:{match.start()}",
                    "",
                    "",
                    match[2],
                    [rid.strip() for rid in match[1].split(",") if rid.strip()],
                )
            )
            return ""

        return PromptPlan(INLINE.sub(collect, system_prompt), all_fragments)
