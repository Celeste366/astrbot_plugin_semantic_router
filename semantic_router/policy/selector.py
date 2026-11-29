from ..contracts import ResourcePolicy
from ..contracts import SelectionReason as Reason
from .dependency import DependencyGraph


class Selector:
    def allowed(self, pool, docs):
        return {
            rid
            for rid in pool.allowed_resource_ids
            if rid not in docs
            or docs[rid].enrichment.policy != ResourcePolicy.BLACKLIST
        }

    def select(
        self, pool, docs, settings, ranked, *, fallback=False, progressive=False
    ):
        allowed = self.allowed(pool, docs)
        reasons = dict(ranked)
        if not progressive:
            pins = set(settings.always_keep_resources)
            for rid in allowed:
                doc = docs.get(rid)
                item = pool.tools_by_resource_id.get(
                    rid
                ) or pool.skills_by_resource_id.get(rid)
                if (
                    rid in pins
                    or getattr(item, "name", None) in pins
                    or (doc and doc.enrichment.policy == ResourcePolicy.ALWAYS_KEEP)
                ):
                    reasons[rid] = Reason.WHITELIST_PINNED
            reasons.update(
                dict.fromkeys(
                    pool.sticky_resource_ids - reasons.keys(), Reason.STICKY_SESSION
                )
            )
            reasons.update(
                dict.fromkeys(pool.protected_resource_ids, Reason.SPECIAL_PROTECTED)
            )
            if fallback and settings.ultimate_fallback_strategy == "keep_all":
                reasons.update(
                    dict.fromkeys(allowed - reasons.keys(), Reason.FALLBACK_RETAINED)
                )
        reasons = {rid: reason for rid, reason in reasons.items() if rid in allowed}
        closed = DependencyGraph().expand(reasons, pool, docs, allowed)
        reasons.update(
            dict.fromkeys(closed - reasons.keys(), Reason.DEPENDENCY_COMPLETED)
        )
        return reasons
