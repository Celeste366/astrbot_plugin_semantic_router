from ..contracts import ResourcePolicy, RouterMode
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

    @staticmethod
    def _pinned(pool, docs, settings, allowed):
        pins = set(settings.always_keep_resources)
        reasons = {}
        for rid in allowed:
            doc = docs.get(rid)
            item = pool.tools_by_resource_id.get(rid) or pool.skills_by_resource_id.get(
                rid
            )
            if (
                rid in pins
                or getattr(item, "name", None) in pins
                or (doc and doc.enrichment.policy == ResourcePolicy.ALWAYS_KEEP)
            ):
                reasons[rid] = Reason.WHITELIST_PINNED
        return reasons

    def select_resident(self, pool, docs, settings) -> dict[str, Reason]:
        allowed = self.allowed(pool, docs)
        reasons = self._pinned(pool, docs, settings, allowed)
        reasons.update(
            dict.fromkeys(
                pool.protected_resource_ids & allowed, Reason.SPECIAL_PROTECTED
            )
        )
        return self._with_dependencies(reasons, pool, docs, allowed, settings)

    @staticmethod
    def _with_dependencies(reasons, pool, docs, allowed, settings):
        # On-demand tools become seeds on later turns. Resolve their full
        # closure up front so nested dependencies cannot appear one turn later.
        graph = DependencyGraph()
        if settings.router_mode == RouterMode.ON_DEMAND:
            closed = graph.expand(reasons, pool, docs, allowed, max_depth=None)
        else:
            closed = graph.expand(reasons, pool, docs, allowed)
        reasons.update(
            dict.fromkeys(closed - reasons.keys(), Reason.DEPENDENCY_COMPLETED)
        )
        return reasons

    def select(
        self, pool, docs, settings, ranked, *, fallback=False, progressive=False
    ):
        allowed = self.allowed(pool, docs)
        reasons = dict(ranked)
        if not progressive:
            reasons.update(self._pinned(pool, docs, settings, allowed))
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
        return self._with_dependencies(reasons, pool, docs, allowed, settings)
