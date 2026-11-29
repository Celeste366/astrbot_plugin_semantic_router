import asyncio
import math
from collections import defaultdict
from functools import partial

from astrbot.core.provider.entities import DecisionBooleanQuestion

from ..contracts import DecisionVerdict, RerankScoreItem
from .circuit_breaker import CircuitBreaker, ProviderUnavailable

TIMEOUT_KEYS = {"embedding": "embed", "rerank": "rerank", "decision": "decision"}


def provider_id(provider):
    return provider.meta().id


def provider_model(provider) -> str:
    cfg = getattr(provider, "provider_config", None) or {}
    raw = getattr(provider, "get_model", lambda: "")() or ""
    return str(
        raw
        or cfg.get("embedding_model")
        or cfg.get("rerank_model")
        or cfg.get("model")
        or ""
    ).strip()


class NativeBackend:
    def __init__(self, context, settings, kind):
        self.context = context
        self.settings = settings
        self.kind = kind
        self.breakers = defaultdict(CircuitBreaker)

    def instances(self):
        return list(
            getattr(self.context.provider_manager, f"{self.kind}_provider_insts", ())
            or ()
        )

    def ordered(self):
        instances = {provider_id(provider): provider for provider in self.instances()}
        values = self.settings.values()
        main = values[f"{self.kind}_provider_id"]
        if not main and self.kind == "decision":
            default = getattr(
                self.context.provider_manager, "curr_decision_provider_inst", None
            )
            if default:
                main = provider_id(default)
        if not main and instances:
            main = next(iter(instances))
        ids = dict.fromkeys(
            filter(None, [main, *values[f"fallback_{self.kind}_provider_ids"]])
        )
        for pid in ids:
            provider = self.context.get_provider_by_id(pid)
            if pid in instances:
                yield pid, provider if provider is instances[pid] else instances[pid]

    @property
    def is_available(self):
        return any(self.breakers[pid].available for pid, _ in self.ordered())

    async def attempt(self, pid, operation):
        timeout = self.settings.values()[f"{TIMEOUT_KEYS[self.kind]}_timeout_ms"]
        return await self.breakers[pid].run(operation, timeout)

    async def run(self, operation):
        for pid, provider in self.ordered():
            if self.breakers[pid].available:
                try:
                    return await self.attempt(pid, partial(operation, pid, provider))
                except Exception:
                    continue
        raise ProviderUnavailable(f"{self.kind} providers unavailable")

    def status(self):
        active_ids = {pid for pid, _ in self.ordered()}
        # Later instances win, and the host registry is authoritative: a provider
        # reloaded from the dashboard must not leave a stale dimension behind.
        seen = {}
        for provider in self.instances():
            seen[provider_id(provider)] = provider
        for pid in list(seen):
            live = self.context.get_provider_by_id(pid)
            if live is not None:
                seen[pid] = live
        providers = []
        for pid, provider in seen.items():
            entry = {
                "id": pid,
                "model": provider_model(provider),
                "available": self.breakers[pid].available,
                "failures": self.breakers[pid].failures,
                "active": pid in active_ids,
            }
            if hasattr(provider, "get_dim"):
                dim = provider.get_dim()
                if isinstance(dim, int) and dim > 0:
                    entry["dim"] = dim
            providers.append(entry)
        return {
            "available": self.is_available,
            "providers": providers,
        }


class EmbeddingAdapter(NativeBackend):
    def __init__(self, context, settings):
        super().__init__(context, settings, "embedding")

    def profiles(self, *, respect_breaker=True):
        for pid, provider in self.ordered():
            if not respect_breaker or self.breakers[pid].available:
                dim = provider.get_dim()
                if isinstance(dim, int) and dim > 0:
                    yield f"{pid}:{provider_model(provider)}:{dim}", dim, pid, provider

    @property
    def profile_key(self):
        return next((profile for profile, *_ in self.profiles()), "")

    @staticmethod
    def check(vector, dim):
        if len(vector) != dim or any(
            not math.isfinite(x) or abs(x) > 3.4028234e38 for x in vector
        ):
            raise ValueError("Invalid embedding vector")
        return list(vector)

    async def embed_query(self, text, *, profile=None):
        for key, dim, pid, provider in self.profiles(respect_breaker=True):
            if profile is not None and key != profile:
                continue

            async def fetch(provider=provider, dim=dim):
                return self.check(await provider.get_embedding(text), dim)

            try:
                return await self.attempt(pid, fetch)
            except Exception:
                continue
        raise ProviderUnavailable("matching embedding provider unavailable")

    async def embed_documents(self, texts, batch_size=None, *, profile=None):
        values = self.settings.values()
        eff_batch_size = max(
            1, int(batch_size if batch_size is not None else values.get("embed_index_batch_size", 8))
        )
        index_timeout_s = max(
            1.0, float(values.get("embed_index_timeout_ms", 20000)) / 1000.0
        )
        for key, dim, pid, provider in self.profiles(respect_breaker=False):
            if profile is not None and key != profile:
                continue
            vectors = []
            try:
                for start in range(0, len(texts), eff_batch_size):
                    batch = list(texts[start : start + eff_batch_size])

                    async def fetch(provider=provider, batch=batch, dim=dim):
                        rows = await provider.get_embeddings(batch)
                        if len(rows) != len(batch):
                            raise ValueError("Unexpected embedding count")
                        return [self.check(vector, dim) for vector in rows]

                    vectors.extend(
                        await asyncio.wait_for(fetch(), timeout=index_timeout_s)
                    )
                return vectors
            except Exception:
                continue
        raise ProviderUnavailable("matching embedding provider unavailable")


class RerankAdapter(NativeBackend):
    def __init__(self, context, settings):
        super().__init__(context, settings, "rerank")

    async def rerank(self, query, documents, top_n):
        async def score(pid, provider):
            results = await provider.rerank(query, list(documents), top_n=top_n)
            if not results or any(
                not 0 <= item.index < len(documents)
                or not math.isfinite(item.relevance_score)
                for item in results
            ):
                raise ValueError("Invalid rerank response")
            return [RerankScoreItem(row.index, row.relevance_score) for row in results]

        return await self.run(score)


class DecisionAdapter(NativeBackend):
    max_questions_per_batch = 16

    def __init__(self, context, settings):
        super().__init__(context, settings, "decision")

    async def judge_candidates(self, state_text, candidates, threshold):
        questions = {
            rid: DecisionBooleanQuestion(
                instructions=f"在当前对话中，主模型是否需要使用以下能力？{description}"
            )
            for rid, description in candidates.items()
        }

        async def judge(pid, provider):
            answers = await self.context.decision.ask(
                questions, state_text, provider_id=pid
            )
            result = {}
            for rid in questions:
                probability = answers[rid].probability
                if not 0 <= probability <= 1:
                    raise ValueError("Invalid decision probability")
                result[rid] = DecisionVerdict(probability >= threshold, probability)
            return result

        return await self.run(judge)


def refresh_schema(config, backends):
    schema = getattr(config, "schema", None)
    if not isinstance(schema, dict):
        return
    for name, backend in backends.items():
        providers = {provider_id(p): provider_model(p) for p in backend.instances()}
        primary = f"{name}_provider_id"
        for key in (primary, f"fallback_{name}_provider_ids"):
            if key in schema:
                ids = list(providers)
                labels = [
                    f"{pid} · {providers[pid]}" if providers[pid] else pid
                    for pid in ids
                ]
                if key == primary:
                    ids.insert(0, "")
                    labels.insert(0, "自动选择")
                schema[key].update(options=ids, labels=labels)
