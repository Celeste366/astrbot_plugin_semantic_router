"""Agent B: tokenisation, query construction, WRRF hybrid recall and fallbacks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_router.contracts import (  # noqa: E402
    ManualEnrichment,
    QueryBuilderProtocol,
    ResourceDocument,
    ResourceKind,
    ResourcePolicy,
    RetrieverProtocol,
    RouterSettings,
)
from semantic_router.retrieval import (  # noqa: E402
    HybridRetriever,
    QueryBuilder,
    build_corpus_tokens,
    tokenize_identifier,
)
from semantic_router.storage import IndexSnapshot  # noqa: E402


def doc(resource_id: str, name: str, description: str, values: list[float]) -> tuple[ResourceDocument, bytes]:
    return (
        ResourceDocument(
            resource_id=resource_id,
            kind=ResourceKind.TOOL,
            name=name,
            origin="unit_test",
            description=description,
            parameters_summary="x: int",
            embedding_text=f"{name} {description}",
            content_hash=f"hash-{resource_id}",
            enrichment=ManualEnrichment(aliases=["别名"], use_cases=[description]),
        ),
        np.asarray(values, dtype="<f4").tobytes(),
    )


def test_identifier_and_chinese_tokenisation() -> None:
    snake = tokenize_identifier("bili_watch_video")
    assert snake[0] == "bili_watch_video"
    assert {"bili", "watch", "video"} <= set(snake)

    camel = tokenize_identifier("getUserInfo")
    assert "getuserinfo" in camel
    assert {"get", "user", "info"} <= set(camel)

    chinese = tokenize_identifier("搜索视频")
    assert chinese
    assert any("搜索" in token or "视频" in token for token in chinese)


def test_field_weighting_in_corpus_tokens() -> None:
    resource, _ = doc("tool:weather", "weather", "查询天气", [1.0, 0.0])
    tokens = build_corpus_tokens(resource)
    assert tokens.count("weather") >= 3  # name(3x) + full resource_id tokens
    assert "查询" in tokens or "天气" in tokens


def test_query_builder_denoise_anchors_and_coreference() -> None:
    builder = QueryBuilder()
    assert isinstance(builder, QueryBuilderProtocol)
    built = builder.build(
        prompt="  继续\x00做这个  ",
        contexts=[
            {"role": "assistant", "content": "这是非常长的助手角色扮演噪声" * 100},
            {"role": "user", "content": "刚才那个视频"},
            {"role": "user", "content": "帮我看下详情"},
        ],
        has_images=True,
        has_audios=True,
        file_exts=[".pdf", "pdf", ".csv"],
        quoted_text="引用内容",
        recent_tool_names=["bili_watch_video", "bili_watch_video"],
        context_user_turns=1,
    )
    assert "[附带图片]" in built.primary
    assert "[附带音频]" in built.primary
    assert built.primary.count("[附带文件: .pdf]") == 1
    assert "[附带文件: .csv]" in built.primary
    assert "[引用消息: 引用内容]" in built.primary
    assert "\x00" not in built.primary

    # Only the most recent single user turn is kept; assistant noise is gone.
    assert "刚才那个视频" not in built.context_summary
    assert "帮我看下详情" in built.context_summary
    assert "角色扮演噪声" not in built.context_summary
    assert "[近期工具: bili_watch_video]" in built.context_summary

    assert built.expanded is True
    assert built.retrieval_text.startswith(built.primary + "\n上下文: ")
    assert "[Recent Context]:" in built.rerank_text
    assert len(built.rerank_text) <= 600

    short_no_context = builder.build(prompt="今天天气怎么样", contexts=())
    assert short_no_context.expanded is False
    assert short_no_context.retrieval_text == short_no_context.primary

    long_prompt = "请帮我查找并整理" + "很长的说明文字" * 20
    no_coref = builder.build(
        prompt=long_prompt,
        contexts=[{"role": "user", "content": "较早的一条消息"}],
    )
    assert no_coref.expanded is False
    assert no_coref.retrieval_text == no_coref.primary


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("[MSG_ID:12345]", ""),
        ("[MSG_ID:1]", ""),
        ("看图片 [MSG_ID:-2086609109]", "看图片"),
        ("[引用消息(Mariner: 图片 MSG_ID:12345)]", "[引用消息(Mariner: 图片)]"),
        ("[引用消息: 内容 msg_id = -12345]", "[引用消息: 内容]"),
        ("帮我撤回上一条消息 [MSG_ID:12345]", "帮我撤回上一条消息"),
        (
            "[附带图片] [附带音频] [附带文件: .pdf] [偷笑] [msg_id=1]",
            "[附带图片] [附带音频] [附带文件: .pdf] [偷笑]",
        ),
        ("查 MY_MSG_ID:12345 的值", "查 MY_MSG_ID:12345 的值"),
    ],
)
def test_query_builder_strips_adapter_message_ids(prompt: str, expected: str) -> None:
    built = QueryBuilder().build(prompt=prompt, contexts=())
    assert built.primary == built.retrieval_text == built.rerank_text == expected


def test_query_builder_cleans_history_and_expands_short_message() -> None:
    contexts = [
        {"role": "user", "content": "如何进入设置？ [MSG_ID:-42]"},
        {"role": "user", "content": "[MSG_ID:7]"},
    ]
    built = QueryBuilder().build(prompt="怎么开？ [MSG_ID:1044956730]", contexts=contexts)

    assert built.primary == "怎么开？"
    assert built.expanded is True
    assert built.context_summary == "如何进入设置？"
    assert built.retrieval_text == "怎么开？\n上下文: 如何进入设置？"
    assert "MSG_ID" not in built.rerank_text
    assert contexts[0]["content"] == "如何进入设置？ [MSG_ID:-42]"


def test_query_builder_cleans_quoted_text_before_building_its_anchor() -> None:
    builder = QueryBuilder()
    built = builder.build(
        prompt="看一下", contexts=(), quoted_text="内容 [偷笑] MSG_ID:-12345"
    )
    assert built.primary == "看一下\n[引用消息: 内容 [偷笑]]"

    empty = builder.build(prompt="[MSG_ID:1]", contexts=(), quoted_text="[MSG_ID:2]")
    assert empty.primary == ""


def _setup_retriever() -> tuple[HybridRetriever, dict[str, bytes], set[str]]:
    retriever = HybridRetriever()
    assert isinstance(retriever, RetrieverProtocol)
    d1, v1 = doc("tool:weather", "weather", "查询天气", [1.0, 0.0, 0.0, 0.0])
    d2, v2 = doc("tool:web_search", "web_search", "网页搜索", [0.0, 1.0, 0.0, 0.0])
    d3, v3 = doc("mcp:bili:watch_video", "watch_video", "观看视频", [0.0, 0.0, 1.0, 0.0])
    vectors = {d1.resource_id: v1, d2.resource_id: v2, d3.resource_id: v3}
    retriever.rebuild_snapshot([d1, d2, d3], vectors, 4)
    return retriever, vectors, {d1.resource_id, d2.resource_id, d3.resource_id}


def test_hybrid_wrrf_fields_blacklist_and_allowed_ids() -> None:
    retriever, _, allowed = _setup_retriever()
    assert isinstance(retriever.snapshot, IndexSnapshot)
    assert retriever.snapshot.matrix.flags.writeable is False
    assert retriever.snapshot.matrix.shape == (3, 4)
    np.testing.assert_allclose(
        np.linalg.norm(retriever.snapshot.matrix, axis=1), 1.0, atol=1e-6
    )

    candidates, flags = retriever.retrieve(
        query_text="weather 天气",
        query_vector=[1.0, 0.0, 0.0, 0.0],
        allowed_ids=allowed,
        settings=RouterSettings(),
    )
    assert flags == []
    assert len(candidates) > 0
    assert candidates[0].resource_id == "tool:weather"
    assert candidates[0].dense_rank == 1
    assert candidates[0].dense_score is not None
    assert candidates[0].wrrf_score > 0
    assert all(c.bm25_rank is None or c.bm25_rank >= 1 for c in candidates)
    assert [c.wrrf_score for c in candidates] == sorted(
        [c.wrrf_score for c in candidates], reverse=True
    )

    # blacklist is excluded regardless of allowed_ids.
    snapshot = retriever.snapshot
    d2 = snapshot.documents_by_id["tool:web_search"]
    d2.enrichment.policy = ResourcePolicy.BLACKLIST
    filtered, _ = retriever.retrieve(
        query_text="weather",
        query_vector=[1.0, 0.0, 0.0, 0.0],
        allowed_ids=allowed,
        settings=RouterSettings(),
    )
    assert "tool:web_search" not in {c.resource_id for c in filtered}
    d2.enrichment.policy = ResourcePolicy.AUTO

    scoped, _ = retriever.retrieve(
        query_text="视频",
        query_vector=[0.0, 0.0, 1.0, 0.0],
        allowed_ids={"mcp:bili:watch_video"},
        settings=RouterSettings(),
    )
    assert {c.resource_id for c in scoped} <= {"mcp:bili:watch_video"}


def test_embedding_fallback_expands_bm25_recall() -> None:
    retriever, _, allowed = _setup_retriever()
    settings = RouterSettings(bm25_top_k=1, rerank_max_candidates=3)

    degraded, flags = retriever.retrieve(
        query_text="weather web_search watch_video",
        query_vector=None,
        allowed_ids=allowed,
        settings=settings,
    )
    assert "embed_fallback_bm25" in flags
    assert all(c.dense_rank is None for c in degraded)
    # BM25 cap lifted to rerank_max_candidates -> more than the normal top-1.
    assert len(degraded) > settings.bm25_top_k

    dim_mismatch, mismatch_flags = retriever.retrieve(
        query_text="weather",
        query_vector=[1.0, 0.0],
        allowed_ids=allowed,
        settings=RouterSettings(),
    )
    assert "embed_fallback_bm25" in mismatch_flags
    assert len(dim_mismatch) > 0
