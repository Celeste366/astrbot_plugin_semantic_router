"""Stage 2: denoised query construction and adaptive coreference expansion."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..contracts import BuiltQuery, QueryBuilderProtocol

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BRACKETED_MSG_ID = re.compile(r"\[MSG_ID\s*[:=]\s*[^\]]*\]", re.I)
_INLINE_MSG_ID = re.compile(r"(?<![A-Za-z0-9_])MSG_ID\s*[:=]\s*-?\d+\b", re.I)
_SPACE_BEFORE_CLOSE = re.compile(r"[ \t]+(?=[)\]])")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_COREFERENCE = re.compile(
    r"这|那|它|他|她|刚才|继续|再来|顺便|上面|同一个|评论|详情|重试"
)
_CONTEXT_LIMIT = 400
_RERANK_LIMIT = 600
_PRIMARY_SHORT_LIMIT = 18


def _text_of_content(content: Any) -> str:
    """Accept plain strings or OpenAI-style multimodal content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                if part.get("type") == "text" and part.get("text"):
                    parts.append(str(part["text"]))
        return " ".join(parts)
    return "" if content is None else str(content)


def _clean(text: str) -> str:
    cleaned = _CONTROL_CHARS.sub("", text or "")
    without_ids = _INLINE_MSG_ID.sub("", _BRACKETED_MSG_ID.sub("", cleaned))
    if without_ids != cleaned:
        cleaned = _SPACE_BEFORE_CLOSE.sub("", without_ids)
    cleaned = _MULTI_SPACE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE.sub("\n\n", cleaned)
    return cleaned.strip()


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


class QueryBuilder(QueryBuilderProtocol):
    """Stateless query builder; safe to share across turns."""

    def build(
        self,
        *,
        prompt: str,
        contexts: Sequence[Mapping[str, Any]],
        has_images: bool = False,
        has_audios: bool = False,
        file_exts: Sequence[str] = (),
        quoted_text: str = "",
        recent_tool_names: Sequence[str] = (),
        context_user_turns: int = 2,
    ) -> BuiltQuery:
        primary = _clean(prompt)

        # Lightweight modality anchors; never dump raw attachment payloads.
        anchors: list[str] = []
        if has_images:
            anchors.append("[附带图片]")
        if has_audios:
            anchors.append("[附带音频]")
        seen_exts: list[str] = []
        for ext in file_exts:
            suffix = str(ext).strip().lower()
            if not suffix:
                continue
            suffix = suffix if suffix.startswith(".") else f".{suffix}"
            if suffix not in seen_exts:
                seen_exts.append(suffix)
        for suffix in seen_exts:
            anchors.append(f"[附带文件: {suffix}]")
        quote = _clean(quoted_text)
        if quote:
            anchors.append(f"[引用消息: {_clip(quote, 120)}]")
        if anchors:
            primary = f"{primary}\n{' '.join(anchors)}".strip()

        # Walk backwards over the OpenAI-format message list; take only the
        # most recent N *user* turns so long assistant role-play text is dropped.
        user_turns: list[str] = []
        for message in reversed(list(contexts or ())):
            if len(user_turns) >= max(0, int(context_user_turns)):
                break
            if not isinstance(message, Mapping):
                continue
            if str(message.get("role", "")).lower() != "user":
                continue
            text = _clean(_text_of_content(message.get("content")))
            if text:
                user_turns.append(text)
        user_turns.reverse()

        summary_parts = list(user_turns)
        if recent_tool_names:
            unique_tools: list[str] = []
            for name in recent_tool_names:
                name = str(name).strip()
                if name and name not in unique_tools:
                    unique_tools.append(name)
            if unique_tools:
                summary_parts.append(f"[近期工具: {', '.join(unique_tools)}]")
        context_summary = _clip("\n".join(summary_parts), _CONTEXT_LIMIT)

        expanded = bool(
            context_summary
            and (len(primary) < _PRIMARY_SHORT_LIMIT or _COREFERENCE.search(primary))
        )
        if expanded:
            retrieval_text = f"{primary}\n上下文: {context_summary}"
        else:
            retrieval_text = primary

        if context_summary:
            rerank_text = _clip(
                f"{primary}\n[Recent Context]: {context_summary}", _RERANK_LIMIT
            )
        else:
            rerank_text = _clip(primary, _RERANK_LIMIT)

        return BuiltQuery(
            primary=primary,
            context_summary=context_summary,
            retrieval_text=retrieval_text,
            rerank_text=rerank_text,
            expanded=expanded,
        )
