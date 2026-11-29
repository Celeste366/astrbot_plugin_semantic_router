import json
import math
import os
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import RouterSettings

PROVIDER_DEFAULTS = {
    f"{prefix}{kind}_provider_id{suffix}": default
    for kind in ("embedding", "rerank", "decision")
    for prefix, suffix, default in (("", "", ""), ("fallback_", "s", []))
}
DEFAULTS = {
    **asdict(RouterSettings()),
    **PROVIDER_DEFAULTS,
    "embed_timeout_ms": 2500,
    "rerank_timeout_ms": 2500,
    "context_user_turns": 2,
    "embed_index_timeout_ms": 20000,
    "embed_index_batch_size": 8,
}
STRING_CHOICES = {"ultimate_fallback_strategy": {"keep_all", "minimal_safe"}}


def validated(key, value):
    if key not in DEFAULTS:
        raise ValueError(f"未知配置项：{key}")
    default = DEFAULTS[key]
    if isinstance(default, Enum):
        return type(default)(value)
    if isinstance(default, list):
        if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
            raise ValueError(key)
        return list(dict.fromkeys(value))
    if isinstance(default, float):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(key)
        return float(value)
    if type(value) is not type(default):
        raise ValueError(key)
    if type(default) is int and (
        value < 0
        or (
            key.endswith("_ms")
            or key in {
                "decision_batch_size",
                "embed_index_batch_size",
                "progressive_top_k",
                "on_demand_sticky_max_keep",
            }
        )
        and not value
    ):
        raise ValueError(key)
    if key in STRING_CHOICES and value not in STRING_CHOICES[key]:
        raise ValueError(key)
    return value


class SettingsStore:
    def __init__(self, native, detail_path):
        self.native = native
        self.path = detail_path
        schema_path = Path(__file__).resolve().parents[1] / "_conf_schema.json"
        self.native_keys = set(json.loads(schema_path.read_text(encoding="utf-8")))
        try:
            detail = json.loads(detail_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, OSError):
            detail = {}
        self.detail = {}
        for key, value in detail.items() if isinstance(detail, dict) else ():
            if key in DEFAULTS and key not in self.native_keys:
                try:
                    self.detail[key] = validated(key, value)
                except ValueError:
                    pass

    def values(self):
        values = {**DEFAULTS, **self.detail}
        for key in self.native_keys:
            if key in self.native:
                try:
                    values[key] = validated(key, self.native[key])
                except ValueError:
                    pass
        return {k: list(v) if isinstance(v, list) else v for k, v in values.items()}

    def router(self):
        values = self.values()
        return RouterSettings(
            **{k: values[k] for k in RouterSettings.__dataclass_fields__}
        )

    def save(self, updates):
        changes = {key: validated(key, value) for key, value in updates.items()}
        current = {**self.values(), **changes}
        if (
            not current["low_threshold"]
            <= current["gray_keep_threshold"]
            <= current["high_threshold"]
        ):
            raise ValueError("阈值应满足 low <= gray_keep <= high")
        detail = {
            **self.detail,
            **{k: v for k, v in changes.items() if k not in self.native_keys},
        }
        native = {k: v for k, v in changes.items() if k in self.native_keys}
        previous = {k: self.native[k] for k in native if k in self.native}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            if detail != self.detail:
                with NamedTemporaryFile(
                    "w", dir=self.path.parent, delete=False, encoding="utf-8"
                ) as file:
                    temporary = file.name
                    json.dump(detail, file, ensure_ascii=False, indent=2)
            if native:
                self.native.update(native)
                try:
                    save = getattr(self.native, "save_config", None)
                    if save:
                        save()
                except Exception:
                    for key in native.keys() - previous.keys():
                        self.native.pop(key, None)
                    self.native.update(previous)
                    raise
            if temporary:
                os.replace(temporary, self.path)
            self.detail = detail
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        return self.values()
