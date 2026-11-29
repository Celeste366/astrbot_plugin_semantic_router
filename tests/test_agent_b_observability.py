"""Agent B: async trace recorder and F2 threshold calibration."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_router.contracts import (  # noqa: E402
    RoutingDecisionTrace,
    TraceRecorderProtocol,
)
from semantic_router.observability import (  # noqa: E402
    TraceRecorder,
    calibrate_from_dataset,
)
from semantic_router.storage import SQLiteStore  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "sample_benchmark.jsonl"


def make_trace(i: int) -> RoutingDecisionTrace:
    return RoutingDecisionTrace(
        request_id=f"req-{i}",
        created_at=time.time() + i * 0.001,
        umo="test:session",
        conversation_id="cid",
        router_mode="active",
        query_primary=f"query {i}",
        query_retrieval=f"query {i}",
        latency_ms={"total": 10.0 + i},
        initial_tool_count=20,
        selected_tool_count=i % 5,
        tokens_before=1000,
        tokens_after=700,
    )


def test_recorder_async_write_queue_overflow_and_trim(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "router.db")

    async def scenario() -> None:
        await store.initialize()
        recorder = TraceRecorder(store, max_traces=2000)
        assert isinstance(recorder, TraceRecorderProtocol)
        await recorder.start()
        for i in range(8):
            recorder.submit(make_trace(i))
        await recorder.stop()
        rows = await store.query_traces(limit=100)
        assert len(rows) == 8
        assert {row["request_id"] for row in rows} == {f"req-{i}" for i in range(8)}

        # Submitting before start is fine; full queue evicts the oldest entries.
        overflow = TraceRecorder(store, max_traces=2000)
        for i in range(600):
            overflow.submit(make_trace(i + 1000))
        await overflow.start()
        await overflow.stop()
        overflow_rows = await store.query_traces(limit=1000)
        assert len(overflow_rows) == 8 + 500
        assert "req-1000" not in {row["request_id"] for row in overflow_rows}

        # Rolling trim keeps at most max_traces rows.
        trimmer = TraceRecorder(store, max_traces=3)
        for i in range(4000, 4010):
            trimmer.submit(make_trace(i))
        await trimmer.start()
        await trimmer.stop()
        final_rows = await store.query_traces(limit=1000)
        assert len(final_rows) == 3
        assert {row["request_id"] for row in final_rows} == {
            "req-4007", "req-4008", "req-4009"
        }
        await store.close()

    asyncio.run(scenario())


def test_calibrator_on_sample_benchmark() -> None:
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 20
    result = calibrate_from_dataset(rows)
    assert set(result["recommended"]) == {
        "low_threshold", "high_threshold", "dropoff_ratio"
    }
    assert result["evaluated"] == 5 * 5 * 4
    assert result["beta"] == 2.0
    metrics = result["metrics"]
    assert set(metrics) == {"recall", "precision", "f2", "zero_tool_rate"}
    assert metrics["zero_tool_rate"] >= 0.85
    assert 0.0 <= metrics["f2"] <= 1.0
    assert metrics["f2"] > 0.5
    assert result["recommended"]["high_threshold"] >= result["recommended"]["low_threshold"]


def test_calibrator_recall_weight_and_constraint_fallback() -> None:
    rows = [
        {"is_chat_only": False, "expected_ids": ["a", "b"],
         "candidate_scores": [{"resource_id": "a", "score": 0.8},
                              {"resource_id": "b", "score": 0.5},
                              {"resource_id": "c", "score": 0.2}]},
        {"is_chat_only": True, "expected_ids": [],
         "candidate_scores": [{"resource_id": "a", "score": 0.05}]},
    ]
    result = calibrate_from_dataset(
        rows,
        low_grid=(0.1, 0.3),
        high_grid=(0.4, 0.6),
        dropoff_grid=(0.3, 0.5),
    )
    assert result["metrics"]["recall"] >= result["metrics"]["precision"] - 1e-9

    # No grid point satisfies the chat-zero constraint -> defaults are returned.
    impossible = [
        {"is_chat_only": True, "expected_ids": [],
         "candidate_scores": [{"resource_id": "a", "score": 0.99}]}
    ]
    fallback = calibrate_from_dataset(impossible, low_grid=(0.1,), high_grid=(0.5,),
                                      dropoff_grid=(0.4,))
    assert fallback["recommended"]["low_threshold"] == 0.18
    assert fallback["recommended"]["high_threshold"] == 0.52
    assert fallback["recommended"]["dropoff_ratio"] == 0.45
