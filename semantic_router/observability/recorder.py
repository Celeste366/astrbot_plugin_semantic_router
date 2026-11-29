"""Non-blocking async trace writer with bounded queue and rolling trim."""

from __future__ import annotations

import asyncio

from ..contracts import RoutingDecisionTrace, StorageProtocol, TraceRecorderProtocol

_QUEUE_MAXSIZE = 500
_TRIM_EVERY = 50


class TraceRecorder(TraceRecorderProtocol):
    """submit() never blocks the chat loop; the oldest trace is dropped on overflow."""

    def __init__(
        self, store: StorageProtocol, max_traces: int = 2000
    ) -> None:
        self._store = store
        self._max_traces = max(0, int(max_traces))
        self._queue: asyncio.Queue[RoutingDecisionTrace] = asyncio.Queue(
            maxsize=_QUEUE_MAXSIZE
        )
        self._task: asyncio.Task[None] | None = None
        self._written = 0

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(
                self._worker(), name="semantic-router-trace-recorder"
            )

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=10.0)
        except (TimeoutError, asyncio.TimeoutError):
            pass
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None
        await self._trim()

    def submit(self, trace: RoutingDecisionTrace) -> None:
        try:
            self._queue.put_nowait(trace)
            return
        except asyncio.QueueFull:
            pass
        # Bounded queue: evict the oldest item so submit() stays O(1)/non-blocking.
        try:
            dropped = self._queue.get_nowait()
            del dropped
            self._queue.task_done()
        except asyncio.QueueEmpty:
            pass
        try:
            self._queue.put_nowait(trace)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------
    async def _worker(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            while len(batch) < 64:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            try:
                batch_writer = getattr(self._store, "insert_traces_batch", None)
                if callable(batch_writer):
                    await batch_writer(batch)
                else:
                    for item in batch:
                        await self._store.insert_trace(item)
                self._written += len(batch)
                if self._written >= _TRIM_EVERY:
                    self._written %= _TRIM_EVERY
                    await self._trim()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Observability must never break the chat main path.
                pass
            finally:
                for _ in batch:
                    self._queue.task_done()

    async def _trim(self) -> None:
        trimmer = getattr(self._store, "delete_oldest_traces", None)
        if trimmer is None:
            return
        try:
            await trimmer(self._max_traces)
        except Exception:
            pass
