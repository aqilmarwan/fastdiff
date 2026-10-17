"""A cancelled request must keep the GPU until its work has stopped.

A generation runs in a worker thread that cannot be interrupted. When the client
goes away -- a closed tab, a client timeout -- Modal cancels the request, and
Starlette cancels the stream with an anyio cancel scope, which re-delivers the
cancellation at every await inside it. On 2026-10-16 that cancelled the wait for
the worker too, released the process-wide generation lock while the thread was
still on the GPU, and let the next request start a second thread on the same
TensorRT contexts: "Myelin: Called with an already loaded binary graph", then a
generation that hung for ten minutes.
"""

from __future__ import annotations

import asyncio
import threading
import time

import anyio

import main
from schemas import GenerationParams


class _Result:
    def model_dump(self, by_alias: bool = False) -> dict:
        return {}


def test_a_cancelled_request_keeps_the_gpu_until_its_work_finishes():
    variant = main.registry.variants()[0].id
    lock = threading.Lock()
    active = 0
    overlapped = False
    first_may_finish = threading.Event()
    first_finished = threading.Event()

    def job(params, emit):
        nonlocal active, overlapped
        with lock:
            active += 1
            overlapped = overlapped or active > 1
        emit({"type": "progress", "step": 1, "totalSteps": 2})
        if params.seed == 1:
            first_may_finish.wait(5)
        time.sleep(0.05)
        with lock:
            active -= 1
        if params.seed == 1:
            first_finished.set()
        return _Result()

    async def scenario() -> list:
        started = anyio.Event()
        scope_box: list = []
        second_events: list = []

        async def first() -> None:
            with anyio.CancelScope() as scope:
                scope_box.append(scope)
                async for _event in main._stream(GenerationParams(prompt="a", variant_id=variant, seed=1), job):
                    started.set()

        async def second() -> None:
            async for event in main._stream(GenerationParams(prompt="b", variant_id=variant, seed=2), job):
                second_events.append(event)

        async with anyio.create_task_group() as group:
            group.start_soon(first)
            await started.wait()
            scope_box[0].cancel()  # the client went away mid-generation
            await anyio.sleep(0.05)
            group.start_soon(second)
            await anyio.sleep(0.2)
            # The first job is still on the GPU: the second must still be waiting.
            assert not second_events, "a second generation started while the first was still running"
            first_may_finish.set()
        return second_events

    second_events = asyncio.run(scenario())
    assert first_finished.is_set()
    assert not overlapped
    assert any('"done"' in event for event in second_events)
