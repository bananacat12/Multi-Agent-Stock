"""Bound synchronous storage work across event loops in this process."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

_workers = ThreadPoolExecutor(max_workers=5, thread_name_prefix="stock-db")
_capacity = BoundedSemaphore(15)
_progress_capacity = BoundedSemaphore(5)


class StorageBusy(RuntimeError):
    pass


async def _run(func, args, kwargs, progress):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + (0.25 if progress else 1.0)
    while True:
        if not progress or _progress_capacity.acquire(blocking=False):
            if _capacity.acquire(blocking=False):
                break
            if progress:
                _progress_capacity.release()
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise StorageBusy("storage_busy")
        await asyncio.sleep(min(0.025, remaining))

    def release():
        _capacity.release()
        if progress:
            _progress_capacity.release()

    try:
        future = _workers.submit(func, *args, **kwargs)
    except BaseException:
        release()
        raise
    future.add_done_callback(lambda _: release())
    return await asyncio.wrap_future(future)


async def run_db(func, *args, **kwargs):
    return await _run(func, args, kwargs, False)


async def run_progress(func, *args, **kwargs):
    return await _run(func, args, kwargs, True)
