"""Render a few PDF pages ahead of scoring, without sharing PyMuPDF or CUDA."""
import atexit
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os


_pool = None
_pool_size = None


def worker_count():
    """Two CPU workers by default; set VISUAL_RAG_PDF_WORKERS=1 to disable."""
    value = os.environ.get("VISUAL_RAG_PDF_WORKERS", "2")
    try:
        count = int(value)
    except ValueError:
        raise ValueError("VISUAL_RAG_PDF_WORKERS must be an integer from 1 to 4") from None
    if not 1 <= count <= 4:
        raise ValueError("VISUAL_RAG_PDF_WORKERS must be an integer from 1 to 4")
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(count, available or 1)


def render_page(page, dpi):
    """Each process opens its own PDF; only the RGB image comes back."""
    import pymupdf

    with pymupdf.open(page["filepath"]) as pdf:
        return pdf[page["page_num"] - 1].get_pixmap(
            dpi=dpi, alpha=False).pil_image().convert("RGB")


def close_workers():
    global _pool, _pool_size
    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)
    _pool = None
    _pool_size = None


def rendering_pool(count):
    global _pool, _pool_size
    if _pool is None or _pool_size != count:
        close_workers()
        # Spawn starts clean CPU processes even when CUDA is already in use.
        _pool = ProcessPoolExecutor(max_workers=count,
                                    mp_context=multiprocessing.get_context("spawn"))
        _pool_size = count
        print(f"PDF rendering: {count} CPU workers; scoring stays in page order.", flush=True)
    return _pool


def iter_page_images(pages, dpi=150):
    """Yield images in input order, keeping only a few pending renders in memory."""
    if not pages:
        return
    count = min(worker_count(), len(pages))
    if count == 1:
        for page in pages:
            yield render_page(page, dpi)
        return

    pool = rendering_pool(count)
    sources = iter(pages)
    pending = deque()
    try:
        for _ in range(count):
            pending.append(pool.submit(render_page, next(sources), dpi))
        while pending:
            image = pending.popleft().result()
            following = next(sources, None)
            if following is not None:
                pending.append(pool.submit(render_page, following, dpi))
            yield image
    finally:
        for future in pending:
            future.cancel()


atexit.register(close_workers)
