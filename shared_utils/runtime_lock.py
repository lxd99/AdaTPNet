import contextlib
import fcntl
import os


@contextlib.contextmanager
def runtime_load_lock():
    """Serialize dataset loading across concurrent runtime measurements.

    Loading the large TGB datasets is memory-bandwidth intensive and slows down CPU-bound models that are
    being timed on other GPUs. When RUNTIME_LOAD_LOCK names a file, at most one process holding this lock
    loads data at a time; otherwise the lock is a no-op.
    """
    path = os.environ.get("RUNTIME_LOAD_LOCK")
    if not path:
        yield
        return
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
