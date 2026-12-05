from __future__ import annotations

import gc
from contextlib import contextmanager
from pathlib import Path

import torch
from filelock import FileLock, Timeout


@contextmanager
def gpu_lock(device: str):
    if not device.startswith("cuda"):
        yield
        return
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    properties = torch.cuda.get_device_properties(index)
    identity = str(getattr(properties, "uuid", index)).replace(":", "_")
    path = Path.home() / ".cache" / "catdog" / f"gpu-{identity}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise RuntimeError(
            "Another CatDog job owns this GPU; submit configs to the shared queue"
        ) from error
    try:
        yield
    finally:
        lock.release()


def run_with_retries(config, trainer, retries=0, resume=False):
    if retries < 0:
        raise ValueError("retries must be nonnegative")
    for attempt in range(retries + 1):
        try:
            return trainer(config, resume=resume or attempt > 0)
        except Exception:
            if attempt == retries:
                raise
        # Leave the exception block before clearing memory so traceback tensors are released.
        print(f"Retrying {config.experiment_id}: attempt {attempt + 2}/{retries + 1}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
