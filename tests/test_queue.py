import pytest

from catdog.config import Config
from catdog.queue import run_with_retries


def test_queue_retries_are_bounded_and_enable_resume():
    calls = []

    def transient(config, resume=False):
        calls.append(resume)
        if len(calls) == 1:
            raise OSError("temporary download failure")
        return "completed"

    assert run_with_retries(Config(), transient, retries=1) == "completed"
    assert calls == [False, True]
    calls.clear()
    with pytest.raises(OSError):
        run_with_retries(Config(), transient, retries=0)
    assert calls == [False]
