"""Tests for ``agent.sigint`` (#143)."""

from __future__ import annotations

import itertools
import signal
import threading

import pytest

from agent.sigint import hold_sigint


@pytest.fixture
def seen():
    """Install a recording SIGINT handler; restore the old one after."""
    calls: list[int] = []

    def _handler(signum, _frame):
        calls.append(signum)

    before = signal.signal(signal.SIGINT, _handler)
    calls_and_handler = (calls, _handler)
    yield calls_and_handler
    signal.signal(signal.SIGINT, before)


def _press():
    signal.raise_signal(signal.SIGINT)


def test_press_is_held_and_the_hold_does_not_linger(seen):
    calls, handler = seen
    with hold_sigint() as hold:
        assert not hold.pressed
        _press()
        assert hold.pressed
        assert calls == []
    # Well inside the 10 s ceiling, but the work is done.
    assert signal.getsignal(signal.SIGINT) is handler
    _press()
    assert calls == [signal.SIGINT]


def test_handler_is_restored_when_the_block_raises(seen):
    _calls, handler = seen
    with pytest.raises(RuntimeError), hold_sigint():
        raise RuntimeError("boom")
    assert signal.getsignal(signal.SIGINT) is handler


def test_press_after_the_ceiling_reaches_the_previous_handler(seen):
    calls, _handler = seen
    with hold_sigint(ceiling_s=0) as hold:
        _press()
        assert calls == [signal.SIGINT]
    assert hold.pressed


def test_ending_a_hold_leaves_a_newer_one_in_place(seen):
    """``run()``'s hold can end after ``main()``'s has started."""
    calls, handler = seen
    older, newer = hold_sigint(), hold_sigint()
    older.__enter__()
    held = newer.__enter__()
    older.__exit__(None, None, None)
    _press()
    assert held.pressed
    assert calls == []
    newer.__exit__(None, None, None)
    assert signal.getsignal(signal.SIGINT) is handler


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))), ids=str)
def test_overlapping_holds_restore_the_handler_in_any_exit_order(seen, order):
    """0 is the oldest hold. Three, because with two a hold that remembers
    its neighbour's handler can still get it right by luck."""
    calls, handler = seen
    holds = [hold_sigint() for _ in range(3)]
    for hold in holds:
        hold.__enter__()
    _press()
    assert calls == []
    for i in order:
        holds[i].__exit__(None, None, None)
    assert signal.getsignal(signal.SIGINT) is handler


def test_press_after_a_newer_holds_ceiling_skips_the_older_hold(seen):
    calls, _handler = seen
    with hold_sigint(), hold_sigint(ceiling_s=0):
        _press()
        assert calls == [signal.SIGINT]


def test_off_the_main_thread_it_does_nothing(seen):
    _calls, handler = seen
    during: list[object] = []

    def _work():
        with hold_sigint():
            during.append(signal.getsignal(signal.SIGINT))

    thread = threading.Thread(target=_work)
    thread.start()
    thread.join()
    assert during == [handler]


def test_an_ignored_sigint_stays_ignored(seen):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with hold_sigint():
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
