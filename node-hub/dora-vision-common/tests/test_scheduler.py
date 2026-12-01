"""Tests for the frame scheduler and ordered results."""

from concurrent.futures import Future

from dora_vision_common.scheduler import Job, OrderedResults, Scheduler


def job(stream, sequence, deadline=100):
    """Return a job for `stream` with the given sequence and deadline."""
    return Job(stream, sequence, sequence, deadline, None)


def test_secondary_served_within_three_dispatches():
    """The weighted policy serves a secondary stream at least every third turn."""
    scheduler = Scheduler(5, "weighted")
    for sequence in range(4):
        scheduler.put(job("primary", sequence))
        scheduler.put(job("secondary", sequence))
    assert [scheduler.take(1)[0].stream_id for _ in range(6)] == [
        "primary", "primary", "secondary", "primary", "primary", "secondary",
    ]


def test_expired_frame_never_reaches_worker():
    """A job past its deadline is returned as expired, never taken."""
    scheduler = Scheduler(4, "fifo")
    scheduler.put(job("primary", 1))
    scheduler.put(job("primary", 2, 20))
    scheduler.put(job("secondary", 3))
    selected, expired = scheduler.take(20)
    assert selected.sequence == 1
    assert [item.sequence for item in expired] == [2]
    assert scheduler.take(20)[0].sequence == 3
    assert scheduler.take(20) == (None, [])


def test_bounded_stream_queue_reports_displacement():
    """A full stream queue displaces and reports its oldest job."""
    scheduler = Scheduler(1, "fifo")
    old = job("primary", 1)
    new = job("primary", 2)
    assert scheduler.put(old) is None
    assert scheduler.put(new) == old
    assert scheduler.take(9) == (new, [])


def test_fifo_uses_arrival_order_across_streams():
    """The fifo policy takes the oldest job across all streams."""
    scheduler = Scheduler(2, "fifo")
    older = job("secondary", 1)
    scheduler.put(older)
    scheduler.put(job("primary", 2))
    assert scheduler.take(9) == (older, [])


def test_worker_completion_keeps_per_stream_order():
    """Results are released in arrival order within each stream."""
    pending = OrderedResults()
    earlier, later, other = Future(), Future(), Future()
    pending.add(job("primary", 2), earlier)
    pending.add(job("primary", 3), later)
    pending.add(job("secondary", 1), other)
    later.set_result(["later"])
    other.set_result(["other"])
    assert [j.sequence for j, _ in pending.ready()] == [1]
    assert len(pending) == 2
    earlier.set_result(["earlier"])
    assert [j.sequence for j, _ in pending.ready()] == [2, 3]
    assert len(pending) == 0
