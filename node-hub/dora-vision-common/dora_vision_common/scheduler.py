"""Bounded admission and per-stream result ordering for image inference."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import cycle

from .contract import Detection, ImageFrame


@dataclass(frozen=True, slots=True)
class Job:
    """An image waiting for inference, with its stream, order and deadline."""

    stream_id: str
    sequence: int
    received_ns: int
    deadline_ns: int
    frame: ImageFrame


class Scheduler:
    """Per-stream bounded queues that pick the next image to infer.

    `fifo` takes the oldest image across all streams. `weighted` gives the
    stream named `primary` two turns for every turn of the other streams, while
    both have work. Images past their deadline are dropped.
    """

    def __init__(self, capacity_per_stream: int, policy: str) -> None:
        """Create a scheduler.

        Args:
            capacity_per_stream: The most images a stream may have queued.
            policy: `fifo` or `weighted`.

        Raises:
            ValueError: If the capacity is not positive or the policy is unknown.

        """
        if capacity_per_stream < 1:
            raise ValueError("queue capacity must be positive")
        if policy not in {"fifo", "weighted"}:
            raise ValueError("policy must be fifo or weighted")
        self._capacity = capacity_per_stream
        self._policy = policy
        self._queues: dict[str, deque[Job]] = {}
        self._turns = cycle((True, True, False))

    def put(self, job: Job) -> Job | None:
        """Queue a job, displacing the oldest job of its stream when full.

        Returns:
            The displaced job, if any.

        Raises:
            ValueError: If the job has no stream id.

        """
        if not isinstance(job.stream_id, str) or not job.stream_id:
            raise ValueError("stream_id must be a nonempty string")
        queue = self._queues.setdefault(job.stream_id, deque())
        displaced = queue.popleft() if len(queue) == self._capacity else None
        queue.append(job)
        return displaced

    def take(self, now_ns: int) -> tuple[Job | None, list[Job]]:
        """Drop expired jobs, then take the next job by the policy.

        Args:
            now_ns: The current monotonic time, compared with job deadlines.

        Returns:
            The next job (or `None` if nothing is queued) and the expired jobs.

        """
        expired = []
        for name, queue in tuple(self._queues.items()):
            live = deque()
            for job in queue:
                if job.deadline_ns <= now_ns:
                    expired.append(job)
                else:
                    live.append(job)
            if live:
                self._queues[name] = live
            else:
                del self._queues[name]

        if not self._queues:
            return None, expired
        primary = self._queues.get("primary")
        if self._policy == "fifo" or primary is None or len(self._queues) == 1:
            queue = min(self._queues.values(), key=lambda items: items[0].received_ns)
        elif next(self._turns):
            queue = primary
        else:
            secondary = (items for name, items in self._queues.items() if name != "primary")
            queue = min(secondary, key=lambda items: items[0].received_ns)
        return queue.popleft(), expired

    def discard_pending(self) -> list[Job]:
        """Remove and return every queued job."""
        pending = [job for queue in self._queues.values() for job in queue]
        self._queues.clear()
        return pending


class OrderedResults:
    """In-flight inferences, released in arrival order within each stream."""

    def __init__(self) -> None:
        """Create an empty set of in-flight inferences."""
        self._pending: dict[str, deque[tuple[Job, Future[list[Detection]]]]] = {}
        self._size = 0

    def __len__(self) -> int:
        """Return the number of inferences not yet released."""
        return self._size

    def add(self, job: Job, future: Future[list[Detection]]) -> None:
        """Track the inference of a job."""
        self._pending.setdefault(job.stream_id, deque()).append((job, future))
        self._size += 1

    def ready(self) -> list[tuple[Job, Future[list[Detection]]]]:
        """Release the finished inferences that no earlier one in their stream is waiting for."""
        ready = []
        for stream in tuple(self._pending):
            queue = self._pending[stream]
            while queue and queue[0][1].done():
                job, future = queue.popleft()
                self._size -= 1
                ready.append((job, future))
            if not queue:
                del self._pending[stream]
        return ready
