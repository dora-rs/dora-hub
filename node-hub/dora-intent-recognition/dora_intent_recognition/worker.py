"""Process intent events in order on a worker thread."""

import logging
import threading
from collections import deque


class IntentWorkerThread:
    """Run an intent processor on an ordered background worker."""

    def __init__(self, processor_factory, emit_fn, queue_size=64):
        """Initialize the processor configuration and state."""
        if type(queue_size) is not int or queue_size <= 0:
            raise ValueError("queue_size must be a positive integer")
        self.processor_factory = processor_factory
        self.emit_fn = emit_fn
        self.queue_size = queue_size
        self.condition = threading.Condition()
        self.ready_event = threading.Event()
        self.items = deque()
        self.stopping = False
        self._stop_requested = False
        self.drain = True
        self.error = None
        self.runtime_error = None
        self.emit_error_count = 0
        self.last_emit_error = None
        self.thread = threading.Thread(target=self.run, name="intent-worker")

    def start(self):
        """Start the worker and wait for processor initialization."""
        self.thread.start()
        self.ready_event.wait()
        if self.error:
            self.thread.join()
            raise self.error

    def submit(self, item):
        """Queue an event, waiting for available worker capacity."""
        with self.condition:
            while len(self.items) >= self.queue_size and not self.stopping:
                self.condition.wait()
            if self.stopping:
                if not self._stop_requested:
                    raise self.runtime_error or RuntimeError("Worker thread exited unexpectedly")
                return
            self.items.append(item)
            self.condition.notify_all()

    def run(self):
        """Process queued keypoints and model switches in arrival order."""
        try:
            processor = self.processor_factory()
        except BaseException as error:
            with self.condition:
                self.error = self.runtime_error = error
                self.stopping = True
                self.condition.notify_all()
            return
        finally:
            self.ready_event.set()
        try:
            while True:
                with self.condition:
                    while not self.items and not self.stopping:
                        self.condition.wait()
                    if self.stopping and (not self.drain or not self.items):
                        return
                    item = self.items.popleft()
                    self.condition.notify_all()
                try:
                    kind, value, *metadata = item
                    if kind != "keypoints":
                        try:
                            processor.process_model_switch(value)
                        except Exception as error:
                            logging.getLogger(__name__).warning(
                                "Invalid model_switch request: %s", error
                            )
                        continue
                    output, metadata = processor.process_keypoints_event(value, metadata[0])
                except Exception as error:
                    self.runtime_error = error
                    logging.getLogger(__name__).exception("Intent worker processing failed")
                    continue
                try:
                    self.emit_fn(output, metadata)
                except Exception as error:
                    self.emit_error_count += 1
                    self.last_emit_error = self.runtime_error = error
                    logging.getLogger(__name__).exception("Intent worker publish failed")
                    continue
        except BaseException as error:
            self.runtime_error = error
            logging.getLogger(__name__).exception("Intent worker failed")
        finally:
            try:
                if hasattr(processor, "close"):
                    processor.close()
            finally:
                with self.condition:
                    self.stopping = True
                    self.condition.notify_all()

    def stop(self, drain=True):
        """Stop the worker and optionally drain queued events."""
        with self.condition:
            self._stop_requested = True
            self.stopping = True
            self.drain = drain
            if not drain:
                self.items.clear()
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join()
