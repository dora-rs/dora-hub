"""Tests for the H.264 video driver and the video input contract."""

from collections import deque

import pytest
from dora_vision_common.contract import VideoResult

from dora_rcdl_detector.video import VideoDriver, decode_chunk


class Decoder:
    """A fake RCDL video pipeline that rejects its first chunk once."""

    def __init__(self):
        """Start with no input, no results and no tail."""
        self.received = []
        self.available = deque()
        self.tail = deque()
        self.frame_index = 0
        self.pts_us = 0
        self.finished = False
        self.flushes = 0

    def submit(self, data, timeout_ms):
        """Accept a chunk, except the very first one."""
        self.received.append(data)
        if len(self.received) == 1:
            self.available.append([])
            return False
        return True

    def try_next(self):
        """Return a ready result without waiting, if any."""
        return self.available.popleft() if self.available else None

    def finish(self):
        """Record an end-of-stream flush."""
        self.flushes += 1
        self.finished = True

    def next(self):
        """Return the next result of the drained tail, if any."""
        self.frame_index += 1
        self.pts_us += 33_333
        return self.tail.popleft() if self.tail else None


def test_retry_preserves_chunk():
    """A chunk the decoder could not accept is resubmitted unchanged."""
    decoder = Decoder()
    driver = VideoDriver(decoder, tuple)
    assert list(driver.feed(b"chunk")) == [VideoResult((), 0, None)]
    assert decoder.received == [b"chunk", b"chunk"]


def test_poll_emits_while_input_is_idle():
    """Results are emitted while no new chunk arrives."""
    decoder = Decoder()
    driver = VideoDriver(decoder, tuple)
    assert list(driver.poll()) == []
    decoder.available.append([])
    assert list(driver.poll()) == [VideoResult((), 0, None)]


def test_eos_flushes_once_and_drains_tail():
    """End of stream flushes the decoder once and drains every remaining result."""
    decoder = Decoder()
    decoder.tail.extend([[], []])
    driver = VideoDriver(decoder, tuple)
    assert list(driver.finish()) == [
        VideoResult((), 1, 33_333), VideoResult((), 2, 66_666),
    ]
    assert list(driver.finish()) == []
    assert decoder.flushes == 1
    with pytest.raises(RuntimeError, match="end"):
        list(driver.feed(b"unexpected"))


def test_fatal_submit_error_is_reported():
    """A decoder failure on submit propagates to the caller."""
    class BrokenDecoder(Decoder):
        def submit(self, data, timeout_ms):
            raise RuntimeError("decoder hardware failed")

    driver = VideoDriver(BrokenDecoder(), tuple)
    with pytest.raises(RuntimeError, match="hardware failed"):
        list(driver.feed(b"chunk"))


def test_video_input_distinguishes_chunk_from_eos():
    """A chunk and an empty `eos=true` input are told apart, and mismatches rejected."""
    import pyarrow as pa

    data = pa.array([b"frame"], type=pa.binary())
    eos = pa.array([b""], type=pa.binary())
    assert decode_chunk(data, {}) == b"frame"
    assert decode_chunk(eos, {"eos": True}) is None
    with pytest.raises(ValueError, match="empty"):
        decode_chunk(eos, {})
    with pytest.raises(ValueError, match="empty"):
        decode_chunk(data, {"eos": True})


def test_video_mode_explicitly_rejects_image_wiring():
    """Wiring the image input in video mode is an error that names MODE."""
    from types import SimpleNamespace

    from dora_rcdl_detector.video import run_video

    events = iter(({"type": "INPUT", "id": "image"}, {"type": "STOP"}))
    node = SimpleNamespace(try_recv=lambda: next(events))
    with pytest.raises(ValueError, match="MODE=video"):
        run_video(node, VideoDriver(Decoder(), tuple))
