"""Keep the compressed video, decoder and hardware frame buffers together."""

from collections.abc import Callable, Iterator
from pathlib import Path
from time import monotonic, sleep

import pyarrow as pa
from dora_vision_common.contract import Detection, VideoResult, encode_boxes

from .backend import _load_rcdl, model_detections


class VideoDriver:
    """Feeds H.264 chunks to an RCDL video pipeline and yields its detections."""

    def __init__(self, pipeline, decode: Callable[[object], list[Detection]]) -> None:
        """Wrap `pipeline`, converting its results with `decode`."""
        self.pipeline = pipeline
        self._decode = decode
        self._closed = False

    def _result(self, detections) -> VideoResult:
        pts = self.pipeline.pts_us
        return VideoResult(self._decode(detections), self.pipeline.frame_index, pts or None)

    def poll(self) -> Iterator[VideoResult]:
        """Yield the results that are ready, without waiting."""
        while (detections := self.pipeline.try_next()) is not None:
            yield self._result(detections)

    def feed(self, chunk: bytes) -> Iterator[VideoResult]:
        """Submit a chunk, yielding results while the decoder is busy.

        Raises:
            RuntimeError: After end of stream, or if the decoder has ended.
            TimeoutError: If the decoder does not accept the chunk in 5 s.

        """
        if self._closed:
            raise RuntimeError("received a video chunk after end of stream")
        deadline = monotonic() + 5
        while not self.pipeline.submit(chunk, timeout_ms=20):
            if self.pipeline.finished:
                raise RuntimeError("video decoder ended before accepting its input")
            yield from self.poll()
            if monotonic() >= deadline:
                raise TimeoutError("video decoder could not accept a chunk in 5 seconds")
        yield from self.poll()

    def finish(self) -> Iterator[VideoResult]:
        """End the stream once and yield the remaining results."""
        if self._closed:
            return
        self._closed = True
        self.pipeline.finish()
        while (detections := self.pipeline.next()) is not None:
            yield self._result(detections)


def decode_chunk(value: pa.Array, metadata) -> bytes | None:
    """Return the H.264 chunk of a `video` input, or `None` for end of stream.

    Raises:
        ValueError: If the input is not a single non-null Binary value, or the
            chunk and `eos` metadata disagree.

    """
    if not isinstance(value, pa.BinaryArray) or len(value) != 1 or value.null_count:
        raise ValueError("video input must be a one-element non-null Arrow Binary array")
    content = value[0].as_py()
    if metadata.get("eos") is True:
        if content:
            raise ValueError("video EOS requires an empty chunk")
        return None
    if not content:
        raise ValueError("an empty video chunk requires eos=true")
    return content


def create_video_driver(
    model: Path, workers: int, confidence: float, dma_heap: str,
) -> VideoDriver:
    """Create an H.264 video detection pipeline for `model`."""
    runtime = _load_rcdl()
    engine = runtime.Engine(str(model))
    pipeline = engine.video_detector(
        codec="h264", workers=workers, backend="rga", model_input="rgb888",
        conf_thresh=confidence, pool_heap=dma_heap,
    )
    return VideoDriver(pipeline, lambda detections: model_detections(runtime, detections))


def run_video(node, driver: VideoDriver) -> None:
    """Detect objects in `video` chunks until end of stream or the node stops.

    Raises:
        ValueError: If the `image` input is wired in video mode.

    """
    started = None

    def send(result: VideoResult):
        metadata = {"frame_index": result.frame_index, "width": driver.pipeline.width,
                    "height": driver.pipeline.height}
        if result.pts_us is not None:
            metadata["pts_us"] = result.pts_us
        payload, output_metadata = encode_boxes(result.detections, metadata)
        node.send_output("bbox", payload, output_metadata)

    while True:
        for result in driver.poll():
            send(result)
        event = node.try_recv()
        if event is None:
            sleep(.002)
            continue
        kind = event["type"]
        if kind == "STOP":
            return
        if kind == "ERROR":
            raise RuntimeError(event["error"])
        if kind in {"INPUT", "INPUT_CLOSED"} and event["id"] == "image":
            raise ValueError("MODE=video requires the video port. Set MODE=image to use images.")
        if kind == "INPUT_CLOSED" and event["id"] == "video":
            break
        if kind == "INPUT" and event["id"] == "video":
            chunk = decode_chunk(event["value"], event["metadata"])
            if chunk is None:
                break
            if started is None:
                started = monotonic()
            for result in driver.feed(chunk):
                send(result)

    for result in driver.finish():
        send(result)
    pipeline = driver.pipeline
    if started is not None:
        count = pipeline.frames_decoded
        elapsed = monotonic() - started
        print(
            f"RCDL_VIDEO frames={count} fps={count / elapsed:.1f} "
            f"workers={pipeline.workers} external_buffers={pipeline.using_external_buffers} "
            f"profile_ms_per_frame={pipeline.profile}",
            flush=True,
        )
