import numpy as np
import pyarrow as pa
import pytest
import torch


def test_import_main():
    from dora_cotracker.main import main

    # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
    with pytest.raises(RuntimeError):
        main()


class FakeNode(list):
    """A list of events, iterated by run() in place of a dora node."""

    def send_output(self, *_):
        pass


class FakeModel(torch.nn.Module):
    """Record the frame each query points to when tracking starts."""

    def forward(self, video_chunk, queries, is_first_step, **_):
        # Like CoTracker, the first step only stores the queries.
        if is_first_step:
            self.query_times = queries[0, :, 0].long()
            self.queried_frames = None
            return None, None
        if self.queried_frames is None:
            pixels = video_chunk[0, self.query_times, 0, 0, 0] * 255
            self.queried_frames = pixels.round().int().tolist()
        tracks = torch.zeros(1, video_chunk.shape[1], len(self.query_times), 2)
        return tracks, tracks[..., 0]


def input_event(event_id, value):
    return {"type": "INPUT", "id": event_id, "value": value, "metadata": {}}


def labelled_boxes(boxes, labels):
    """Build the message sent by dora-yolo."""
    return pa.array(
        [
            {
                "bbox": np.array(boxes, dtype=np.float32),
                "conf": np.full(len(labels), 0.9, dtype=np.float32),
                "labels": labels,
            }
        ]
    )


@pytest.fixture
def run_events(monkeypatch):
    """Run the node on events, without the model, and return its input points."""
    from dora_cotracker import main

    def run(*events):
        monkeypatch.setattr(main, "Node", lambda: FakeNode(events))
        monkeypatch.setattr(torch.hub, "load", lambda *_: torch.nn.Identity())
        tracker = main.VideoTrackingNode()
        tracker.run()
        return tracker.input_points

    return run


def test_labelled_boxes_match_plain_boxes(run_events):
    boxes = [0.0, 0.0, 100.0, 100.0, 200.0, 100.0, 300.0, 200.0]
    plain = run_events(input_event("boxes2d", pa.array(boxes)))
    labelled = run_events(
        input_event("boxes2d", labelled_boxes(boxes, ["person", "cup"]))
    )

    assert len(plain) == 6
    assert labelled == plain


def test_points_accepted_after_empty_points(run_events):
    points = run_events(
        input_event("points", pa.array([], type=pa.float32())),
        input_event("points", pa.array([10.0, 20.0])),
    )

    assert points == [[10.0, 20.0]]


def test_boxes_accepted_after_no_detection(run_events):
    points = run_events(
        input_event("boxes2d", labelled_boxes([], [])),
        input_event("boxes2d", labelled_boxes([0.0, 0.0, 100.0, 100.0], ["person"])),
    )

    assert points == [[50, 40], [50, 50], [50, 60]]


@pytest.mark.parametrize(
    ("event_id", "value"),
    [
        ("points", pa.array([1.0, 2.0])),
        ("boxes2d", pa.array([0.0, 0.0, 4.0, 4.0])),
    ],
)
def test_points_are_queried_on_the_frame_they_came_from(monkeypatch, event_id, value):
    from dora_cotracker import main

    # Every pixel of a frame holds the frame number.
    events = [
        {
            "type": "INPUT",
            "id": "image",
            "value": pa.array(np.full(4 * 4 * 3, i, dtype=np.uint8)),
            "metadata": {"width": 4, "height": 4},
        }
        for i in range(23)
    ]
    events.insert(21, input_event(event_id, value))  # right after frame 20

    model = FakeModel()
    monkeypatch.setattr(main, "Node", lambda: FakeNode(events))
    monkeypatch.setattr(torch.hub, "load", lambda *_: model)
    main.VideoTrackingNode().run()

    assert set(model.queried_frames) == {20}
