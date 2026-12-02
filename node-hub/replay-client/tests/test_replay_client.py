"""Exercise recorded episodes through the replay client's public entry points."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from replay_client import main as replay


class RecordingNode:
    """Capture outputs while supplying a finite sequence of input events."""

    def __init__(self, events=()):
        """Store the input events and initialize the output log."""
        self.events = events
        self.outputs = []

    def __iter__(self):
        """Yield the supplied events in order."""
        return iter(self.events)

    def send_output(self, output_id, value, metadata=None):
        """Capture the Arrow value and metadata sent by the client."""
        self.outputs.append((output_id, value, metadata))


@pytest.fixture
def episode_path(tmp_path):
    """Write interleaved episodes so filtering and frame order are exercised."""
    pd.DataFrame(
        {
            "episode_index": [1, 2, 1],
            "action": [[1.25, -2.5], [99.0, 99.0], [3.5, 4.75]],
            "joints": [["shoulder", "elbow"]] * 3,
        },
    ).to_parquet(tmp_path / "dataset.parquet")
    return tmp_path


def make_client(monkeypatch, episode_path, node, episode_id=1):
    """Use the real Parquet reader with an in-memory transport."""
    monkeypatch.setattr(replay, "Node", lambda: node)
    return replay.Client(
        {"episode_path": str(episode_path), "episode_id": episode_id},
    )


def test_replays_only_selected_episode_in_order(monkeypatch, episode_path):
    """Preserve joint names, float32 values and per-tick metadata until EOF."""
    metadata = [{"frame": i} for i in range(3)]
    node = RecordingNode(
        [
            {"type": "INPUT", "id": "pull_position", "metadata": value}
            for value in metadata
        ],
    )
    client = make_client(monkeypatch, episode_path, node)
    client.run()

    assert [output[0] for output in node.outputs] == ["position", "position", "end"]
    for (_, position, actual_metadata), expected, expected_metadata in zip(
        node.outputs[:2], [[1.25, -2.5], [3.5, 4.75]], metadata[:2], strict=True,
    ):
        assert position.field("joints").to_pylist() == ["shoulder", "elbow"]
        assert position.field("values").type == pa.float32()
        np.testing.assert_array_equal(position.field("values").to_numpy(), expected)
        assert actual_metadata is expected_metadata
    assert len(node.outputs[-1][1]) == 0


def test_empty_episode_emits_end(monkeypatch, episode_path):
    """A missing episode finishes without emitting another episode's frames."""
    node = RecordingNode(
        [{"type": "INPUT", "id": "pull_position", "metadata": {}}],
    )
    make_client(monkeypatch, episode_path, node, episode_id=99).run()
    assert [output[0] for output in node.outputs] == ["end"]


def test_external_end_stops_replay(monkeypatch, episode_path):
    """Stop before consuming later ticks and emit exactly one end signal."""
    node = RecordingNode(
        [
            {"type": "INPUT", "id": "end"},
            {"type": "INPUT", "id": "pull_position", "metadata": {}},
        ],
    )
    make_client(monkeypatch, episode_path, node).run()
    assert [output[0] for output in node.outputs] == ["end"]


def test_dataflow_error_propagates(monkeypatch, episode_path):
    """Do not report a successful replay when the dataflow fails."""
    node = RecordingNode([{"type": "ERROR", "error": "source failed"}])
    client = make_client(monkeypatch, episode_path, node)
    with pytest.raises(ValueError, match="source failed"):
        client.run()
    assert node.outputs == []
