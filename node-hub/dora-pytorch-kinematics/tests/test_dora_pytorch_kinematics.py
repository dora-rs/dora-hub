"""Test module for dora_pytorch_kinematics package."""

import numpy as np
import pyarrow as pa
import pytest

AXES = ["0 0 1", "0 1 0", "0 1 0", "0 0 1", "0 1 0", "0 0 1"]


def test_import_main():
    """Test importing and running the main function."""
    from dora_pytorch_kinematics.main import main

    # Check that everything is working, and catch Dora RuntimeError
    # as we're not running in a Dora dataflow.
    with pytest.raises(RuntimeError):
        main()


class FakeNode(list):
    """A list of events, iterated by main() in place of a Dora node."""

    def __init__(self, events):
        """Keep the events to replay and an empty list of outputs."""
        super().__init__(events)
        self.outputs = []

    def send_output(self, output_id, data, metadata):
        """Record an output instead of sending it."""
        self.outputs.append((output_id, data.to_numpy(), metadata["encoding"]))


def pose_event(encoding, value):
    """Build a `pose` input event."""
    return {
        "type": "INPUT",
        "id": "pose",
        "value": pa.array(value, type=pa.float32()),
        "metadata": {"encoding": encoding},
    }


@pytest.fixture
def run_events(monkeypatch, tmp_path):
    """Run the node on events, with a 6-joint arm, and return its outputs."""
    from dora_pytorch_kinematics import main

    links = "".join(f'<link name="l{i}"/>' for i in range(len(AXES) + 1))
    joints = "".join(
        f'<joint name="j{i}" type="revolute">'
        f'<parent link="l{i}"/><child link="l{i + 1}"/>'
        f'<origin xyz="0 0 0.2"/><axis xyz="{axis}"/>'
        '<limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
        for i, axis in enumerate(AXES)
    )
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(f'<robot name="arm">{links}{joints}</robot>')
    monkeypatch.setenv("URDF_PATH", str(urdf))
    monkeypatch.setenv("END_EFFECTOR_LINK", f"l{len(AXES)}")

    def run(*events):
        node = FakeNode(events)
        monkeypatch.setattr(main, "Node", lambda: node)
        main.main()
        return node.outputs

    return run


@pytest.mark.parametrize(
    ("encoding", "rotation"),
    [("xyzquat", [1.0, 0.0, 0.0, 0.0]), ("xyzrpy", [0.0, 0.0, 0.0])],
)
def test_unreachable_pose_is_skipped(run_events, encoding, rotation):
    """A pose out of reach gives no output, and the next one is still solved."""
    joints = [0.1, 0.4, 0.5, 0.2, 0.3, 0.1]
    # The arm is 1.2 m long.
    unreachable = pose_event(encoding, [5.0, 5.0, 5.0, *rotation])
    reachable = pose_event(encoding, [0.1, 0.0, 1.0, *rotation])

    outputs = run_events(pose_event("jointstate", joints), unreachable, reachable)

    assert [(output_id, enc) for output_id, _, enc in outputs] == [
        ("pose", "xyzrpy"),
        ("pose", "jointstate"),
    ]
    solution = outputs[1][1]
    ((_, pose, _),) = run_events(pose_event("jointstate", solution))
    np.testing.assert_allclose(pose[:3], [0.1, 0.0, 1.0], atol=0.01)
