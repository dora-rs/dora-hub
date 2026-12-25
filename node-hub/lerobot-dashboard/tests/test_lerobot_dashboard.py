"""Test dashboard rendering and recording controls without a physical display."""

import sys

import pyarrow as pa
import pygame
import pytest

import lerobot_dashboard.main as dashboard


@pytest.fixture
def headless_display(monkeypatch):
    """Use SDL's dummy drivers and clean up Pygame after each test."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("WINDOW_WIDTH", "32")
    monkeypatch.setenv("WINDOW_HEIGHT", "24")
    monkeypatch.setattr(sys, "argv", ["lerobot-dashboard"])
    yield
    pygame.quit()


def image_event(input_id, bgr):
    """Construct a small BGR image in the dashboard's documented Arrow format."""
    image_type = pa.struct([
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("channels", pa.int32()),
        ("data", pa.list_(pa.uint8())),
    ])
    value = pa.array([
        {"width": 2, "height": 2, "channels": 3, "data": bgr * 4},
    ], type=image_type)
    return {"type": "INPUT", "id": input_id, "value": value, "metadata": {}}


class DashboardNode:
    """Provide input events and capture Arrow output without a running daemon."""

    def __init__(self, events):
        """Store a finite input event sequence and initialize the output log."""
        self.events = events
        self.outputs = []

    def __iter__(self):
        """Iterate over input events, including queued Pygame keyboard events."""
        return iter(self.events)

    def send_output(self, output_id, value, metadata=None):
        """Record output IDs, values and metadata."""
        self.outputs.append((output_id, value, metadata))


def test_recording_controls(monkeypatch, headless_display):
    """Render both images and verify recording, failure and quit sequences."""
    def events():
        yield image_event("image_left", [0, 0, 255])
        yield image_event("image_right", [255, 0, 0])
        for frame, key in enumerate([
            pygame.K_SPACE, pygame.K_RETURN, pygame.K_SPACE, pygame.K_SPACE, pygame.K_RETURN,
        ]):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            yield {"type": "INPUT", "id": "tick", "metadata": {"frame": frame}}
            screen = pygame.display.get_surface()
            assert tuple(screen.get_at((0, 0)))[:3] == (255, 0, 0)
            assert tuple(screen.get_at((16, 0)))[:3] == (0, 0, 255)
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        yield {"type": "INPUT", "id": "tick", "metadata": {"frame": 5}}

    node = DashboardNode(events())
    monkeypatch.setattr(dashboard, "Node", lambda: node)
    dashboard.main()

    actual = [(name, value.to_pylist(), metadata) for name, value, metadata in node.outputs]
    assert actual == [
        ("tick", [], {"frame": 0}),
        ("episode", [1], {"frame": 0}),
        ("tick", [], {"frame": 1}),
        ("failed", [1], {"frame": 1}),
        ("episode", [-1], {"frame": 1}),
        ("tick", [], {"frame": 2}),
        ("episode", [2], {"frame": 2}),
        ("tick", [], {"frame": 3}),
        ("episode", [-1], {"frame": 3}),
        ("tick", [], {"frame": 4}),
        ("failed", [2], {"frame": 4}),
        ("tick", [], {"frame": 5}),
        ("end", [], None),
    ]


def test_stop_emits_end(monkeypatch, headless_display):
    """A Dora STOP exits the dashboard and emits the end signal."""
    node = DashboardNode([{"type": "STOP"}])
    monkeypatch.setattr(dashboard, "Node", lambda: node)
    dashboard.main()
    assert len(node.outputs) == 1
    name, value, metadata = node.outputs[0]
    assert name == "end"
    assert value.to_pylist() == []
    assert metadata is None
