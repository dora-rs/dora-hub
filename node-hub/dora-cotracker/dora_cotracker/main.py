import os
from collections import deque

import cv2
import numpy as np
import pyarrow as pa
import torch
from dora import Node

INTERACTIVE_MODE = os.getenv("INTERACTIVE_MODE", "false").lower() == "true"


class VideoTrackingNode:
    def __init__(self):
        self.node = Node()
        # Initialize CoTracker
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
        self.model = self.model.to(self.device)
        self.model.eval()
        self.model.step = 8
        self.buffer_size = self.model.step * 2
        self.window_frames = deque(maxlen=self.buffer_size)
        self.is_first_step = True
        self.accept_new_points = True
        self.frame_count = 0
        self.clicked_points = []
        self.clicked_frames = []  # frame_count when each point was clicked
        self.input_points = []
        self.input_frame = 0  # frame_count when input_points arrived
        self.input_masks = []

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_points.append([x, y])
            self.clicked_frames.append(self.frame_count)
            self.is_first_step = True
            # print(f"Clicked point added at: ({x}, {y})")

    def process_tracking(self, frame):
        """Process frame for tracking"""
        if len(self.window_frames) == self.buffer_size:
            all_points = self.input_points + self.clicked_points

            if not all_points:
                return None, None
            video_chunk = torch.tensor(
                np.stack(list(self.window_frames)), device=self.device
            ).float()
            video_chunk = video_chunk / 255.0
            # Reshape to [B,T,C,H,W]
            video_chunk = video_chunk.permute(0, 3, 1, 2)[None]
            query_points = torch.tensor(all_points, device=self.device).float()
            # Query each point on the frame it came from. The first step only stores
            # the queries, so they refer to the next window, which starts one frame later.
            window_start = self.frame_count - self.buffer_size + 2
            point_frames = [self.input_frame] * len(self.input_points)
            point_frames += self.clicked_frames
            query_times = torch.tensor(
                [[max(0, frame - window_start)] for frame in point_frames],
                device=self.device,
            ).float()
            queries = torch.cat([query_times, query_points], dim=1).unsqueeze(0)
            # Track points
            pred_tracks, pred_visibility = self.model(
                video_chunk,
                queries=queries,
                is_first_step=self.is_first_step,
                grid_size=0,
                add_support_grid=False,
            )
            self.is_first_step = False

            if pred_tracks is not None and pred_visibility is not None:
                self.accept_new_points = True
                tracks = pred_tracks[0, -1].cpu().numpy()
                visibility = pred_visibility[0, -1].cpu().numpy()
                visible_tracks = []
                for pt, vis in zip(tracks, visibility):
                    if vis > 0.5:
                        visible_tracks.append([int(pt[0]), int(pt[1])])
                visible_tracks = np.array(visible_tracks, dtype=np.float32)

                frame_viz = frame.copy()
                num_input_stream = len(self.input_points)
                # Draw input points in red
                for i, (pt, vis) in enumerate(
                    zip(tracks[:num_input_stream], visibility[:num_input_stream])
                ):
                    if vis > 0.5:
                        x, y = int(pt[0]), int(pt[1])
                        cv2.circle(
                            frame_viz, (x, y), radius=3, color=(0, 255, 0), thickness=-1
                        )
                        cv2.putText(
                            frame_viz,
                            f"I{i}",
                            (x + 5, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1,
                        )

                # Draw clicked points in red
                for i, (pt, vis) in enumerate(
                    zip(tracks[num_input_stream:], visibility[num_input_stream:])
                ):
                    if vis > 0.5:
                        x, y = int(pt[0]), int(pt[1])
                        cv2.circle(
                            frame_viz, (x, y), radius=3, color=(0, 0, 255), thickness=-1
                        )
                        cv2.putText(
                            frame_viz,
                            f"C{i}",
                            (x + 5, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 255),
                            1,
                        )

                # Send tracked points
                if len(visible_tracks) > 0:
                    self.node.send_output(
                        "points",
                        pa.array(visible_tracks.ravel()),
                        {
                            "num_points": len(visible_tracks),
                            "dtype": "float32",
                            "shape": (len(visible_tracks), 2),
                            "width": frame.shape[1],
                            "height": frame.shape[0],
                        },
                    )

                return frame, frame_viz

        return None, None

    def run(self):
        """Main run loop"""
        if INTERACTIVE_MODE:
            cv2.namedWindow("Interactive Feed to track point", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("Interactive Feed to track point", self.mouse_callback)

        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "image":
                    metadata = event["metadata"]
                    frame = (
                        event["value"]
                        .to_numpy()
                        .reshape((metadata["height"], metadata["width"], 3))
                    )
                    # Add frame to tracking window
                    self.window_frames.append(frame)
                    self.frame_count += 1
                    original_frame, tracked_frame = self.process_tracking(frame)
                    if original_frame is not None and tracked_frame is not None:
                        self.node.send_output(
                            "tracked_image", pa.array(tracked_frame.ravel()), metadata
                        )

                    if INTERACTIVE_MODE:
                        display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        cv2.imshow("Interactive Feed to track point", display_frame)
                        cv2.waitKey(1)

                elif event["id"] == "points":
                    if not self.accept_new_points:
                        continue
                    # Handle points from input_stream node
                    metadata = event["metadata"]
                    points_array = event["value"].to_numpy()
                    self.input_points = points_array.reshape((-1, 2)).tolist()
                    self.input_frame = self.frame_count
                    # Without points nothing is tracked, so nothing would ever set this back to True.
                    self.accept_new_points = not self.input_points
                    self.is_first_step = True
                elif event["id"] == "boxes2d":
                    if not self.accept_new_points:
                        continue
                    if len(event["value"]) == 0:
                        self.input_points = []
                        self.is_first_step = True
                        continue

                    # Handle points from input_stream node
                    metadata = event["metadata"]
                    if isinstance(event["value"], pa.StructArray):
                        boxes2d = (
                            event["value"][0]
                            .get("bbox")
                            .values.to_numpy()
                            .reshape((-1, 4))
                        )
                    else:
                        boxes2d = event["value"].to_numpy().reshape((-1, 4))

                    self.input_points = [
                        [
                            int(x_min + (x_max - x_min) * 2 / 4),
                            int(y_min + (y_max - y_min) * i / 10),
                        ]
                        for i in range(4, 7)
                        for x_min, y_min, x_max, y_max in boxes2d
                    ]
                    self.input_frame = self.frame_count

                    self.is_first_step = True
                    # Without points nothing is tracked, so nothing would ever set this back to True.
                    self.accept_new_points = not self.input_points


def main():
    tracker = VideoTrackingNode()
    tracker.run()


if __name__ == "__main__":
    main()
