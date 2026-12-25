"""Send a pair of synthetic camera images and a refresh event."""

import pyarrow as pa
from dora import Node

node = Node()
image_type = pa.struct([
    ("width", pa.int32()),
    ("height", pa.int32()),
    ("channels", pa.int32()),
    ("data", pa.list_(pa.uint8())),
])
for output_id, bgr in [("image_left", [0, 0, 255]), ("image_right", [255, 0, 0])]:
    node.send_output(
        output_id,
        pa.array([{"width": 2, "height": 2, "channels": 3, "data": bgr * 4}], type=image_type),
    )
node.send_output("tick", pa.array([]), {"frame": 1})
