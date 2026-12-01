# dora-rcdl-detector

Run YOLOv8n on the RK3588 NPU. The `image` input accepts contiguous RGB8 or BGR8 pixels as an Arrow UInt8 array. The `bbox` output uses the Dora YOLO bounding-box payload and original image pixel coordinates.

Install the board runtime and RCDL into the Python 3.11 environment that runs Dora. Check the RKNPU render device, `/dev/rga`, `/dev/mpp_service`, and the available DMA heaps under the actual service account. [RCDL board setup](https://github.com/ruisv/rcdl/blob/main/docs/INSTALL.md)

Install the node and its shared library from a dora-hub checkout (plain pip does not read `[tool.uv.sources]`, so `dora-vision-common` is listed explicitly):

```sh
pip install ./node-hub/dora-vision-common ./node-hub/dora-rcdl-detector
```

The replay dataflows below (`examples/replay/…`) and their fixtures live in [bobdingAI/dora-vision-backends](https://github.com/bobdingAI/dora-vision-backends/tree/e242e4babbaf5d21a9dc70cd363641825f40490f), where this node was developed. From a checkout of that repository, with the board environment activated:

```sh
export MODEL=/absolute/path/yolov8n_rk3588.rknn
export RCDL_BUS_IMAGE=/absolute/path/bus.jpg
dora run examples/replay/rcdl-images.yml
```

The image replay producer uses OpenCV. Set `PREPROCESSOR=cpu` to isolate NPU inference from RGA on a host image, or `PREPROCESSOR=rga` to require RGA.

## Two-stream scheduling

The image port preserves camera `stream_id` values. In weighted mode the ID `primary` receives the higher priority and the other streams share the remaining turns in arrival order. The weighted scheduler offers two primary turns and one secondary turn while both queues have eligible work. `QUEUE_PER_STREAM` bounds each pending queue, and `DEADLINE_MS` bounds admission age using a local monotonic capture timestamp when supplied. Per-stream results retain their order. The node drops expired or displaced frames before inference.

With the same model and image environment as the replay, run the following on the board. The consumer reports actual per-stream throughput and latency under the selected load.

```sh
FRAMES_PER_SECOND=35 PREPROCESSOR=cpu WORKERS=3 CPU_LOAD_PROCESSES=1 SCHEDULER=fifo dora run examples/replay/rcdl-load.yml
FRAMES_PER_SECOND=35 PREPROCESSOR=cpu WORKERS=3 CPU_LOAD_PROCESSES=1 SCHEDULER=weighted dora run examples/replay/rcdl-load.yml
```

## H.264 replay

Video mode accepts ordered chunks of one H.264 elementary stream as single-element Arrow Binary arrays. An empty chunk with `eos=true` flushes the decoder. The node reports decoder frame order and media PTS when available. For timed capture-to-detection measurements, use the raw-image load replay.

```sh
ffmpeg -hide_banner -loglevel error -loop 1 -i "$RCDL_BUS_IMAGE" \
  -vf 'pad=832:1088:0:0' -t 8 -r 30 -pix_fmt yuv420p \
  -c:v libx264 -threads 2 -preset ultrafast -tune zerolatency -f h264 /tmp/rcdl-bus.h264
export RCDL_H264=/tmp/rcdl-bus.h264
WORKERS=1 dora run examples/replay/rcdl-video.yml
WORKERS=3 dora run examples/replay/rcdl-video.yml
```

The standard setup uses read/write access to `/dev/dma_heap/system` for both video decode and RGA letterbox padding. A board with access to `system-dma32` only can use `DMA_HEAP=system-dma32` with an RCDL build that also supports allocating padding on that heap. The board-test patch in [tests/hardware/patches](../../tests/hardware/patches) applies to RCDL commit `7eff0a822e30dfc8aa440e4303f0820e1db46abc` and adds that allocation fallback. Build the patched source as a wheel on the board with the installed SDK and media libraries. For example, from this repository:

```sh
repo_dir=$(pwd)
rcdl_source=/path/to/clean/rcdl-7eff0a8
git -C "$rcdl_source" apply "$repo_dir/tests/hardware/patches/rcdl-7eff0a8-padding-heap.patch"
python -m pip wheel --no-deps --wheel-dir /tmp/rcdl-wheels \
  --config-settings=cmake.define.RKNN_ROOT=/path/to/rknn-sdk \
  --config-settings=cmake.define.CMAKE_PREFIX_PATH=/path/to/rockchip-media "$rcdl_source"
python -m pip install /tmp/rcdl-wheels/rcdl-0.2.1-*.whl
export DMA_HEAP=system-dma32
```

Run both RCDL video parity tests as the Dora service user. [RK3588 results](https://github.com/bobdingAI/dora-vision-backends/blob/e242e4babbaf5d21a9dc70cd363641825f40490f/docs/results/rk3588.md)

## Hub and viewer

The node is published in the Hub catalog as `dora-rs/dora-rcdl-detector`. To test an unlisted commit, use a temporary local Hub index as described in the [Dora Hub publishing guide](https://dora-rs.ai/dora/hub/publishing). With the board environment active and the fixture paths exported, build and run the pinned graph:

```sh
dora validate --node-manifest node-hub/dora-rcdl-detector/dora-node.yml
dora build examples/replay/rcdl-hub.yml --local --write-lockfile
dora run examples/replay/rcdl-hub.yml --locked
```

Install `opencv-plot==0.5.0` and a GUI-enabled OpenCV build in the Dora environment to use `examples/replay/rcdl-view.yml`. The example overlays the detector boxes and class labels on the input image.
