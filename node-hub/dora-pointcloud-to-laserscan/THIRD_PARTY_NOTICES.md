# Third-Party Open-Source Notices

This repository incorporates ported algorithms and/or depends on the following
third-party open-source software components. All runtime and verification
dependencies use permissive licenses compatible with commercial delivery and
contractual IP transfer (§6.9).

---

## 1. ros-perception/pointcloud_to_laserscan (BSD-3-Clause)

- **Used in**: `node-hub/dora-pointcloud-to-laserscan` (SOW Operator `O-19`)
- **Upstream**: https://github.com/ros-perception/pointcloud_to_laserscan (`humble` branch)
- **Usage mode**: Mathematical algorithm ported to pure Python/NumPy without any ROS runtime dependency (clean-room ROS-free port matching `src/pointcloud_to_laserscan_node.cpp`).
- **License**: BSD-3-Clause

```text
Software License Agreement (BSD License)

Copyright (c) 2010-2012, Willow Garage, Inc.
Copyright (c) 2014, Paul Bovbel
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 * Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.
 * Neither the name of Willow Garage, Inc. nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## 2. Runtime Python Package Dependencies

| Component | Locked Version | License | Upstream Source |
|---|---:|---|---|
| `dora-rs` | `1.1.0` | MIT / Apache-2.0 | https://github.com/dora-rs/dora |
| `dora-rs-cli` | `1.1.0` | MIT / Apache-2.0 | https://github.com/dora-rs/dora |
| `numpy` | `1.26.4` | BSD-3-Clause | https://numpy.org |
| `pyarrow` | `18.1.0` | Apache-2.0 | https://arrow.apache.org/ |
| `PyYAML` | `6.0.2` | MIT | https://pyyaml.org/ |

---

## 3. Development & Offline Verification Dependencies (Not Required at Runtime on 310B1)

| Component | Locked Version | License | Upstream Source |
|---|---:|---|---|
| `pytest` | `8.4.2` | MIT | https://docs.pytest.org/ |
| `ruff` | `0.17.6` | MIT | https://docs.astral.sh/ruff |
