#!/bin/bash
set -euo

# Check if we are running in a GitHub Actions environment
CI=${GITHUB_ACTIONS:-false}

# CI skip is declared per-node, next to the node, rather than in lists here:
#   node-hub/<node>/.ci-skip    -> the node can't be built/tested on CI at all
#   node-hub/<node>/.skip-test  -> build/install the node but skip its pytest
# (a short reason belongs in each marker file).

# Get current working directory
dir=$(pwd)

# Get the base name of the directory (without the path)
base_dir=$(basename "$dir")

export GIT_LFS_SKIP_SMUDGE=1 
# Large node list requiring space cleanup
large_node=("dora-phi4", "dora-qwen2-5-vl")

export PYTEST_ADDOPTS="-x"

# Check if the current directory is in the large node list and if we're in the CI environment
if [[ " ${large_node[@]} " =~ " ${base_dir} " ]] && [[ "$CI" == "true" ]]; then
    echo "Running cleanup for $base_dir..."
    sudo rm -rf /opt/hostedtoolcache/CodeQL || :
    # 1.4GB
    sudo rm -rf /opt/hostedtoolcache/go || :
    # 489MB
    sudo rm -rf /opt/hostedtoolcache/PyPy || :
    # 376MB
    sudo rm -rf /opt/hostedtoolcache/node || :
    sudo rm -rf /usr/local/lib/android/ 
    sudo rm -rf /usr/share/dotnet/
    sudo rm -rf /opt/ghc/
fi

# Check if the directory name is in the ignored list
if [[ -f ".ci-skip" ]]; then
    echo "Skipping $base_dir (.ci-skip present) as we cannot test it on the CI..."
else
    # IF job is mixed rust-python job and is on linux 
    if [[ -f "Cargo.toml" && -f "pyproject.toml" &&  "$(uname)" = "Linux" ]]; then
        echo "Running build and tests for Rust project in $dir..."

        cargo check
        cargo clippy
        cargo build
        cargo test

        pip install "maturin[zig, patchelf]"
        # Build dav1d from source and link it statically into the wheel. The
        # runner's libdav1d needs GLIBC 2.32/2.34, newer than manylinux_2_28
        # allows. These variables only affect crates that use system-deps for
        # dav1d (dav1d-sys).
        export SYSTEM_DEPS_DAV1D_BUILD_INTERNAL=always
        export SYSTEM_DEPS_DAV1D_LINK=static
        maturin build --release --compatibility manylinux_2_28 --zig -o dist
        # If GITHUB_EVENT_NAME is release or workflow_dispatch, publish the wheel on multiple platforms
        if [ "$GITHUB_EVENT_NAME" == "release" ] || [ "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]; then
            # Free up ubuntu space
            sudo apt-get clean
            sudo rm -rf /usr/local/lib/android/
            sudo rm -rf /usr/share/dotnet/
            sudo rm -rf /opt/ghc/

            # dav1d is built from source and linked statically for the
            # cross-compilation targets too (see the variables set above).

            # aarch64-unknown-linux-gnu
            rustup target add aarch64-unknown-linux-gnu
            maturin build --release --target aarch64-unknown-linux-gnu --zig --compatibility manylinux_2_28 -o dist

            # armv7-unknown-linux-musleabihf
            rustup target add armv7-unknown-linux-musleabihf
            maturin build --release --target armv7-unknown-linux-musleabihf --zig -o dist

            # x86_64-pc-windows-gnu
            rustup target add x86_64-pc-windows-gnu
            maturin build --release --target x86_64-pc-windows-gnu -o dist

            # Publish all wheels at once
            uv publish dist/*.whl --check-url https://pypi.org/simple
        fi

    elif [[ -f "Cargo.toml" && -f "pyproject.toml" &&  "$(uname)" = "Darwin" ]]; then
        pip install "maturin[zig, patchelf]"
        # aarch64-apple-darwin
        maturin build --release -o dist
        # If GITHUB_EVENT_NAME is release or workflow_dispatch, publish the wheel
        if [ "$GITHUB_EVENT_NAME" == "release" ] || [ "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]; then
            uv publish dist/*.whl --check-url https://pypi.org/simple
        fi

    elif [[ "$(uname)" = "Linux" ]] || [[ "$CI" == "false" ]]; then
        if [ -f "$dir/Cargo.toml" ]; then
            echo "Running build and tests for Rust project in $dir..."
            cargo check
            cargo clippy
            cargo build
            cargo test

            if [ "$GITHUB_EVENT_NAME" == "release" ] || [ "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]; then
                manifest="$(pwd -P)/Cargo.toml"
                metadata=$(cargo metadata --no-deps --format-version 1)
                publish=$(jq -ser --arg manifest "$manifest" '
                    if length != 1 then error("expected one Cargo metadata document") else .[0] end
                    | [.packages[] | select(.manifest_path == $manifest)]
                    | if length != 1 then error("expected one package for " + $manifest)
                      elif (.[0] | has("publish") | not) then error("missing Cargo publish field")
                      else .[0].publish
                      end
                    | if . == null then "publish"
                      elif . == [] then "skip"
                      elif type == "array" then
                          if all(.[]; type == "string" and length > 0) then "publish"
                          else error("invalid Cargo publish registries")
                          end
                      else error("invalid Cargo publish value")
                      end
                ' <<< "$metadata")
                if [[ "$publish" == "skip" ]]; then
                    echo "Skipping cargo publish for $base_dir (Cargo declares no publish registries)"
                else
                    cargo publish
                fi
            fi
        else
            if [ -f "$dir/pyproject.toml" ]; then
            echo "CI: Installing in $dir..."
            # Pick a Python this node supports. Default to 3.11 (what the
            # collection has tested on); honor a HIGHER floor from
            # requires-python (e.g. lerobot-based nodes need >=3.12). Never go
            # below 3.11, so nodes that still ship 3.11-only wheels keep working.
            pyver=3.11
            req_low=$(grep -E '^[[:space:]]*requires-python' pyproject.toml | grep -oE '3\.[0-9]+' | head -1)
            if [ -n "$req_low" ] && [ "${req_low#3.}" -gt 11 ] 2>/dev/null; then
                pyver="$req_low"
            fi
            echo "CI: using Python $pyver (requires-python: ${req_low:-unset})"
            uv venv --seed -p "$pyver"
            uv pip install .
            echo "CI: Running Linting in $dir..."
            # Lint with a fixed ruff. The nodes ask for `ruff >=0.9.1`, and ruff
            # 0.16 turned on about 300 more default rules, which they were never
            # linted against. Raise this together with fixing the nodes. `uv run`
            # still syncs the node's environment first, so dependency resolution
            # failures still show up here.
            uv run --with 'ruff==0.15.22' ruff check .
            echo "CI: Running Pytest in $dir..."
            # Skip pytest when the node declares `.skip-test`
            if [[ -f ".skip-test" ]]; then
                echo "Skipping tests for $base_dir (.skip-test present)..."
            else
                uv run pytest
            fi
            if [ "${GITHUB_EVENT_NAME:-false}" == "release" ] || [ "${GITHUB_EVENT_NAME:-false}" == "workflow_dispatch" ]; then
                uv build
                uv publish --check-url https://pypi.org/simple
            fi
            fi
        fi 
    fi 
fi