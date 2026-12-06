#!/usr/bin/env sh
# One-command run without make: build the pinned image and run end to end (< 3 minutes).
set -eu
IMAGE=yubi-illiquid-valuation
mkdir -p "$(pwd)/out" && chmod a+rwx "$(pwd)/out"  # container runs as non-root uid 1000
docker build -t "$IMAGE" .
docker run --rm -v "$(pwd)/out:/app/out" "$IMAGE" run --out /app/out
