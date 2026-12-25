#!/usr/bin/env bash
# Latency against load, on the running Compose stack.
#
#   KEY=<access key> bash loadtest/run.sh lookup 1 2 4 8   # codes whose rule needs no patient and no model
#   KEY=<access key> bash loadtest/run.sh check 1 2 4      # full checks, which wait for the model
#
# The numbers are how many callers ask at the same time. Every step asks the same questions, so the
# caches are emptied before it. The gateway also keeps answers in its own memory, so it restarts.
set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1 # Git Bash on Windows would rewrite the paths inside the container
here=$(pwd -W 2>/dev/null || pwd)
stack() { docker compose -f ../docker-compose.yml "$@"; }
kind=$1
shift
printf '%9s%9s%9s%9s%9s%9s%9s\n' callers answers per_min p50_s p95_s max_s failed
for callers in "$@"; do
  stack exec -T redis redis-cli flushall >/dev/null
  if [ "$kind" = check ]; then
    stack restart gateway >/dev/null 2>&1
    until curl -sf -m 3 http://127.0.0.1:4000/health/liveliness >/dev/null; do sleep 1; done
  fi
  docker run --rm --network autopilot_default -v "$here:/loadtest:ro" \
    -e KIND="$kind" -e CALLERS="$callers" -e KEY="$KEY" \
    -e SECONDS="${SECONDS_PER_STEP:-15}" -e CHECKS="${CHECKS_PER_STEP:-8}" \
    -e URL="${URL:-http://api:8000/v1/check}" \
    grafana/k6:2.4.0 run --quiet --no-usage-report /loadtest/load.js
done
