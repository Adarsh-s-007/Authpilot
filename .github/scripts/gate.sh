#!/usr/bin/env bash
# Scores one part of the golden cases before and after a change. .github/workflows/gate.yml runs it.
#
#   gate.sh prepare       build the patients and bring the indexes up to date
#   gate.sh replay 3/8    score the third of eight parts from saved model calls
#                         (exit code 3: a question is new to the model)
#   gate.sh ask 3/8       the same, and ask the model whatever is new
#
# The current folder has a checkout of each version, `before` and `after`, with its own .venv and
# data. `before` is missing if that version has no gate. calls.jsonl keeps the model calls, so the
# model is asked only what the change made different, and both versions use the same machine.
set -euo pipefail
root=$PWD
export PYTHONUTF8=1
export AUTHPILOT_LLM_BASE_URL=http://127.0.0.1:8081/v1
export AUTHPILOT_LLM_TIMEOUT_S=900 # there is no GPU

llama=https://github.com/ggml-org/llama.cpp/releases/download/b13597/llama-b13597-bin-ubuntu-x64.tar.gz
llama_sha256=293962eee48528f6db337469c03056ab02c59c910e8951a18ba9022d304470d5

run() { # <side> <arguments of authpilot>
  (cd "$root/$1" && .venv/bin/authpilot "${@:2}")
}

score() { # <side> <part> [--replay]
  run "$1" gate score --part "$2" --calls "$root/calls.jsonl" \
    --output "$root/reports/$1/${2%/*}.json" "${@:3}"
}

model() { # <side> <field>: the model that this version of the code is gated with
  sed -n "s/^  $2: //p" "$root/$1/configs/gate.yaml"
}

start_model() { # <side>
  if [ ! -d llama ]; then
    curl -sSfL "$llama" -o llama.tar.gz
    echo "$llama_sha256  llama.tar.gz" | sha256sum -c -
    mkdir llama && tar -xzf llama.tar.gz -C llama --strip-components 1
  fi
  if ! echo "$(model "$1" sha256)  model.gguf" | sha256sum -c --status - 2>/dev/null; then
    curl -sSfL --retry 3 "$(model "$1" url)" -o model.gguf
    echo "$(model "$1" sha256)  model.gguf" | sha256sum -c -
  fi
  # Without --no-cache-prompt an answer depends on what was asked before it.
  llama/llama-server -m model.gguf --alias "$(model "$1" name)" --port 8081 -c 8192 -np 1 \
    --cache-ram 0 --no-cache-prompt --reasoning off >llama.log 2>&1 &
  server=$!
  trap 'kill $server' EXIT
  until curl -sf http://127.0.0.1:8081/health >/dev/null; do
    kill -0 $server || { tail -20 llama.log && exit 1; }
    sleep 1
  done
}

for side in before after; do
  [ -d "$side" ] || continue
  echo "::group::$side"
  case $1 in
    prepare)
      run "$side" patients build
      run "$side" index | tail -1
      ;;
    replay) score "$side" "$2" --replay ;;
    ask)
      start_model "$side"
      score "$side" "$2"
      kill $server && wait $server || true
      trap - EXIT
      ;;
  esac
  echo "::endgroup::"
done
