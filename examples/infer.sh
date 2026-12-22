#!/bin/sh
# Runs inside the Ollama container. No service or host port is published.
set -eu
model=$1
prompt=$2
cache=$(mktemp -d "${TMPDIR:-/tmp}/forge-model.XXXXXXXX")
export OLLAMA_MODELS="$cache/models" OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_NO_CLOUD=1 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_NUM_PARALLEL=1
export OLLAMA_KEEP_ALIVE=5m

ollama serve </dev/null >"$cache/server.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 1' INT TERM
tries=0
until ollama list </dev/null >/dev/null 2>&1; do
    tries=$((tries + 1))
    if [ "$tries" -ge 60 ] || ! kill -0 "$server" 2>/dev/null; then
        echo "Ollama failed to start on pod loopback." >&2
        exit 1
    fi
    sleep 1
done
echo "Fetching $model into temporary container storage"
if ! ollama pull "$model" </dev/null >"$cache/pull.log" 2>&1; then
    echo "Pull failed. Check the model tag, registry access and temporary disk space." >&2
    exit 1
fi
answer=$(printf '%s\n' "$prompt" | ollama run "$model")
if [ -z "$answer" ]; then
    echo "Empty model response." >&2
    exit 1
fi
printf '%s\n' "$answer"
placement=$(ollama ps </dev/null)
printf '%s\n' "$placement"
if ! printf '%s\n' "$placement" | grep -Eq '[[:space:]]100%[[:space:]]+GPU([[:space:]]|$)'; then
    echo "GPU placement check failed. Inspect the runtime and available VRAM." >&2
    exit 1
fi
echo "PASS  Ollama reported full GPU placement."
