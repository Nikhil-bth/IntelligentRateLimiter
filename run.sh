#!/usr/bin/env bash
# Start both services (mock LLM on 8001, proxy on 8000) in the background,
# wait for each to become ready, and stream their logs. Ctrl-C stops both.
set -euo pipefail

MOCK_PORT=${MOCK_PORT:-8001}
PROXY_PORT=${PROXY_PORT:-8000}

log_dir=$(mktemp -d)
mock_log="$log_dir/mock_llm.log"
proxy_log="$log_dir/proxy.log"

python -m uvicorn mock_llm.main:app --port "$MOCK_PORT" --log-level warning > "$mock_log" 2>&1 &
mock_pid=$!

python -m uvicorn proxy.main:app  --port "$PROXY_PORT" --log-level warning > "$proxy_log" 2>&1 &
proxy_pid=$!

cleanup() {
    kill "$mock_pid" "$proxy_pid" 2>/dev/null || true
    wait "$mock_pid" "$proxy_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for() {
    local url=$1 name=$2
    for _ in $(seq 1 50); do
        if curl -sf "$url" >/dev/null 2>&1; then
            echo "[ok] $name up at $url"
            return
        fi
        sleep 0.2
    done
    echo "[fail] $name never became ready at $url" >&2
    exit 1
}

wait_for "http://127.0.0.1:$MOCK_PORT/admin/mode" "mock LLM"
wait_for "http://127.0.0.1:$PROXY_PORT/v1/metrics"  "proxy"

echo ""
echo "Mock LLM: http://127.0.0.1:$MOCK_PORT   (POST /admin/mode to change failure mode)"
echo "Proxy:    http://127.0.0.1:$PROXY_PORT   (POST /v1/chat, GET /v1/metrics)"
echo "Logs:     $log_dir"
echo "Ctrl-C to stop both."
echo ""

tail -n 0 -f "$mock_log" "$proxy_log"
