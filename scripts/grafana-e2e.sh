#!/usr/bin/env bash
# Linux x86_64. Run in a disposable checkout after building dist and the backend.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PGHOST:?set PGHOST for the disposable PostgreSQL database}"
: "${PGDATABASE:?set PGDATABASE}"
: "${PGUSER:?set PGUSER}"
: "${RSOD_TEST_PG_B:?set RSOD_TEST_PG_B to the same database}"
target=${CARGO_TARGET_DIR:-"$PWD/rsod/target"}
export ALERT4ML_DB_PROBE="$target/debug/examples/grafana_scopes"
test -x "$ALERT4ML_DB_PROBE"
work=$(mktemp -d)
cleanup() {
  if [[ -n "${pid:-}" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT
archive=${GRAFANA_ARCHIVE:-"$work/grafana.tar.gz"}
if [[ -z "${GRAFANA_ARCHIVE:-}" ]]; then
  curl -fsSL --retry 3 https://dl.grafana.com/grafana/release/13.4.0/grafana_13.4.0_47910217634_linux_amd64.tar.gz -o "$archive"
fi
echo "536489fe267a1679697abd4b389223e0ed3a58a94837590ca4cf422ffe8c8d23  $archive" | sha256sum -c -
tar -xzf "$archive" -C "$work" --strip-components=1
plugin="$work/plugins/ibumblebee-alert4ml-datasource"
mkdir -p "$plugin" "$work/provisioning"
cp -r dist/. "$plugin/"
install -m 755 "$target/release/gpx_alert4ml" "$plugin/gpx_alert4ml_linux_amd64"
export GF_SERVER_HTTP_ADDR=127.0.0.1
GF_SERVER_HTTP_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export GF_SERVER_HTTP_PORT
export GRAFANA_URL="http://127.0.0.1:$GF_SERVER_HTTP_PORT"
export GRAFANA_INTERNAL_URL="$GRAFANA_URL"
GRAFANA_ADMIN_PASSWORD=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
export GRAFANA_ADMIN_PASSWORD GRAFANA_ADMIN_USER=admin GF_SECURITY_ADMIN_PASSWORD="$GRAFANA_ADMIN_PASSWORD"
export GF_PATHS_DATA="$work/data" GF_PATHS_PLUGINS="$work/plugins" GF_PATHS_PROVISIONING="$work/provisioning" GF_PATHS_LOGS="$work/logs"
export GF_PLUGINS_ALLOW_LOADING_UNSIGNED_PLUGINS=ibumblebee-alert4ml-datasource GF_PLUGINS_PREINSTALL_DISABLED=true GF_PLUGINS_PUBLIC_KEY_RETRIEVAL_DISABLED=true
export GF_ANALYTICS_REPORTING_ENABLED=false GF_ANALYTICS_CHECK_FOR_UPDATES=false GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false GF_SECURITY_DISABLE_GRAVATAR=true
"$work/bin/grafana" server --homepath "$work" >"$work/server.log" 2>&1 &
pid=$!
export ALERT4ML_GRAFANA_PID="$pid"
for _ in {1..90}; do
  kill -0 "$pid" || { echo 'Grafana exited during startup'; exit 1; }
  if curl -fs "$GRAFANA_URL/api/health" >/dev/null; then break; fi
  sleep 1
done
kill -0 "$pid"
curl -fsS "$GRAFANA_URL/api/health" | tee "$work/health.json"
node -e 'const {version}=require(process.argv[1]); if(version !== "13.4.0") throw Error("Unexpected Grafana " + version)' "$work/health.json"
export PLAYWRIGHT_JSON_OUTPUT_FILE="$work/results.json"
node_modules/.bin/playwright test --reporter=line,json --retries=0
node -e 'const {stats}=require(process.argv[1]); if(stats.skipped || stats.expected<16) throw Error(JSON.stringify(stats))' "$work/results.json"
