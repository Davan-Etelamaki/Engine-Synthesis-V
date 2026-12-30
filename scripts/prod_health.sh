#!/usr/bin/env bash
# prod_health.sh — Read-only liveness and runtime-integrity check for engine-synthesis-v.
# Never modifies server state or restarts processes. Exits 0 only when serving cleanly.
set -uo pipefail
# Match the serving process; `--serve` excludes short-lived `--plan` pre-flight invocations.
PID=$(pgrep -f "[/]bin/engine-synthesis --serve|engine-synthesis --serve" | head -1 || true)
[ "${PH_NO_PID:-}" = "1" ] && PID=""   # Test hook: force the DOWN branch
# Liveness route: /v1/model reports the loaded model directly.
# Set PH_PROBE_MODELS=1 to also probe /v1/models.
# Scrub inherited loader/runtime env vars before invoking curl so probe failures are
# distinguished (exit 2 NOT MEASURED) from connection refused / timeout (rc 7 / 28).
# Set PH_POISON_LD=1 to exercise the NOT MEASURED branch.
SCRUB_ENV=(env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH)
TARGET_PORT="${PH_PORT:-8888}"
API_KEY="${PH_API_KEY:-${ESV_API_KEY:-${EXL3_API_KEY:-}}}"
AUTH_ARGS=()
[ -n "$API_KEY" ] && AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
PORT_POISON=""
CERR=""
XERR=""
cleanup_ph() {
    [ -n "$CERR" ] && rm -f "$CERR"
    [ -n "$XERR" ] && rm -f "$XERR"
    [ -n "$PORT_POISON" ] && rm -rf "$PORT_POISON"
}
trap cleanup_ph EXIT
[ "${PH_POISON_LD:-}" = "1" ] && { PORT_POISON=$(mktemp -d /tmp/ph_poison.XXXXXX); : > "$PORT_POISON/libcurl.so.4"; }
CERR=$(mktemp /tmp/ph_cerr.XXXXXX)
if [ -n "$PORT_POISON" ]; then
    PORT=$("${SCRUB_ENV[@]}" LD_LIBRARY_PATH="$PORT_POISON" curl -s -m 3 "${AUTH_ARGS[@]}" -o /dev/null -w "%{http_code}" "http://127.0.0.1:${TARGET_PORT}/v1/model" 2>"$CERR"); PORT_RC=$?
else
    PORT=$("${SCRUB_ENV[@]}" curl -s -m 3 "${AUTH_ARGS[@]}" -o /dev/null -w "%{http_code}" "http://127.0.0.1:${TARGET_PORT}/v1/model" 2>"$CERR"); PORT_RC=$?
fi
PROBE_ERR=""
if [ "$PORT_RC" -ne 0 ] && [ "$PORT_RC" -ne 7 ] && [ "$PORT_RC" -ne 28 ]; then
    PROBE_ERR="probe rc=$PORT_RC: $(head -c 200 "$CERR" | tr '\n' ' ')"
fi
[ -n "$PORT" ] || PORT=000
MODELS_HTTP=""
if [ "${PH_PROBE_MODELS:-}" = "1" ]; then
    MODELS_HTTP=$("${SCRUB_ENV[@]}" curl -s -m 3 "${AUTH_ARGS[@]}" -o /dev/null -w "%{http_code}" \
        "http://127.0.0.1:${TARGET_PORT}/v1/models" 2>/dev/null) || MODELS_HTTP="ERR_rc$?"
fi
GPU="n/a"
for _ginfo in /proc/driver/nvidia/gpus/*/information; do
    if [ -r "$_ginfo" ]; then
        GPU=$(awk -F':[[:space:]]*' '/^Model:/{print $2; exit}' "$_ginfo" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        break
    fi
done
XERR=$(mktemp /tmp/ph_xiderr.XXXXXX)
XDM=$(sudo -n dmesg 2>"$XERR"); XDM_RC=$?
XID=""; XID_NOTE=""
if [ "$XDM_RC" -ne 0 ]; then
    XID_NOTE="xid_leg: UNREADABLE (sudo -n dmesg rc=$XDM_RC: $(head -c 120 "$XERR" | tr '\n' ' ')) — GPU-error evidence missing, not clean"
else
    XID=$(printf '%s\n' "$XDM" | grep -i "Xid" | tail -2 | tr '\n' ' ')
fi
[ "${PH_XID_UNREADABLE:-}" = "1" ] && XID_NOTE="xid_leg: UNREADABLE (RED-arm: PH_XID_UNREADABLE)"
# Runtime-tree integrity: detect unlinked working directories or open file descriptors
# pointing at deleted files.
TREE_FAULT=""
if [ -n "$PID" ]; then
    CWD=$(readlink "/proc/$PID/cwd" 2>/dev/null || true)
    case "$CWD" in *"(deleted)"*) TREE_FAULT="engine cwd unlinked ($CWD)" ;; esac
    if [ -z "$TREE_FAULT" ]; then
        if ! FDLIST=$(ls -l "/proc/$PID/fd" 2>/dev/null); then
            TREE_FAULT="fd list unreadable for pid $PID — tree-integrity leg NOT MEASURED (an absent listing is not a clean listing)"
        else
            DEL_RC=0
            DEL_FDS=$(printf '%s\n' "$FDLIST" | grep -c "(deleted)") || DEL_RC=$?
            if [ "${DEL_RC}" -ge 2 ]; then
                TREE_FAULT="grep failed rc=${DEL_RC} counting deleted fds for pid $PID"
            fi
            [ "${DEL_FDS:-0}" -gt 0 ] && TREE_FAULT="$DEL_FDS open fd(s) on deleted files"
        fi
    fi
fi
[ "${PH_TREE:-}" = "deleted" ] && TREE_FAULT="RED-arm: PH_TREE=deleted forced this branch"
[ "${PH_TREE:-}" = "fd-unreadable" ] && TREE_FAULT="fd list unreadable (RED-arm: PH_TREE=fd-unreadable)"
# Runtime source: verify the server was launched from its deployed bin/ directory.
CMD_FAULT=""
if [ -n "$PID" ]; then
    # PH_CMDLINE test hook classifies a synthetic cmdline without restarting the server.
    CMDLINE="${PH_CMDLINE:-$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)}"
    case "$CMDLINE" in
        *"/bin/engine-synthesis --serve"*) : ;;             # deployed entrypoint: expected
        *"engine-synthesis --serve"*) CMD_FAULT="engine runs outside deployed bin/ (cmdline: ${CMDLINE%% --serve*})" ;;
    esac
    if [ -z "${PH_CMDLINE:-}" ] && [ -z "$CMDLINE" ]; then
        CMD_FAULT="engine cmdline unreadable for pid $PID — runtime-source leg NOT MEASURED (an unreadable cmdline is not an installed entrypoint)"
    fi
    [ "${PH_CMDLINE_UNREADABLE:-}" = "1" ] && CMD_FAULT="engine cmdline unreadable (RED-arm: PH_CMDLINE_UNREADABLE)"
fi
# Read-only /etc/ld.so.preload audit (PH_LD_SO_PRELOAD hook for fixture checks).
PRELOAD_FILE="${PH_LD_SO_PRELOAD:-/etc/ld.so.preload}"
PRELOAD_NOTE=""
if [ -L "$PRELOAD_FILE" ] || [ -e "$PRELOAD_FILE" ]; then
    if [ ! -r "$PRELOAD_FILE" ]; then
        PRELOAD_NOTE="ld_so_preload_warn: unreadable $PRELOAD_FILE"
    else
        PL_RES=$(awk '{gsub(/^[[:space:]]+|[[:space:]]+$/,"")} $0!="" && $0!~/^#/{n++; s=(n<=3 ? (s?s",":"")$0 : s)} END{if(n>0) print n":"s}' "$PRELOAD_FILE" 2>"$CERR")
        PL_RC=$?
        if [ "$PL_RC" -ne 0 ]; then
            PRELOAD_NOTE="ld_so_preload_warn: scan failed rc=$PL_RC for $PRELOAD_FILE ($(head -c 120 "$CERR" | tr '\n' ' '))"
        elif [ -n "$PL_RES" ]; then
            PRELOAD_NOTE="ld_so_preload_warn: non-empty $PRELOAD_FILE ($PL_RES)"
        fi
    fi
fi
echo "pid=${PID:-none} port${TARGET_PORT}_http=$PORT(v1/model) gpu=\"$GPU\""
[ -n "$PRELOAD_NOTE" ] && echo "$PRELOAD_NOTE"
[ -n "$MODELS_HTTP" ] && echo "models_route_http=$MODELS_HTTP (/v1/models, path-resolving)"
[ -n "$XID" ] && echo "last_xid: $XID"
[ -n "$XID_NOTE" ] && echo "$XID_NOTE"
[ -n "$TREE_FAULT" ] && echo "tree_fault: $TREE_FAULT"
[ -n "$CMD_FAULT" ] && echo "runtime_source_fault: $CMD_FAULT"
if [ -n "$PID" ] && [ "$PORT" = "200" ] && [ -z "$TREE_FAULT" ] && [ -z "$CMD_FAULT" ]; then
    echo "VERDICT: UP — prod serves /v1/model on :${TARGET_PORT}"; exit 0
elif [ -n "$PID" ] && [ "$PORT" = "401" ] && [ -z "$API_KEY" ] && [ -z "$TREE_FAULT" ] && [ -z "$CMD_FAULT" ]; then
    echo "VERDICT: UP (auth-enforced 401 on /v1/model; pass PH_API_KEY/ESV_API_KEY for 200 check) — :${TARGET_PORT}"; exit 0
elif [ -n "$PROBE_ERR" ] && [ -n "$PID" ]; then
    echo "VERDICT: NOT MEASURED — engine process alive but the liveness probe binary failed — $PROBE_ERR"; exit 2
elif [ -n "$PID" ] && [ -n "$TREE_FAULT$CMD_FAULT" ]; then
    echo "VERDICT: DEGRADED — engine alive and serves /v1/model ($PORT), and ${TREE_FAULT:+$TREE_FAULT}${TREE_FAULT:+; }${CMD_FAULT}"; exit 1
elif [ -n "$PID" ]; then
    echo "VERDICT: NOT SERVING — engine alive but /v1/model gives $PORT (loading or wedged)"; exit 1
else
    echo "VERDICT: DOWN — no engine process (engine-synthesis --serve)"; exit 1
fi
