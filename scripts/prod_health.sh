#!/usr/bin/env bash
# prod_health.sh — one bare command an agent runs BEFORE any "nothing to do"/idle/done claim
# (law 32) and after every boot of code it merged. Read-only, never waits, never touches the
# launcher. Verdict + raw evidence; exit 0 only when serving.
# Proven 2026-10-25: UP fired on the fixed wheel; DOWN/NOT-SERVING branches fired via the
# PH_NO_PID / PH_PORT RED-arm hooks below (no need to touch prod to trust the red path).
set -uo pipefail
# Matches ALL engine shapes: the installed console script (${VENV}/bin/tabbyAPI, the
# entrypoint since 2026-11-17), a legacy process started as `python main.py`, and the
# ESV engine (`bin/engine-synthesis --serve`, added 2026-12-08 pre-flip per
# thread:8b040ea2-2708-4a35-8fa8-6f04df976b24 message:374a85b3 / FLIP-RUNBOOK finding 2).
# A detector that knew only the old spelling would read a healthy boot as DOWN.
# The `--serve` anchor keeps the short-lived `--plan` pre-flight from counting as a server.
PID=$(pgrep -f "[m]ain\.py|[/]bin/[t]abbyAPI|[/]bin/engine-synthesis --serve" | head -1 || true)
[ "${PH_NO_PID:-}" = "1" ] && PID=""   # RED-arm hook: force the DOWN branch
# Liveness route: /v1/model. Measured 2026-11-18 on the live engine it answers 200 while
# /v1/models and /v1/model/list answer 500, because it reports the LOADED model and never
# resolves a configured path. /health also answers 200 but stays 200 with no model loaded, so
# it cannot say the engine serves. Probing /v1/models here instead would manufacture the very
# crash this script reports: with a dead working directory every call to it raises inside the
# request and prints an ASGI traceback plus two loguru handler failures on the console, so a
# guard that asks the broken route "are you broken" also spams the owner's terminal.
# PH_PROBE_MODELS=1 adds that probe for an agent that needs its status.
# Probe integrity (measured 2026-11-24): agent shells inherit the AppImage leak
# LD_LIBRARY_PATH=/tmp/.mount_Qwen-*, which kills /usr/bin/curl at load time with a
# symbol error (rc=127, EMPTY stdout). Blank stdout coerced to "000" invented NOT
# SERVING for an engine that was UP and answering 200. Scrub the leak before every
# probe, capture rc, and give "probe never ran" its own exit-2 NOT MEASURED verdict.
# rc 7 (refused) and 28 (timeout) remain genuine measurements of an unreachable server.
# PH_POISON_LD=1 plants an unusable libcurl dir — the RED arm: must print NOT MEASURED.
SCRUB_ENV=(env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH)
PORT_POISON=""
[ "${PH_POISON_LD:-}" = "1" ] && { PORT_POISON=$(mktemp -d /tmp/ph_poison.XXXXXX); : > "$PORT_POISON/libcurl.so.4"; }
CERR=$(mktemp /tmp/ph_cerr.XXXXXX)
if [ -n "$PORT_POISON" ]; then
    PORT=$("${SCRUB_ENV[@]}" LD_LIBRARY_PATH="$PORT_POISON" curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PH_PORT:-8888}/v1/model" 2>"$CERR"); PORT_RC=$?
else
    PORT=$("${SCRUB_ENV[@]}" curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PH_PORT:-8888}/v1/model" 2>"$CERR"); PORT_RC=$?
fi
PROBE_ERR=""
if [ "$PORT_RC" -ne 0 ] && [ "$PORT_RC" -ne 7 ] && [ "$PORT_RC" -ne 28 ]; then
    PROBE_ERR="probe rc=$PORT_RC: $(head -c 200 "$CERR" | tr '\n' ' ')"
fi
rm -f "$CERR"; [ -n "$PORT_POISON" ] && rm -rf "$PORT_POISON"
[ -n "$PORT" ] || PORT=000
MODELS_HTTP=""
if [ "${PH_PROBE_MODELS:-}" = "1" ]; then
    MODELS_HTTP=$("${SCRUB_ENV[@]}" curl -s -m 3 -o /dev/null -w "%{http_code}" \
        "http://127.0.0.1:${PH_PORT:-8888}/v1/models" 2>/dev/null) || MODELS_HTTP="ERR_rc$?"
fi
GPU=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo "n/a")
XERR=$(mktemp /tmp/ph_xiderr.XXXXXX)
XDM=$(sudo -n dmesg 2>"$XERR"); XDM_RC=$?
XID=""; XID_NOTE=""
if [ "$XDM_RC" -ne 0 ]; then
    XID_NOTE="xid_leg: UNREADABLE (sudo -n dmesg rc=$XDM_RC: $(head -c 120 "$XERR" | tr '\n' ' ')) — GPU-error evidence missing, not clean"
else
    XID=$(printf '%s\n' "$XDM" | grep -i "Xid" | tail -2 | tr '\n' ' ')
fi
rm -f "$XERR"
[ "${PH_XID_UNREADABLE:-}" = "1" ] && XID_NOTE="xid_leg: UNREADABLE (RED-arm: PH_XID_UNREADABLE)"
# Runtime-tree integrity. A process keeps the inode of its working directory, so
# when the checkout it was started from is deleted, os.getcwd() raises
# FileNotFoundError for the life of the process -- every Path.resolve()/abspath()
# in the server then throws. Measured 2026-11-17: GET /v1/models answered 500 on
# every poll and the engine's log sink pointed at an unlinked inode. An open fd
# on a deleted file is the same fault class: the artifact is written where no
# reader can reach it.
TREE_FAULT=""
if [ -n "$PID" ]; then
    CWD=$(readlink "/proc/$PID/cwd" 2>/dev/null || true)
    case "$CWD" in *"(deleted)"*) TREE_FAULT="engine cwd unlinked ($CWD)" ;; esac
    if [ -z "$TREE_FAULT" ]; then
        if ! FDLIST=$(ls -l "/proc/$PID/fd" 2>/dev/null); then
            TREE_FAULT="fd list unreadable for pid $PID — tree-integrity leg NOT MEASURED (an absent listing is not a clean listing)"
        else
            DEL_FDS=$(printf '%s\n' "$FDLIST" | grep -c "(deleted)" || true)
            [ "${DEL_FDS:-0}" -gt 0 ] && TREE_FAULT="$DEL_FDS open fd(s) on deleted files"
        fi
    fi
fi
[ "${PH_TREE:-}" = "deleted" ] && TREE_FAULT="RED-arm: PH_TREE=deleted forced this branch"
[ "${PH_TREE:-}" = "fd-unreadable" ] && TREE_FAULT="fd list unreadable (RED-arm: PH_TREE=fd-unreadable)"
# Runtime source. Since 2026-11-17 the server must run from the venv install; a process
# started out of a checkout means prod still depends on a directory anyone can delete --
# which is the fault that took :8888 down, so naming only the deleted cwd would let the
# cause survive the symptom's fix.
CMD_FAULT=""
if [ -n "$PID" ]; then
    # PH_CMDLINE is the arm hook: it classifies a cmdline without waiting for a restart, so
    # both sides of this check are provable while prod is live (law 5: a zero-emitting check
    # must name the case where it stays silent).
    CMDLINE="${PH_CMDLINE:-$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)}"
    case "$CMDLINE" in
        *"bin/tabbyAPI"*) : ;;                              # installed entrypoint: correct
        *"/bin/engine-synthesis --serve"*) : ;;             # ESV deployed entrypoint (bin/ under ESV_ROOT): correct post-flip
        *"engine-synthesis --serve"*) CMD_FAULT="ESV engine runs outside the deployed bin/ (cmdline: ${CMDLINE%% --serve*} — flip gates on re-deploy of the certified pair)" ;;
        *"main.py"*) CMD_FAULT="engine runs from a checkout, not the venv install (cmdline: ${CMDLINE%% --config*})" ;;
    esac
    if [ -z "${PH_CMDLINE:-}" ] && [ -z "$CMDLINE" ]; then
        CMD_FAULT="engine cmdline unreadable for pid $PID — runtime-source leg NOT MEASURED (an unreadable cmdline is not an installed entrypoint)"
    fi
    [ "${PH_CMDLINE_UNREADABLE:-}" = "1" ] && CMD_FAULT="engine cmdline unreadable (RED-arm: PH_CMDLINE_UNREADABLE)"
fi
echo "pid=${PID:-none} port8888_http=$PORT(v1/model) gpu=\"$GPU\""
[ -n "$MODELS_HTTP" ] && echo "models_route_http=$MODELS_HTTP (/v1/models, path-resolving)"
[ -n "$XID" ] && echo "last_xid: $XID"
[ -n "$XID_NOTE" ] && echo "$XID_NOTE"
[ -n "$TREE_FAULT" ] && echo "tree_fault: $TREE_FAULT"
[ -n "$CMD_FAULT" ] && echo "runtime_source_fault: $CMD_FAULT"
if [ -n "$PID" ] && [ "$PORT" = "200" ] && [ -z "$TREE_FAULT" ] && [ -z "$CMD_FAULT" ]; then
    echo "VERDICT: UP — prod serves /v1/model on :8888"; exit 0
elif [ -n "$PROBE_ERR" ] && [ -n "$PID" ]; then
    echo "VERDICT: NOT MEASURED — engine process alive but the liveness probe binary failed — $PROBE_ERR"; exit 2
elif [ -n "$PID" ] && [ -n "$TREE_FAULT$CMD_FAULT" ]; then
    echo "VERDICT: DEGRADED — engine alive and serves /v1/model ($PORT), and ${TREE_FAULT:+$TREE_FAULT}${TREE_FAULT:+; }${CMD_FAULT}"; exit 1
elif [ -n "$PID" ]; then
    echo "VERDICT: NOT SERVING — engine alive but /v1/model gives $PORT (loading or wedged)"; exit 1
else
    echo "VERDICT: DOWN — no engine process (tabbyAPI / main.py / engine-synthesis --serve)"; exit 1
fi