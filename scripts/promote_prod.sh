#!/usr/bin/env bash
# Receipt-verified atomic warm-swap promoter for Engine-Synthesis-V production.
# Pure bash + curl + jq + awk + sha256sum (ZERO python, ZERO sleep).
set -euo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE=""
MODEL_DIR=""
LOG_FILE=""
PID_FILE=""
WK_SOCK=""
URL="http://127.0.0.1:8888"
EXTRA_ARGS=()
READY_TIMEOUT_TICKS=90
STOP_TIMEOUT_TICKS=40
WAIT_FD=""

usage() {
	cat <<'EOF'
Usage: promote_prod.sh (--stamp-receipt|--swap|--self-test) [OPTIONS]
  --repo PATH          Repository root (default: parent of scripts/)
  --model-dir PATH     Optional --model-dir passed to engine-synthesis
  --log PATH           Log file path for detached server output
  --pid-file PATH      PID file path for engine-synthesis
  --wk-sock PATH       Required weight-keeper UNIX socket path for --swap
  --url URL            Target server base URL (default: http://127.0.0.1:8888)
  --extra-args "ARGS"  Space-delimited extra flags (repeatable)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--repo) REPO_ROOT="$2"; shift 2 ;;
		--stamp-receipt) MODE="stamp"; shift ;;
		--swap) MODE="swap"; shift ;;
		--self-test) MODE="self_test"; shift ;;
		--model-dir) MODEL_DIR="$2"; shift 2 ;;
		--log) LOG_FILE="$2"; shift 2 ;;
		--pid-file) PID_FILE="$2"; shift 2 ;;
		--wk-sock) WK_SOCK="$2"; shift 2 ;;
		--url) URL="$2"; shift 2 ;;
		--extra-args)
			read -r -a _parts <<< "$2"
			(( ${#_parts[@]} > 0 )) && EXTRA_ARGS+=("${_parts[@]}")
			shift 2
			;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; exit 2 ;;
	esac
done

URL="${URL%/}"
[[ -n "$MODE" ]] || { usage >&2; exit 2; }
[[ -n "$LOG_FILE" ]] || LOG_FILE="${REPO_ROOT}/bin/engine-synthesis.log"
[[ -n "$PID_FILE" ]] || PID_FILE="${REPO_ROOT}/bin/engine-synthesis.pid"

cleanup_wait_fd() {
	if [[ -n "${WAIT_FD:-}" ]]; then
		eval "exec ${WAIT_FD}>&-" 2>/dev/null || true
		WAIT_FD=""
	fi
}
trap cleanup_wait_fd EXIT

wait_tick() {
	if [[ -z "${WAIT_FD:-}" ]]; then
		local fifo
		fifo="$(mktemp -u /tmp/esv_promote_tick_XXXXXX)"
		mkfifo "$fifo"
		exec {WAIT_FD}<>"$fifo"
		rm -f "$fifo"
	fi
	read -r -t "$1" -u "$WAIT_FD" _ >/dev/null 2>&1 || true
}

snapshot_dmesg_xids() {
	local out
	if out="$(dmesg 2>/dev/null)"; then
		printf '%s\n' "$out" | awk '/NVRM: Xid/ { c++ } END { print c + 0 }'
	else
		printf 'unavailable\n'
	fi
}

url_port() {
	local u="${1#http://}"
	u="${u#https://}"
	u="${u%%/*}"
	[[ "$u" == *:* ]] && printf '%s\n' "${u##*:}" || printf '8888\n'
}

verify_artifacts_exist() {
	local repo="$1"
	[[ -f "${repo}/bin/engine-synthesis" ]] || { echo "ERROR: missing ${repo}/bin/engine-synthesis" >&2; return 1; }
	[[ -f "${repo}/bin/libes_kernels.so" ]] || { echo "ERROR: missing ${repo}/bin/libes_kernels.so" >&2; return 1; }
}

verify_sources_not_newer() {
	local repo="$1" newer
	local eng="${repo}/bin/engine-synthesis" lib="${repo}/bin/libes_kernels.so"
	if [[ -d "${repo}/src" ]]; then
		newer="$(find "${repo}/src" -type f -newer "$eng" -print -quit)"
		if [[ -n "$newer" ]]; then
			echo "ERROR: source file newer than bin/ artifacts: ${newer}" >&2
			return 1
		fi
	fi
	if [[ -d "${repo}/kernels" ]]; then
		newer="$(find "${repo}/kernels" -type f \( -newer "$lib" -o -newer "$eng" \) -print -quit)"
		if [[ -n "$newer" ]]; then
			echo "ERROR: kernel file newer than bin/ artifacts: ${newer}" >&2
			return 1
		fi
	fi
}

stamp_receipt() {
	local repo="$1" receipt="${1}/.build_gate.receipt" eng_sha lib_sha ts
	verify_artifacts_exist "$repo"
	verify_sources_not_newer "$repo"
	eng_sha="$(sha256sum "${repo}/bin/engine-synthesis" | awk '{print $1}')"
	lib_sha="$(sha256sum "${repo}/bin/libes_kernels.so" | awk '{print $1}')"
	ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	printf 'engine_sha256=%s\nkernels_sha256=%s\nstamped_at_utc=%s\n' "$eng_sha" "$lib_sha" "$ts" > "${receipt}.tmp"
	mv -f "${receipt}.tmp" "$receipt"
	printf '[OK] stamped %s (engine=%s kernels=%s at=%s)\n' "$receipt" "$eng_sha" "$lib_sha" "$ts"
}

verify_receipt_and_freshness() {
	local repo="$1" receipt="${1}/.build_gate.receipt" rec_eng="" rec_lib="" k v cur_eng cur_lib
	[[ -f "$receipt" ]] || { echo "ERROR: missing ${receipt}; run --stamp-receipt after full build gate" >&2; return 1; }
	verify_artifacts_exist "$repo"
	while IFS='=' read -r k v || [[ -n "${k:-}" ]]; do
		case "$k" in
			engine_sha256) rec_eng="$v" ;;
			kernels_sha256) rec_lib="$v" ;;
		esac
	done < "$receipt"
	if [[ -z "$rec_eng" || -z "$rec_lib" ]]; then
		echo "ERROR: malformed ${receipt} (missing engine_sha256 or kernels_sha256)" >&2
		return 1
	fi
	cur_eng="$(sha256sum "${repo}/bin/engine-synthesis" | awk '{print $1}')"
	cur_lib="$(sha256sum "${repo}/bin/libes_kernels.so" | awk '{print $1}')"
	[[ "$cur_eng" == "$rec_eng" ]] || { echo "ERROR: engine-synthesis sha256 mismatch (receipt=${rec_eng}, current=${cur_eng})" >&2; return 1; }
	[[ "$cur_lib" == "$rec_lib" ]] || { echo "ERROR: libes_kernels.so sha256 mismatch (receipt=${rec_lib}, current=${cur_lib})" >&2; return 1; }
	verify_sources_not_newer "$repo"
}

find_live_engine_pid() {
	local port="$1" p cmd dir
	if [[ -f "$PID_FILE" ]]; then
		p="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
		if [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null && [[ -r "/proc/${p}/cmdline" ]]; then
			cmd="$(tr '\0' ' ' < "/proc/${p}/cmdline" 2>/dev/null || true)"
			[[ "$cmd" == *"engine-synthesis"* && "$cmd" != *"weight-keeper"* ]] && { printf '%s\n' "$p"; return 0; }
		fi
	fi
	for dir in /proc/[0-9]*; do
		p="${dir#/proc/}"
		[[ -r "${dir}/cmdline" ]] || continue
		cmd="$(tr '\0' ' ' < "${dir}/cmdline" 2>/dev/null || true)"
		[[ "$cmd" == *"engine-synthesis"* && "$cmd" != *"weight-keeper"* ]] || continue
		if [[ "$cmd" == *"--port ${port}"* || "$cmd" == *"--port=${port}"* || "$cmd" == *":${port}"* ]]; then
			printf '%s\n' "$p"
			return 0
		fi
	done
	return 1
}

snapshot_live_for_rollback() {
	local repo="$1" live_pid="$2" rb_dir="${1}/bin/.rollback"
	local src_eng="" src_lib=""
	local map_info="" map_range="" map_deleted="0" mapped_lib="" map_file=""
	if [[ -z "$live_pid" || ! "$live_pid" =~ ^[0-9]+$ ]]; then
		echo "ERROR: live engine-synthesis PID not found; refusing unsafe rollback snapshot from mutable bin/" >&2
		return 1
	fi
	if [[ ! -r "/proc/${live_pid}/exe" ]]; then
		echo "ERROR: /proc/${live_pid}/exe is not readable; refusing unsafe rollback snapshot from mutable bin/" >&2
		return 1
	fi
	src_eng="/proc/${live_pid}/exe"
	if [[ ! -r "/proc/${live_pid}/maps" ]]; then
		echo "ERROR: /proc/${live_pid}/maps is not readable; refusing unsafe rollback snapshot from mutable bin/" >&2
		return 1
	fi
	map_info="$(awk '/libes_kernels\.so/ {
		range = $1
		path = $0
		sub(/^([^[:space:]]+[[:space:]]+){5}/, "", path)
		deleted = (path ~ / \(deleted\)$/) ? 1 : 0
		sub(/ \(deleted\)$/, "", path)
		print range "\t" deleted "\t" path
		exit
	}' "/proc/${live_pid}/maps" 2>/dev/null || true)"
	if [[ -z "$map_info" ]]; then
		echo "ERROR: libes_kernels.so mapping not found in /proc/${live_pid}/maps; refusing unsafe rollback snapshot from mutable bin/" >&2
		return 1
	fi
	IFS=$'\t' read -r map_range map_deleted mapped_lib <<< "$map_info"
	if [[ "$map_deleted" == "1" ]]; then
		map_file="/proc/${live_pid}/map_files/${map_range}"
		if [[ -n "$map_range" && -r "$map_file" ]]; then
			src_lib="$map_file"
		else
			echo "ERROR: running libes_kernels.so for PID ${live_pid} is (deleted) and ${map_file} is not readable; refusing unsafe rollback snapshot" >&2
			return 1
		fi
	elif [[ -n "$mapped_lib" && -r "$mapped_lib" ]]; then
		src_lib="$mapped_lib"
	else
		echo "ERROR: mapped libes_kernels.so (${mapped_lib}) for PID ${live_pid} is not readable; refusing unsafe rollback snapshot" >&2
		return 1
	fi
	mkdir -p "$rb_dir"
	cp -f "$src_eng" "${rb_dir}/engine-synthesis.tmp"
	chmod +x "${rb_dir}/engine-synthesis.tmp"
	mv -f "${rb_dir}/engine-synthesis.tmp" "${rb_dir}/engine-synthesis"
	cp -f "$src_lib" "${rb_dir}/libes_kernels.so.tmp"
	mv -f "${rb_dir}/libes_kernels.so.tmp" "${rb_dir}/libes_kernels.so"
	printf '[OK] snapshotted live artifacts to %s (eng=%s lib=%s)\n' "$rb_dir" "$src_eng" "$src_lib"
}

stop_engine_pid() {
	local pid="$1" i
	[[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 0
	kill -TERM "$pid" 2>/dev/null || true
	for (( i = 0; i < STOP_TIMEOUT_TICKS; i++ )); do
		kill -0 "$pid" 2>/dev/null || return 0
		wait_tick 0.5
	done
	echo "WARN: PID ${pid} did not exit after SIGTERM; sending SIGKILL" >&2
	kill -KILL "$pid" 2>/dev/null || true
	for (( i = 0; i < 10; i++ )); do
		kill -0 "$pid" 2>/dev/null || return 0
		wait_tick 0.5
	done
	echo "ERROR: PID ${pid} refused to exit" >&2
	return 1
}

launch_engine() {
	local repo="$1" args=(--weight-keeper-sock "$WK_SOCK")
	[[ -n "$MODEL_DIR" ]] && args+=(--model-dir "$MODEL_DIR")
	(( ${#EXTRA_ARGS[@]} > 0 )) && args+=("${EXTRA_ARGS[@]}")
	mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
	(
		cd "$repo"
		setsid nohup "${repo}/bin/engine-synthesis" "${args[@]}" </dev/null >>"$LOG_FILE" 2>&1 &
		local child_pid=$!
		disown "$child_pid" 2>/dev/null || true
		echo "$child_pid" > "${PID_FILE}.tmp"
		mv -f "${PID_FILE}.tmp" "$PID_FILE"
	)
	tr -d '[:space:]' < "$PID_FILE"
}

wait_for_health() {
	local pid="$1" i code
	for (( i = 0; i < READY_TIMEOUT_TICKS; i++ )); do
		if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
			echo "ERROR: engine-synthesis PID ${pid} exited before /health became ready" >&2
			return 1
		fi
		code="$(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' "${URL}/health" 2>/dev/null || printf '000')"
		[[ "$code" == "200" ]] && return 0
		wait_tick 1
	done
	echo "ERROR: timed out waiting for ${URL}/health 200" >&2
	return 1
}

rollback_and_restart() {
	local repo="$1" new_pid="$2" rb_dir="${1}/bin/.rollback" rb_pid
	echo "ERROR: promotion failed; rolling back from ${rb_dir}" >&2
	stop_engine_pid "$new_pid" || true
	cp -f "${rb_dir}/engine-synthesis" "${repo}/bin/engine-synthesis.tmp"
	chmod +x "${rb_dir}/engine-synthesis.tmp"
	mv -f "${rb_dir}/engine-synthesis.tmp" "${repo}/bin/engine-synthesis"
	cp -f "${rb_dir}/libes_kernels.so" "${repo}/bin/libes_kernels.so.tmp"
	mv -f "${rb_dir}/libes_kernels.so.tmp" "${repo}/bin/libes_kernels.so"
	rb_pid="$(launch_engine "$repo")"
	if wait_for_health "$rb_pid"; then
		echo "[ROLLBACK] previous binary restored and /health=200 (pid=${rb_pid})" >&2
	else
		echo "ERROR: rollback binary failed to reach /health=200 (pid=${rb_pid})" >&2
		return 1
	fi
}

do_swap() {
	local repo="$1" port live_pid="" xid_before xid_after new_pid verifier risk_gate new_xids
	verify_receipt_and_freshness "$repo"
	risk_gate="${repo}/scripts/gates/release_risk_gate.sh"
	[[ -f "$risk_gate" ]] || risk_gate="${SCRIPT_DIR}/gates/release_risk_gate.sh"
	[[ -f "$risk_gate" ]] || { echo "ERROR: missing release_risk_gate.sh (${risk_gate})" >&2; return 1; }
	bash "$risk_gate" --repo "$repo" || { echo "ERROR: release_risk_gate.sh blocked promotion" >&2; return 1; }
	[[ -n "$WK_SOCK" && -S "$WK_SOCK" ]] || { echo "ERROR: --wk-sock must point to an existing UNIX socket (got '${WK_SOCK}')" >&2; return 1; }
	port="$(url_port "$URL")"
	if ! live_pid="$(find_live_engine_pid "$port")"; then
		echo "ERROR: live engine-synthesis PID not found for port ${port}; refusing unsafe swap/rollback snapshot" >&2
		return 1
	fi
	snapshot_live_for_rollback "$repo" "$live_pid"
	xid_before="$(snapshot_dmesg_xids)"
	printf '[SWAP] stopping old engine-synthesis pid=%s (weight-keeper untouched)\n' "$live_pid"
	stop_engine_pid "$live_pid"
	new_pid="$(launch_engine "$repo")"
	printf '[SWAP] launched new engine-synthesis pid=%s\n' "$new_pid"
	wait_for_health "$new_pid" || { rollback_and_restart "$repo" "$new_pid"; return 1; }
	verifier="${repo}/scripts/e2e_verify.sh"
	[[ -f "$verifier" ]] || verifier="${SCRIPT_DIR}/e2e_verify.sh"
	bash "$verifier" --url "$URL" --prod-matrix || { rollback_and_restart "$repo" "$new_pid"; return 1; }
	xid_after="$(snapshot_dmesg_xids)"
	if [[ "$xid_before" != "unavailable" && "$xid_after" != "unavailable" ]]; then
		new_xids=$((xid_after - xid_before))
		if (( new_xids > 0 )); then
			echo "ERROR: detected ${new_xids} new NVIDIA Xid events during promotion" >&2
			rollback_and_restart "$repo" "$new_pid"
			return 1
		fi
		printf '[OK] promotion succeeded (pid=%s, new_xids=0)\n' "$new_pid"
	else
		printf '[OK] promotion succeeded (pid=%s, xid_check=unavailable)\n' "$new_pid"
	fi
}

assert_swap_refused() {
	local repo="$1" expect_msg="$2" label="$3" err_f
	err_f="${repo}/.selftest_err"
	if bash "${BASH_SOURCE[0]}" --repo "$repo" --swap --wk-sock "${repo}/nonexistent.sock" >/dev/null 2>"$err_f"; then
		printf '[FAIL] self-test %s unexpectedly passed\n' "$label" >&2
		return 1
	fi
	if ! grep -q -- "$expect_msg" "$err_f"; then
		printf '[FAIL] self-test %s failed for unexpected reason: %s\n' "$label" "$(cat "$err_f")" >&2
		return 1
	fi
	printf '[PASS] self-test %s\n' "$label"
}

run_self_test() {
	local tmp pass_cnt=0 fail_cnt=0
	tmp="$(mktemp -d /tmp/esv_promote_selftest_XXXXXX)"
	trap 'rm -rf "$tmp"; cleanup_wait_fd' RETURN
	mkdir -p "${tmp}/bin" "${tmp}/src" "${tmp}/kernels"
	printf 'src_v1\n' > "${tmp}/src/main.v"
	printf 'ker_v1\n' > "${tmp}/kernels/op.cu"
	touch -d '10 seconds ago' "${tmp}/src/main.v" "${tmp}/kernels/op.cu"
	printf 'bin_v1\n' > "${tmp}/bin/engine-synthesis"
	printf 'lib_v1\n' > "${tmp}/bin/libes_kernels.so"
	chmod +x "${tmp}/bin/engine-synthesis"

	assert_swap_refused "$tmp" "missing ${tmp}/.build_gate.receipt" "--swap refused missing .build_gate.receipt" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	if stamp_receipt "$tmp" >/dev/null && verify_receipt_and_freshness "$tmp"; then
		printf '[PASS] self-test --stamp-receipt + verification passed on fresh matching binaries\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --stamp-receipt + verification failed\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	printf 'bin_tampered\n' > "${tmp}/bin/engine-synthesis"
	assert_swap_refused "$tmp" "sha256 mismatch" "--swap refused mismatched sha256" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	printf 'bin_v1\n' > "${tmp}/bin/engine-synthesis"
	stamp_receipt "$tmp" >/dev/null
	assert_swap_refused "$tmp" "release_risk_gate.sh blocked promotion" "--swap refused missing review/verify receipts via release_risk_gate.sh" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	touch -d '+5 seconds' "${tmp}/src/main.v"
	assert_swap_refused "$tmp" "newer than bin/ artifacts" "--swap refused stale binary older than src/main.v" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	local rb_err=""
	rb_err="${tmp}/.rb_err"
	if snapshot_live_for_rollback "$tmp" "" 2>"$rb_err"; then
		printf '[FAIL] self-test snapshot_live_for_rollback unexpectedly succeeded with empty PID\n' >&2
		fail_cnt=$((fail_cnt + 1))
	elif grep -qF "live engine-synthesis PID not found" "$rb_err" && [[ ! -e "${tmp}/bin/.rollback/engine-synthesis" ]]; then
		printf '[PASS] self-test snapshot_live_for_rollback refused empty PID without touching .rollback\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test snapshot_live_for_rollback empty PID unexpected result: %s\n' "$(cat "$rb_err")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	if snapshot_live_for_rollback "$tmp" "99999999" 2>"$rb_err"; then
		printf '[FAIL] self-test snapshot_live_for_rollback unexpectedly succeeded with missing /proc PID\n' >&2
		fail_cnt=$((fail_cnt + 1))
	elif grep -qF "not readable; refusing unsafe rollback snapshot" "$rb_err" && [[ ! -e "${tmp}/bin/.rollback/engine-synthesis" ]]; then
		printf '[PASS] self-test snapshot_live_for_rollback refused unreadable /proc/<pid>/exe without touching .rollback\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test snapshot_live_for_rollback missing /proc PID unexpected result: %s\n' "$(cat "$rb_err")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	printf '=== promote_prod.sh self-test summary: PASS=%d FAIL=%d ===\n' "$pass_cnt" "$fail_cnt"
	(( fail_cnt == 0 ))
}

case "$MODE" in
	stamp) stamp_receipt "$REPO_ROOT" ;;
	swap) do_swap "$REPO_ROOT" ;;
	self_test) run_self_test ;;
esac
