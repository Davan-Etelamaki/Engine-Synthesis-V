#!/usr/bin/env bash
# Receipt-verified atomic warm-swap promoter for Engine-Synthesis-V production.
# Enforces flock serialization, mktemp + sync (fsync) + mv -Tf, content-hash
# freshness, cold readback verification, and {boot_id, start_ticks} PID identity.
# Pure bash + curl + jq + awk + sha256sum + flock + sync (ZERO python, ZERO sleep).
set -euo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE=""
CHECK_ONLY=0
DIFF_ONLY=0
MODEL_DIR=""
LOG_FILE=""
PID_FILE=""
LOCK_FILE=""
WK_SOCK=""
URL="http://127.0.0.1:8888"
EXTRA_ARGS=()
READY_TIMEOUT_TICKS=90
STOP_TIMEOUT_TICKS=40
LOCK_WAIT_SEC=10
WAIT_FD=""
LOCK_FD=""

usage() {
	cat <<'EOF'
Usage: promote_prod.sh (--stamp-receipt|--swap|--check|--diff|--self-test) [OPTIONS]
  --check              Read-only preflight check (zero flock/swap/restart)
  --diff               Print read-only SHA-256 diff vs receipt and live PID
  --repo PATH          Repository root (default: parent of scripts/)
  --model-dir PATH     Optional --model-dir passed to engine-synthesis
  --log PATH           Log file path for detached server output
  --pid-file PATH      PID file path for engine-synthesis
  --lock-file PATH     Lock file path for flock serialization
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
		--check) CHECK_ONLY=1; shift ;;
		--diff) DIFF_ONLY=1; shift ;;
		--self-test) MODE="self_test"; shift ;;
		--model-dir) MODEL_DIR="$2"; shift 2 ;;
		--log) LOG_FILE="$2"; shift 2 ;;
		--pid-file) PID_FILE="$2"; shift 2 ;;
		--lock-file) LOCK_FILE="$2"; shift 2 ;;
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
if (( CHECK_ONLY == 1 || DIFF_ONLY == 1 )); then
	if [[ "$MODE" == "swap" || "$MODE" == "stamp" ]]; then
		echo "ERROR: --check/--diff cannot be combined with --swap or --stamp-receipt" >&2
		exit 1
	fi
	if [[ -z "$MODE" ]]; then
		MODE="check"
	fi
fi
[[ -n "$MODE" ]] || { usage >&2; exit 2; }
[[ -n "$LOG_FILE" ]] || LOG_FILE="${REPO_ROOT}/bin/engine-synthesis.log"
[[ -n "$PID_FILE" ]] || PID_FILE="${REPO_ROOT}/bin/engine-synthesis.pid"
[[ -n "$LOCK_FILE" ]] || LOCK_FILE="${REPO_ROOT}/bin/.promote_prod.lock"
ID_FILE="${PID_FILE}.identity"

cleanup_fds() {
	local fd_rc=0
	if [[ -n "${WAIT_FD:-}" ]]; then
		eval "exec ${WAIT_FD}>&-" 2>/dev/null || fd_rc=$?
		: "${fd_rc}"
		WAIT_FD=""
	fi
	if [[ -n "${LOCK_FD:-}" ]]; then
		fd_rc=0
		eval "exec ${LOCK_FD}>&-" 2>/dev/null || fd_rc=$?
		: "${fd_rc}"
		LOCK_FD=""
	fi
}
trap cleanup_fds EXIT

wait_tick() {
	if [[ -z "${WAIT_FD:-}" ]]; then
		local fifo
		fifo="$(mktemp -u /tmp/esv_promote_tick_XXXXXX)"
		mkfifo "$fifo"
		exec {WAIT_FD}<>"$fifo"
		rm -f "$fifo"
	fi
	local r_rc=0
	read -r -t "$1" -u "$WAIT_FD" _ >/dev/null 2>&1 || r_rc=$?
	: "${r_rc}"
}

acquire_promote_lock() {
	local lock_path="$1"
	mkdir -p "$(dirname "$lock_path")"
	exec {LOCK_FD}>"$lock_path"
	if ! flock -x -w "$LOCK_WAIT_SEC" "$LOCK_FD"; then
		echo "ERROR: failed to acquire flock on ${lock_path} within ${LOCK_WAIT_SEC}s" >&2
		return 1
	fi
}

release_promote_lock() {
	local fd_rc=0
	if [[ -n "${LOCK_FD:-}" ]]; then
		eval "exec ${LOCK_FD}>&-" 2>/dev/null || fd_rc=$?
		: "${fd_rc}"
		LOCK_FD=""
	fi
}

sha256_file() {
	local path="$1" out=""
	out="$(sha256sum "$path")" || return 1
	printf '%s\n' "${out%% *}"
}

# Atomically install file from src -> dst using mktemp + sync (fsync) + mv -Tf + dir sync + cold readback.
atomic_copy_verified() {
	local src="$1" dst="$2" mode="${3:-}"
	local dst_dir tmp_file src_sha dst_sha
	dst_dir="$(dirname "$dst")"
	mkdir -p "$dst_dir"
	src_sha="$(sha256_file "$src")" || { echo "ERROR: failed to hash source ${src}" >&2; return 1; }
	tmp_file="$(mktemp "${dst}.tmp.XXXXXX")"
	if ! cp -f "$src" "$tmp_file"; then
		rm -f "$tmp_file"
		echo "ERROR: copy failed ${src} -> ${tmp_file}" >&2
		return 1
	fi
	if [[ -n "$mode" ]]; then
		chmod "$mode" "$tmp_file" || { rm -f "$tmp_file"; return 1; }
	fi
	sync "$tmp_file" || { rm -f "$tmp_file"; echo "ERROR: fsync failed on ${tmp_file}" >&2; return 1; }
	if ! mv -Tf "$tmp_file" "$dst"; then
		rm -f "$tmp_file"
		echo "ERROR: atomic mv -Tf failed ${tmp_file} -> ${dst}" >&2
		return 1
	fi
	sync "$dst_dir" || { echo "ERROR: fsync failed on directory ${dst_dir}" >&2; return 1; }
	dst_sha="$(sha256_file "$dst")" || { echo "ERROR: cold readback hash failed on ${dst}" >&2; return 1; }
	if [[ "$dst_sha" != "$src_sha" ]]; then
		echo "ERROR: cold readback sha256 mismatch on ${dst} (expected=${src_sha}, got=${dst_sha})" >&2
		return 1
	fi
	printf '%s\n' "$dst_sha"
}

atomic_write_text_verified() {
	local dst="$1" mode="$2" content="$3"
	local dst_dir tmp_file exp_sha dst_sha
	dst_dir="$(dirname "$dst")"
	mkdir -p "$dst_dir"
	tmp_file="$(mktemp "${dst}.tmp.XXXXXX")"
	if ! printf '%s' "$content" > "$tmp_file"; then
		rm -f "$tmp_file"
		echo "ERROR: write failed on ${tmp_file}" >&2
		return 1
	fi
	if [[ -n "$mode" ]]; then
		chmod "$mode" "$tmp_file" || { rm -f "$tmp_file"; return 1; }
	fi
	exp_sha="$(sha256_file "$tmp_file")" || { rm -f "$tmp_file"; return 1; }
	sync "$tmp_file" || { rm -f "$tmp_file"; echo "ERROR: fsync failed on ${tmp_file}" >&2; return 1; }
	if ! mv -Tf "$tmp_file" "$dst"; then
		rm -f "$tmp_file"
		echo "ERROR: atomic mv -Tf failed ${tmp_file} -> ${dst}" >&2
		return 1
	fi
	sync "$dst_dir" || { echo "ERROR: fsync failed on directory ${dst_dir}" >&2; return 1; }
	dst_sha="$(sha256_file "$dst")" || { echo "ERROR: cold readback hash failed on ${dst}" >&2; return 1; }
	if [[ "$dst_sha" != "$exp_sha" ]]; then
		echo "ERROR: cold readback sha256 mismatch on ${dst} (expected=${exp_sha}, got=${dst_sha})" >&2
		return 1
	fi
}

read_boot_id() {
	local bid=""
	[[ -r /proc/sys/kernel/random/boot_id ]] || return 1
	read -r bid < /proc/sys/kernel/random/boot_id || return 1
	[[ -n "$bid" ]] || return 1
	printf '%s\n' "$bid"
}

read_proc_start_ticks() {
	local pid="$1" stat_line="" rest="" ticks=""
	[[ "$pid" =~ ^[0-9]+$ && -r "/proc/${pid}/stat" ]] || return 1
	IFS= read -r stat_line < "/proc/${pid}/stat" || return 1
	rest="${stat_line##*) }"
	[[ "$rest" != "$stat_line" ]] || return 1
	ticks="$(awk '{ print $20 }' <<< "$rest")" || return 1
	[[ "$ticks" =~ ^[0-9]+$ ]] || return 1
	printf '%s\n' "$ticks"
}

read_proc_sid_ppid() {
	local pid="$1" stat_line="" rest=""
	[[ "$pid" =~ ^[0-9]+$ && -r "/proc/${pid}/stat" ]] || return 1
	IFS= read -r stat_line < "/proc/${pid}/stat" || return 1
	rest="${stat_line##*) }"
	[[ "$rest" != "$stat_line" ]] || return 1
	awk '{ print $2 " " $3 }' <<< "$rest"
}

write_pid_identity() {
	local pid="$1" bid="" ticks=""
	bid="$(read_boot_id)" || { echo "ERROR: cannot read boot_id" >&2; return 1; }
	ticks="$(read_proc_start_ticks "$pid")" || { echo "ERROR: cannot read start_ticks for PID ${pid}" >&2; return 1; }
	atomic_write_text_verified "$ID_FILE" "0644" "$(printf 'pid=%s\nboot_id=%s\nstart_ticks=%s\n' "$pid" "$bid" "$ticks"; printf '\n')"
}

verify_pid_identity() {
	local pid="$1" exp_boot="$2" exp_ticks="$3"
	local cur_boot="" cur_ticks=""
	[[ "$pid" =~ ^[0-9]+$ && -n "$exp_boot" && "$exp_ticks" =~ ^[0-9]+$ ]] || return 1
	cur_boot="$(read_boot_id)" || return 1
	cur_ticks="$(read_proc_start_ticks "$pid")" || return 1
	[[ "$cur_boot" == "$exp_boot" && "$cur_ticks" == "$exp_ticks" ]]
}

read_identity_file() {
	local id_path="$1" k="" v=""
	_ID_PID=""
	_ID_BOOT=""
	_ID_TICKS=""
	[[ -r "$id_path" ]] || return 1
	while IFS='=' read -r k v || [[ -n "${k:-}" ]]; do
		case "$k" in
			pid) _ID_PID="$v" ;;
			boot_id) _ID_BOOT="$v" ;;
			start_ticks) _ID_TICKS="$v" ;;
		esac
	done < "$id_path"
	[[ "${_ID_PID}" =~ ^[0-9]+$ && -n "${_ID_BOOT}" && "${_ID_TICKS}" =~ ^[0-9]+$ ]]
}

snapshot_dmesg_xids() {
	local out=""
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
	local repo="$1" newer=""
	local eng="${repo}/bin/engine-synthesis" lib="${repo}/bin/libes_kernels.so"
	if [[ -d "${repo}/src" ]]; then
		newer="$(find "${repo}/src" -type f ! -name '*_test.v' ! -name '*_gpu_test.v' ! -name '*_gpu_integration_test.v' -newer "$eng" -print -quit)"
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
	local repo="$1" receipt="${1}/.build_gate.receipt" eng_sha="" lib_sha="" ts="" body=""
	acquire_promote_lock "$LOCK_FILE"
	trap 'release_promote_lock; trap - RETURN' RETURN
	verify_artifacts_exist "$repo"
	verify_sources_not_newer "$repo"
	eng_sha="$(sha256_file "${repo}/bin/engine-synthesis")"
	lib_sha="$(sha256_file "${repo}/bin/libes_kernels.so")"
	ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	body="$(printf 'engine_sha256=%s\nkernels_sha256=%s\nstamped_at_utc=%s\n' "$eng_sha" "$lib_sha" "$ts")"
	atomic_write_text_verified "$receipt" "0644" "${body}"$'\n'
	printf '[OK] stamped %s (engine=%s kernels=%s at=%s)\n' "$receipt" "$eng_sha" "$lib_sha" "$ts"
}

verify_receipt_and_freshness() {
	local repo="$1" receipt="${1}/.build_gate.receipt" rec_eng="" rec_lib="" k="" v="" cur_eng="" cur_lib=""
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
	cur_eng="$(sha256_file "${repo}/bin/engine-synthesis")"
	cur_lib="$(sha256_file "${repo}/bin/libes_kernels.so")"
	[[ "$cur_eng" == "$rec_eng" ]] || { echo "ERROR: engine-synthesis sha256 mismatch (receipt=${rec_eng}, current=${cur_eng})" >&2; return 1; }
	[[ "$cur_lib" == "$rec_lib" ]] || { echo "ERROR: libes_kernels.so sha256 mismatch (receipt=${rec_lib}, current=${cur_lib})" >&2; return 1; }
	verify_sources_not_newer "$repo"
}

find_live_engine_pid() {
	local port="$1" p="" cmd="" dir="" tr_rc=0
	if [[ -f "$PID_FILE" && -r "$PID_FILE" ]]; then
		p="$(tr -d '[:space:]' < "$PID_FILE")" || tr_rc=$?
		if (( tr_rc == 0 )) && [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null && [[ -r "/proc/${p}/cmdline" ]]; then
			if [[ -f "$ID_FILE" ]]; then
				if ! read_identity_file "$ID_FILE" || [[ "$_ID_PID" != "$p" ]] || ! verify_pid_identity "$p" "$_ID_BOOT" "$_ID_TICKS"; then
					echo "ERROR: PID identity mismatch for PID ${p} in ${ID_FILE}; refusing stale/reused PID" >&2
					return 2
				fi
			fi
			cmd=""
			tr_rc=0
			cmd="$(tr '\0' ' ' < "/proc/${p}/cmdline")" || tr_rc=$?
			if (( tr_rc == 0 )) && [[ "$cmd" == *"engine-synthesis"* && "$cmd" != *"weight-keeper"* ]]; then
				printf '%s\n' "$p"
				return 0
			fi
		fi
	fi
	for dir in /proc/[0-9]*; do
		p="${dir#/proc/}"
		[[ -r "${dir}/cmdline" ]] || continue
		tr_rc=0
		cmd="$(tr '\0' ' ' < "${dir}/cmdline" 2>/dev/null)" || tr_rc=$?
		(( tr_rc == 0 )) || continue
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
	local map_info="" map_range="" map_deleted="0" mapped_lib="" map_file="" awk_rc=0
	local eng_sha="" lib_sha=""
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
	}' "/proc/${live_pid}/maps")" || awk_rc=$?
	if (( awk_rc != 0 )); then
		echo "ERROR: awk failed (rc=${awk_rc}) reading /proc/${live_pid}/maps" >&2
		return 1
	fi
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
	eng_sha="$(atomic_copy_verified "$src_eng" "${rb_dir}/engine-synthesis" "0755")"
	lib_sha="$(atomic_copy_verified "$src_lib" "${rb_dir}/libes_kernels.so" "0644")"
	printf '[OK] snapshotted live artifacts to %s (eng_sha=%s lib_sha=%s)\n' "$rb_dir" "$eng_sha" "$lib_sha"
}

stop_engine_pid() {
	local pid="$1" exp_boot="${2:-}" exp_ticks="${3:-}" i k_rc=0
	[[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 0
	if [[ -n "$exp_boot" && -n "$exp_ticks" ]]; then
		if ! verify_pid_identity "$pid" "$exp_boot" "$exp_ticks"; then
			echo "ERROR: refusing to signal PID ${pid}; {boot_id, start_ticks} identity changed" >&2
			return 1
		fi
	fi
	kill -TERM "$pid" 2>/dev/null || k_rc=$?
	if (( k_rc != 0 )) && kill -0 "$pid" 2>/dev/null; then
		echo "ERROR: failed to SIGTERM PID ${pid} (rc=${k_rc})" >&2
		return 1
	fi
	for (( i = 0; i < STOP_TIMEOUT_TICKS; i++ )); do
		kill -0 "$pid" 2>/dev/null || return 0
		wait_tick 0.5
	done
	if [[ -n "$exp_boot" && -n "$exp_ticks" ]]; then
		if ! verify_pid_identity "$pid" "$exp_boot" "$exp_ticks"; then
			echo "ERROR: refusing to SIGKILL PID ${pid}; {boot_id, start_ticks} identity changed" >&2
			return 1
		fi
	fi
	echo "WARN: PID ${pid} did not exit after SIGTERM; sending SIGKILL" >&2
	k_rc=0
	kill -KILL "$pid" 2>/dev/null || k_rc=$?
	if (( k_rc != 0 )) && kill -0 "$pid" 2>/dev/null; then
		echo "ERROR: failed to SIGKILL PID ${pid} (rc=${k_rc})" >&2
		return 1
	fi
	for (( i = 0; i < 10; i++ )); do
		kill -0 "$pid" 2>/dev/null || return 0
		wait_tick 0.5
	done
	echo "ERROR: PID ${pid} refused to exit" >&2
	return 1
}

launch_engine() {
	local repo="$1" args=(--weight-keeper-sock "$WK_SOCK") child_pid="" sid_ppid="" ppid="" sid="" d_rc=0
	[[ -n "$MODEL_DIR" ]] && args+=(--model-dir "$MODEL_DIR")
	(( ${#EXTRA_ARGS[@]} > 0 )) && args+=("${EXTRA_ARGS[@]}")
	mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
	(
		cd "$repo"
		setsid nohup "${repo}/bin/engine-synthesis" "${args[@]}" </dev/null >>"$LOG_FILE" 2>&1 &
		child_pid=$!
		disown "$child_pid" 2>/dev/null || d_rc=$?
		: "${d_rc}"
		atomic_write_text_verified "$PID_FILE" "0644" "${child_pid}"$'\n'
	)
	child_pid="$(tr -d '[:space:]' < "$PID_FILE")"
	wait_tick 0.1
	if kill -0 "$child_pid" 2>/dev/null; then
		write_pid_identity "$child_pid"
		if sid_ppid="$(read_proc_sid_ppid "$child_pid")"; then
			read -r ppid sid <<< "$sid_ppid"
			if [[ "$sid" != "$child_pid" && "$ppid" != "1" ]]; then
				echo "WARN: launched PID ${child_pid} has ppid=${ppid} sid=${sid} (expected SID==PID or PPID==1)" >&2
			fi
		fi
	fi
	printf '%s\n' "$child_pid"
}

wait_for_health() {
	local pid="$1" i code="" c_rc=0
	for (( i = 0; i < READY_TIMEOUT_TICKS; i++ )); do
		if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
			echo "ERROR: engine-synthesis PID ${pid} exited before /health became ready" >&2
			return 1
		fi
		c_rc=0
		code="$(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' "${URL}/health" 2>/dev/null)" || c_rc=$?
		if (( c_rc != 0 )); then
			code="000"
		fi
		[[ "$code" == "200" ]] && return 0
		wait_tick 1
	done
	echo "ERROR: timed out waiting for ${URL}/health 200" >&2
	return 1
}

rollback_and_restart() {
	local repo="$1" new_pid="$2" new_boot="${3:-}" new_ticks="${4:-}" rb_dir="${1}/bin/.rollback" rb_pid=""
	echo "ERROR: promotion failed; rolling back from ${rb_dir}" >&2
	if ! stop_engine_pid "$new_pid" "$new_boot" "$new_ticks"; then
		echo "ERROR: failed stopping promoted PID ${new_pid} during rollback" >&2
	fi
	atomic_copy_verified "${rb_dir}/engine-synthesis" "${repo}/bin/engine-synthesis" "0755" >/dev/null
	atomic_copy_verified "${rb_dir}/libes_kernels.so" "${repo}/bin/libes_kernels.so" "0644" >/dev/null
	rb_pid="$(launch_engine "$repo")"
	if wait_for_health "$rb_pid"; then
		echo "[ROLLBACK] previous binary restored and /health=200 (pid=${rb_pid})" >&2
	else
		echo "ERROR: rollback binary failed to reach /health=200 (pid=${rb_pid})" >&2
		return 1
	fi
}

do_check_diff() {
	local repo="$1" receipt="${1}/.build_gate.receipt" port=""
	local eng="${repo}/bin/engine-synthesis" lib="${repo}/bin/libes_kernels.so"
	local rec_eng="" rec_lib="" cur_eng="" cur_lib="" live_pid="" live_exe_sha="" k="" v=""
	local rc=0 find_rc=0 risk_gate=""
	printf '[DRY-RUN] read-only promotion preview for %s (zero lock/swap/restart)\n' "$repo"
	if ! verify_artifacts_exist "$repo"; then
		rc=1
	else
		cur_eng="$(sha256_file "$eng")"
		cur_lib="$(sha256_file "$lib")"
	fi
	if [[ -f "$receipt" && -r "$receipt" ]]; then
		while IFS='=' read -r k v || [[ -n "${k:-}" ]]; do
			case "$k" in
				engine_sha256) rec_eng="$v" ;;
				kernels_sha256) rec_lib="$v" ;;
			esac
		done < "$receipt"
	else
		printf '[DIFF] missing receipt: %s\n' "$receipt"
		rc=1
	fi
	if (( DIFF_ONLY == 1 )); then
		printf '%s\n' "--- receipt (${receipt})" "+++ candidate (${repo}/bin)"
		printf '%s\n' "- engine_sha256=${rec_eng:-<missing>}" "+ engine_sha256=${cur_eng:-<missing>}"
		printf '%s\n' "- kernels_sha256=${rec_lib:-<missing>}" "+ kernels_sha256=${cur_lib:-<missing>}"
	fi
	if [[ -n "$cur_eng" && "$cur_eng" != "$rec_eng" ]]; then
		printf '[FAIL] engine-synthesis sha256 differs from receipt\n'
		rc=1
	fi
	if [[ -n "$cur_lib" && "$cur_lib" != "$rec_lib" ]]; then
		printf '[FAIL] libes_kernels.so sha256 differs from receipt\n'
		rc=1
	fi
	if ! verify_sources_not_newer "$repo"; then
		rc=1
	fi
	port="$(url_port "$URL")"
	local pid_err="" gate_out="" gate_rc=0
	pid_err="$(mktemp /tmp/esv_promote_piderr_XXXXXX)"
	live_pid="$(find_live_engine_pid "$port" 2>"$pid_err")" || find_rc=$?
	if (( find_rc == 2 )); then
		printf '[FAIL] PID identity mismatch: %s\n' "$(cat "$pid_err")" >&2
		rc=1
	elif (( find_rc == 0 )) && [[ -n "$live_pid" && -r "/proc/${live_pid}/exe" ]]; then
		live_exe_sha="$(sha256_file "/proc/${live_pid}/exe" 2>/dev/null)" || live_exe_sha="<unreadable>"
		if (( DIFF_ONLY == 1 )); then
			printf '%s\n' "- live_pid=${live_pid} exe_sha256=${live_exe_sha}"
			if [[ -n "$cur_eng" && "$live_exe_sha" == "$cur_eng" ]]; then
				printf '[INFO] live binary matches candidate (no binary delta)\n'
			else
				printf '[INFO] live binary differs from candidate (swap would update exe)\n'
			fi
		fi
	elif (( DIFF_ONLY == 1 )); then
		printf '[INFO] live_pid=none (no live engine-synthesis detected for port %s)\n' "$port"
	fi
	rm -f "$pid_err"
	risk_gate="${repo}/scripts/gates/release_integrity/release_risk_gate.sh"
	[[ -f "$risk_gate" ]] || risk_gate="${SCRIPT_DIR}/gates/release_integrity/release_risk_gate.sh"
	if [[ ! -f "$risk_gate" ]]; then
		printf '[FAIL] missing release_risk_gate.sh (%s)\n' "$risk_gate" >&2
		rc=1
	else
		gate_out="$(bash "$risk_gate" --repo "$repo" 2>&1)" || gate_rc=$?
		if (( gate_rc != 0 )); then
			printf '[FAIL] release_risk_gate.sh would block promotion (rc=%d): %s\n' "$gate_rc" "$gate_out" >&2
			rc=1
		fi
	fi
	if (( rc == 0 )); then
		printf '[OK] dry-run check passed (no service modified)\n'
	fi
	return "$rc"
}

do_swap() {
	local repo="$1" port="" live_pid="" live_boot="" live_ticks="" xid_before="" xid_after="" new_pid="" new_boot="" new_ticks="" verifier="" risk_gate="" new_xids=0 find_rc=0
	acquire_promote_lock "$LOCK_FILE"
	trap 'release_promote_lock; trap - RETURN' RETURN
	verify_receipt_and_freshness "$repo"
	risk_gate="${repo}/scripts/gates/release_integrity/release_risk_gate.sh"
	[[ -f "$risk_gate" ]] || risk_gate="${SCRIPT_DIR}/gates/release_integrity/release_risk_gate.sh"
	[[ -f "$risk_gate" ]] || { echo "ERROR: missing release_risk_gate.sh (${risk_gate})" >&2; return 1; }
	bash "$risk_gate" --repo "$repo" || { echo "ERROR: release_risk_gate.sh blocked promotion" >&2; return 1; }
	[[ -n "$WK_SOCK" && -S "$WK_SOCK" ]] || { echo "ERROR: --wk-sock must point to an existing UNIX socket (got '${WK_SOCK}')" >&2; return 1; }
	port="$(url_port "$URL")"
	live_pid="$(find_live_engine_pid "$port")" || find_rc=$?
	if (( find_rc != 0 )); then
		echo "ERROR: live engine-synthesis PID not found or identity invalid for port ${port}; refusing unsafe swap/rollback snapshot" >&2
		return 1
	fi
	live_boot="$(read_boot_id)"
	live_ticks="$(read_proc_start_ticks "$live_pid")"
	verify_pid_identity "$live_pid" "$live_boot" "$live_ticks" || { echo "ERROR: live PID ${live_pid} identity changed before snapshot" >&2; return 1; }
	snapshot_live_for_rollback "$repo" "$live_pid"
	xid_before="$(snapshot_dmesg_xids)"
	printf '[SWAP] stopping old engine-synthesis pid=%s (weight-keeper untouched)\n' "$live_pid"
	stop_engine_pid "$live_pid" "$live_boot" "$live_ticks"
	new_pid="$(launch_engine "$repo")"
	new_boot="$(read_boot_id)"
	new_ticks="$(read_proc_start_ticks "$new_pid" 2>/dev/null)" || new_ticks=""
	printf '[SWAP] launched new engine-synthesis pid=%s\n' "$new_pid"
	wait_for_health "$new_pid" || { rollback_and_restart "$repo" "$new_pid" "$new_boot" "$new_ticks"; return 1; }
	verifier="${repo}/scripts/e2e_verify.sh"
	[[ -f "$verifier" ]] || verifier="${SCRIPT_DIR}/e2e_verify.sh"
	bash "$verifier" --url "$URL" --prod-matrix || { rollback_and_restart "$repo" "$new_pid" "$new_boot" "$new_ticks"; return 1; }
	xid_after="$(snapshot_dmesg_xids)"
	if [[ "$xid_before" != "unavailable" && "$xid_after" != "unavailable" ]]; then
		new_xids=$((xid_after - xid_before))
		if (( new_xids > 0 )); then
			echo "ERROR: detected ${new_xids} new NVIDIA Xid events during promotion" >&2
			rollback_and_restart "$repo" "$new_pid" "$new_boot" "$new_ticks"
			return 1
		fi
		printf '[OK] promotion succeeded (pid=%s, new_xids=0)\n' "$new_pid"
	else
		printf '[OK] promotion succeeded (pid=%s, xid_check=unavailable)\n' "$new_pid"
	fi
}

assert_swap_refused() {
	local repo="$1" expect_msg="$2" label="$3" err_f="${1}/.selftest_err"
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
	local tmp="" pass_cnt=0 fail_cnt=0 rb_err="" lock_err="" id_err=""
	tmp="$(mktemp -d /tmp/esv_promote_selftest_XXXXXX)"
	trap 'rm -rf "$tmp"; cleanup_fds' RETURN
	mkdir -p "${tmp}/bin" "${tmp}/src" "${tmp}/kernels"
	printf 'src_v1\n' > "${tmp}/src/main.v"
	printf 'ker_v1\n' > "${tmp}/kernels/op.cu"
	touch -d '10 seconds ago' "${tmp}/src/main.v" "${tmp}/kernels/op.cu"
	printf 'bin_v1\n' > "${tmp}/bin/engine-synthesis"
	printf 'lib_v1\n' > "${tmp}/bin/libes_kernels.so"
	chmod +x "${tmp}/bin/engine-synthesis"
	LOCK_FILE="${tmp}/bin/.promote_prod.lock"
	PID_FILE="${tmp}/bin/engine-synthesis.pid"
	ID_FILE="${PID_FILE}.identity"

	assert_swap_refused "$tmp" "missing ${tmp}/.build_gate.receipt" "--swap refused missing .build_gate.receipt" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	if stamp_receipt "$tmp" >/dev/null && verify_receipt_and_freshness "$tmp"; then
		printf '[PASS] self-test --stamp-receipt + atomic fsync/readback verification passed\n'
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
	touch -d '+5 seconds' "${tmp}/src/unit_only_test.v" "${tmp}/src/unit_only_gpu_test.v" "${tmp}/src/unit_only_gpu_integration_test.v"
	if verify_sources_not_newer "$tmp"; then
		printf '[PASS] self-test verify_sources_not_newer ignored newer src/*_test.v, *_gpu_test.v, *_gpu_integration_test.v\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test verify_sources_not_newer rejected newer src test file\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	touch -d '+5 seconds' "${tmp}/src/main.v"
	assert_swap_refused "$tmp" "newer than bin/ artifacts" "--swap refused stale binary older than src/main.v" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	touch -d '10 seconds ago' "${tmp}/src/main.v"
	touch -d '+5 seconds' "${tmp}/kernels/op_test.cu"
	assert_swap_refused "$tmp" "newer than bin/ artifacts" "--swap refused stale binary older than kernels/op_test.cu" && pass_cnt=$((pass_cnt + 1)) || fail_cnt=$((fail_cnt + 1))
	rm -f "${tmp}/kernels/op_test.cu" "${tmp}/src/unit_only_test.v" "${tmp}/src/unit_only_gpu_test.v" "${tmp}/src/unit_only_gpu_integration_test.v"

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

	# flock contention refusal (0s wait against active lock holder).
	lock_err="${tmp}/.lock_err"
	local hold_pid=""
	flock -x "${LOCK_FILE}" -c 'read -r _' < <(wait_tick 2; printf 'done\n') &
	hold_pid=$!
	wait_tick 0.2
	if bash -c 'LOCK_WAIT_SEC=1; exec 9>"$1"; flock -x -w 0 9' _ "$LOCK_FILE" 2>"$lock_err"; then
		printf '[FAIL] self-test flock contention unexpectedly acquired lock\n' >&2
		fail_cnt=$((fail_cnt + 1))
	else
		printf '[PASS] self-test flock contention refused concurrent access\n'
		pass_cnt=$((pass_cnt + 1))
	fi
	wait "$hold_pid"

	# Atomic copy + cold readback verification.
	local dst_bin="${tmp}/bin/atomic_copy_check"
	if atomic_copy_verified "${tmp}/bin/engine-synthesis" "$dst_bin" "0755" >/dev/null && [[ -x "$dst_bin" ]]; then
		printf '[PASS] self-test atomic_copy_verified (mktemp + sync + mv -Tf + cold readback)\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test atomic_copy_verified failed\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# {boot_id, start_ticks} identity verification: self passes, mismatched boot_id/ticks refused.
	id_err="${tmp}/.id_err"
	local my_bid="" my_ticks=""
	my_bid="$(read_boot_id)"
	my_ticks="$(read_proc_start_ticks "$$")"
	if verify_pid_identity "$$" "$my_bid" "$my_ticks" && ! verify_pid_identity "$$" "00000000-0000-0000-0000-000000000000" "$my_ticks" && ! verify_pid_identity "$$" "$my_bid" "$((my_ticks + 99999))"; then
		printf '[PASS] self-test {boot_id, start_ticks} identity match + mismatch refusal\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test {boot_id, start_ticks} identity check failed\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	printf '%s\n' "$$" > "$PID_FILE"
	printf 'pid=%s\nboot_id=00000000-0000-0000-0000-000000000000\nstart_ticks=%s\n' "$$" "$my_ticks" > "$ID_FILE"
	if find_live_engine_pid 8888 >/dev/null 2>"$id_err"; then
		printf '[FAIL] self-test find_live_engine_pid accepted mismatched boot_id\n' >&2
		fail_cnt=$((fail_cnt + 1))
	elif grep -qF "PID identity mismatch" "$id_err"; then
		printf '[PASS] self-test find_live_engine_pid refused stale/reused PID identity\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test find_live_engine_pid unexpected error: %s\n' "$(cat "$id_err")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# --check/--diff conflicts, missing/mismatched receipt (rc=1), PID identity mismatch (rc=1), and valid dry-run (rc=0).
	local dry_out="" dry_rc=0
	if bash "${BASH_SOURCE[0]}" --repo "$tmp" --check --swap >/dev/null 2>&1; then
		printf '[FAIL] self-test --check --swap conflict unexpectedly succeeded\n' >&2
		fail_cnt=$((fail_cnt + 1))
	else
		printf '[PASS] self-test --check --swap refused conflicting flags\n'
		pass_cnt=$((pass_cnt + 1))
	fi
	dry_out="$(bash "${BASH_SOURCE[0]}" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 1 )) && grep -qF '[DRY-RUN] read-only promotion preview' <<< "$dry_out" && grep -qF '[FAIL] PID identity mismatch' <<< "$dry_out" && [[ ! -e "${tmp}/bin/.rollback" ]]; then
		printf '[PASS] self-test --check --diff failed closed (rc=1) on PID identity mismatch\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff mismatch test unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	rm -f "$PID_FILE" "$ID_FILE" "${tmp}/.build_gate.receipt"
	dry_rc=0
	dry_out="$(bash "${BASH_SOURCE[0]}" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 1 )) && grep -qF '[DIFF] missing receipt:' <<< "$dry_out"; then
		printf '[PASS] self-test --check --diff failed closed (rc=1) on missing receipt\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff missing receipt unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	stamp_receipt "$tmp" >/dev/null
	mkdir -p "${tmp}/scripts/gates/release_integrity"
	printf '#!/usr/bin/env bash\nexit 0\n' > "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh"
	chmod +x "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh"
	dry_rc=0
	dry_out="$(bash "${BASH_SOURCE[0]}" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 0 )) && grep -qF '[OK] dry-run check passed' <<< "$dry_out" && grep -qF 'engine_sha256=' <<< "$dry_out"; then
		printf '[PASS] self-test --check --diff passed (rc=0) on valid receipt\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff valid receipt unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	printf '=== promote_prod.sh self-test summary: PASS=%d FAIL=%d ===\n' "$pass_cnt" "$fail_cnt"
	(( fail_cnt == 0 ))
}

case "$MODE" in
	stamp) stamp_receipt "$REPO_ROOT" ;;
	check) do_check_diff "$REPO_ROOT" ;;
	swap) do_swap "$REPO_ROOT" ;;
	self_test) run_self_test ;;
esac
