# Systemd --user validation and transactional rollback metadata helpers for scripts/promote_prod.sh.
# Sourced by scripts/promote_prod.sh (do not execute directly).

is_regular_readable_file() {
	local p="$1"
	[[ ! -L "$p" && -f "$p" && -r "$p" ]]
}

is_real_dir() {
	local d="$1"
	[[ ! -L "$d" && -d "$d" ]]
}

validate_systemd_unit_name() {
	local unit="$1"
	if [[ -z "$unit" || ! "$unit" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*\.service$ ]]; then
		echo "ERROR: invalid --systemd-unit '${unit}' (expected ^[A-Za-z0-9][A-Za-z0-9_.@-]*.service)" >&2
		return 2
	fi
	if [[ "$unit" == *weight-keeper* ]]; then
		echo "ERROR: refusing weight-keeper unit '${unit}' (never managed by promote_prod.sh)" >&2
		return 2
	fi
	if [[ "$unit" != engine-synthesis-*.service ]]; then
		echo "ERROR: refusing unrelated unit '${unit}' (expected engine-synthesis-*.service)" >&2
		return 2
	fi
	return 0
}

verify_engine_pid_cmdline() {
	local pid="$1" port="${2:-}" require_port="${3:-0}"
	local -a argv=()
	[[ "$pid" =~ ^[0-9]+$ && -r "/proc/${pid}/cmdline" ]] || return 1
	mapfile -d '' -t argv < "/proc/${pid}/cmdline" 2>/dev/null || return 1
	(( ${#argv[@]} > 0 )) || return 1
	local base="${argv[0]##*/}"
	# Match exact executable basename and reject weight-keeper binaries / unrelated commands.
	if [[ "$base" != "engine-synthesis" || "$base" == *weight-keeper* ]]; then
		return 1
	fi
	local i=1 tok="" val="" seen_port="" addr_port=""
	while (( i < ${#argv[@]} )); do
		tok="${argv[i]}"
		case "$tok" in
			--weight-keeper|--weight-keeper-mode|--weight-keeper=*)
				return 1
				;;
			--port)
				if (( i + 1 < ${#argv[@]} )); then
					seen_port="${argv[i + 1]}"
					i=$((i + 2))
					continue
				fi
				return 1
				;;
			--port=*)
				seen_port="${tok#--port=}"
				;;
			--listen|--addr)
				if (( i + 1 < ${#argv[@]} )); then
					val="${argv[i + 1]}"
					[[ "$val" == *:* ]] && addr_port="${val##*:}"
					i=$((i + 2))
					continue
				fi
				return 1
				;;
			--listen=*|--addr=*)
				val="${tok#*=}"
				[[ "$val" == *:* ]] && addr_port="${val##*:}"
				;;
		esac
		i=$((i + 1))
	done
	if [[ -n "$port" ]]; then
		[[ "$port" =~ ^[0-9]+$ ]] || return 1
		local eff_port="${seen_port:-$addr_port}"
		if (( require_port == 1 )); then
			[[ "$eff_port" == "$port" ]] || return 1
		elif [[ -n "$eff_port" && "$eff_port" != "$port" ]]; then
			return 1
		fi
	fi
	return 0
}

detect_systemd_unit() {
	local unit="${DEFAULT_SYSTEMD_UNIT}" load_state="" rc=0
	if (( ${SYSTEMD_UNIT_SET:-0} == 1 )); then
		unit="${SYSTEMD_UNIT}"
		validate_systemd_unit_name "$unit" || return 2
		if ! command -v systemctl >/dev/null 2>&1; then
			echo "ERROR: systemctl not found for --systemd-unit ${unit}" >&2
			return 2
		fi
		load_state="$(systemctl --user show -p LoadState --value -- "$unit" 2>&1)" || rc=$?
		if (( rc != 0 )); then
			echo "ERROR: systemctl --user show failed for ${unit} (rc=${rc})" >&2
			return 2
		fi
		if [[ "$load_state" != "loaded" ]]; then
			echo "ERROR: systemd --user unit ${unit} LoadState=${load_state:-empty} (expected loaded)" >&2
			return 2
		fi
		if ! systemctl --user is-active --quiet -- "$unit" 2>/dev/null; then
			echo "ERROR: systemd --user unit ${unit} is loaded but not active" >&2
			return 2
		fi
		printf '%s\n' "$unit"
		return 0
	fi
	if ! command -v systemctl >/dev/null 2>&1; then
		return 1
	fi
	load_state="$(systemctl --user show -p LoadState --value -- "$unit" 2>&1)" || rc=$?
	if (( rc != 0 )); then
		echo "ERROR: systemctl --user failed inspecting ${unit} (rc=${rc}); refusing unsafe non-systemd fallback" >&2
		return 2
	fi
	case "$load_state" in
		not-found)
			return 1
			;;
		loaded)
			if ! systemctl --user is-active --quiet -- "$unit" 2>/dev/null; then
				echo "ERROR: managed systemd --user unit ${unit} is loaded but not active (refusing setsid nohup bypass)" >&2
				return 2
			fi
			printf '%s\n' "$unit"
			return 0
			;;
		*)
			echo "ERROR: managed systemd --user unit ${unit} has unexpected LoadState=${load_state:-empty}" >&2
			return 2
			;;
	esac
}

systemd_unit_main_pid() {
	local unit="$1" port="${2:-}" mpid="" rc=0
	validate_systemd_unit_name "$unit" || return 1
	mpid="$(systemctl --user show -p MainPID --value -- "$unit" 2>/dev/null)" || rc=$?
	if (( rc != 0 )) || [[ ! "$mpid" =~ ^[0-9]+$ ]] || (( mpid <= 0 )); then
		return 1
	fi
	kill -0 "$mpid" 2>/dev/null || return 1
	verify_engine_pid_cmdline "$mpid" "$port" || return 1
	printf '%s\n' "$mpid"
}

wait_for_systemd_main_pid() {
	local unit="$1" old_pid="${2:-}" port="${3:-}" i mpid=""
	for (( i = 0; i < READY_TIMEOUT_TICKS; i++ )); do
		if mpid="$(systemd_unit_main_pid "$unit" "$port")"; then
			if [[ -z "$old_pid" || "$mpid" != "$old_pid" ]] && kill -0 "$mpid" 2>/dev/null; then
				printf '%s\n' "$mpid"
				return 0
			fi
		fi
		wait_tick 0.2
	done
	echo "ERROR: timed out waiting for new MainPID on systemd --user unit ${unit} (old_pid=${old_pid:-none})" >&2
	return 1
}

read_rollback_meta() {
	local meta_path="$1" line="" k="" v=""
	local seen_eng=0 seen_lib=0 seen_dev=0 seen_inode=0 seen_pid=0 seen_boot=0 seen_ticks=0
	_RB_ENG=""
	_RB_LIB=""
	_RB_DEV=""
	_RB_INODE=""
	_RB_PID=""
	_RB_BOOT=""
	_RB_TICKS=""
	is_regular_readable_file "$meta_path" || return 1
	while IFS= read -r line || [[ -n "$line" ]]; do
		[[ -z "$line" ]] && continue
		[[ "$line" == *=* ]] || return 1
		k="${line%%=*}"
		v="${line#*=}"
		case "$k" in
			engine_sha256)
				(( seen_eng == 0 )) || return 1
				seen_eng=1
				_RB_ENG="$v"
				;;
			kernels_sha256)
				(( seen_lib == 0 )) || return 1
				seen_lib=1
				_RB_LIB="$v"
				;;
			kernels_dev)
				(( seen_dev == 0 )) || return 1
				seen_dev=1
				_RB_DEV="$v"
				;;
			kernels_inode)
				(( seen_inode == 0 )) || return 1
				seen_inode=1
				_RB_INODE="$v"
				;;
			live_pid)
				(( seen_pid == 0 )) || return 1
				seen_pid=1
				_RB_PID="$v"
				;;
			boot_id)
				(( seen_boot == 0 )) || return 1
				seen_boot=1
				_RB_BOOT="$v"
				;;
			start_ticks)
				(( seen_ticks == 0 )) || return 1
				seen_ticks=1
				_RB_TICKS="$v"
				;;
			*)
				return 1
				;;
		esac
	done < "$meta_path"
	(( seen_eng == 1 && seen_lib == 1 && seen_dev == 1 && seen_inode == 1 && seen_pid == 1 && seen_boot == 1 && seen_ticks == 1 )) || return 1
	[[ "${_RB_ENG}" =~ ^[0-9a-f]{64}$ ]] || return 1
	[[ "${_RB_LIB}" =~ ^[0-9a-f]{64}$ ]] || return 1
	[[ "${_RB_DEV}" =~ ^[0-9a-fA-F]+:[0-9a-fA-F]+$ ]] || return 1
	[[ "${_RB_INODE}" =~ ^[0-9]+$ ]] || return 1
	[[ "${_RB_PID}" =~ ^[0-9]+$ ]] || return 1
	[[ "${_RB_BOOT}" =~ ^[A-Za-z0-9-]+$ ]] || return 1
	[[ "${_RB_TICKS}" =~ ^[0-9]+$ ]] || return 1
}

verify_rollback_dir_files() {
	local rb_dir="$1" eng_s="" lib_s=""
	is_real_dir "$rb_dir" || return 1
	is_regular_readable_file "${rb_dir}/rollback.sha256" || return 1
	is_regular_readable_file "${rb_dir}/engine-synthesis" || return 1
	is_regular_readable_file "${rb_dir}/libes_kernels.so" || return 1
	read_rollback_meta "${rb_dir}/rollback.sha256" || return 1
	eng_s="$(sha256_file "${rb_dir}/engine-synthesis")" || return 1
	lib_s="$(sha256_file "${rb_dir}/libes_kernels.so")" || return 1
	[[ "$eng_s" == "$_RB_ENG" && "$lib_s" == "$_RB_LIB" ]]
}

rollback_prior_lib_identity_matches() {
	local map_dev="$1" map_inode="$2" live_pid="$3" live_boot="$4" live_ticks="$5"
	[[ "$_RB_PID" == "$live_pid" && "$_RB_BOOT" == "$live_boot" && "$_RB_TICKS" == "$live_ticks" ]] || return 1
	if [[ -n "$map_dev" && -n "$map_inode" && "$map_dev" != "00:00" && "$map_inode" != "0" ]]; then
		[[ "$_RB_DEV" == "$map_dev" && "$_RB_INODE" == "$map_inode" ]] || return 1
	fi
	return 0
}

swap_rollback_dir_atomic() {
	local stage_dir="$1" rb_dir="$2" bin_dir="$3" old_dir="" had_old=0
	sync "$stage_dir" || return 1
	# Note: if SIGKILL lands between moving rb_dir -> old_dir and stage_dir -> rb_dir,
	# recover by renaming ${bin_dir}/.rollback.old.* back to ${bin_dir}/.rollback.
	if [[ -e "$rb_dir" || -L "$rb_dir" ]]; then
		old_dir="$(mktemp -d "${bin_dir}/.rollback.old.XXXXXX")" || return 1
		if ! mv -T "$rb_dir" "$old_dir"; then
			rmdir "$old_dir" 2>/dev/null || :
			return 1
		fi
		had_old=1
	fi
	if ! mv -T "$stage_dir" "$rb_dir"; then
		if (( had_old == 1 )); then
			mv -T "$old_dir" "$rb_dir" 2>/dev/null || echo "ERROR: failed restoring prior ${rb_dir} from ${old_dir}" >&2
		fi
		return 1
	fi
	sync "$bin_dir" || return 1
	if (( had_old == 1 )); then
		rm -rf "$old_dir"
	fi
}
