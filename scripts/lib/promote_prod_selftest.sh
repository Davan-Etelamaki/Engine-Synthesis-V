# Offline self-test suite for scripts/promote_prod.sh.
# Sourced by scripts/promote_prod.sh when invoked with --self-test (do not execute directly).

promote_selftest_bin() {
	if [[ -n "${PROMOTE_SCRIPT:-}" ]]; then
		printf '%s\n' "$PROMOTE_SCRIPT"
	else
		printf '%s\n' "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/promote_prod.sh"
	fi
}

assert_swap_refused() {
	local repo="$1" expect_msg="$2" label="$3" err_f="${1}/.selftest_err" promote_bin=""
	promote_bin="$(promote_selftest_bin)"
	if bash "$promote_bin" --repo "$repo" --swap --wk-sock "${repo}/nonexistent.sock" >/dev/null 2>"$err_f"; then
		printf '[FAIL] self-test %s unexpectedly passed\n' "$label" >&2
		return 1
	fi
	if ! grep -qF -- "$expect_msg" "$err_f"; then
		printf '[FAIL] self-test %s failed for unexpected reason: %s\n' "$label" "$(cat "$err_f")" >&2
		return 1
	fi
	printf '[PASS] self-test %s\n' "$label"
}

write_hermetic_systemctl_show() {
	local dst="$1"
	cat > "$dst" <<'EOF'
#!/usr/bin/env bash
if [[ -n "${MOCK_SYSTEMCTL_LOG:-}" ]]; then
	printf '%s\n' "$*" >> "$MOCK_SYSTEMCTL_LOG"
fi
if [[ "${1:-}" != "--user" ]]; then
	exit 2
fi
cmd="${2:-}"
saw_sep=0
prop=""
unit=""
i=3
args=("$@")
while (( i <= $# )); do
	tok="${args[i-1]}"
	if [[ "$tok" == "--" ]]; then
		saw_sep=1
		unit="${args[i]:-}"
		break
	elif [[ "$tok" == "-p" ]]; then
		prop="${args[i]:-}"
		i=$((i + 2))
		continue
	fi
	i=$((i + 1))
done
if (( saw_sep != 1 )) || [[ -z "$unit" ]] || [[ "$unit" == *weight-keeper* ]]; then
	printf 'mock systemctl rejected missing -- or weight-keeper (%s)\n' "$*" >&2
	exit 9
fi
case "$cmd" in
	is-active)
		[[ "${MOCK_SYSTEMCTL_ACTIVE:-0}" == "1" ]] && exit 0 || exit 3
		;;
	show)
		if [[ "${MOCK_SYSTEMCTL_FAIL_SHOW:-0}" == "1" ]]; then
			printf 'Failed to connect to bus\n' >&2
			exit 1
		fi
		case "$prop" in
			LoadState) printf '%s\n' "${MOCK_SYSTEMCTL_LOAD:-not-found}" ;;
			MainPID) printf '%s\n' "${MOCK_SYSTEMCTL_PID:-0}" ;;
			*) exit 2 ;;
		esac
		exit 0
		;;
	restart)
		exit "${MOCK_SYSTEMCTL_RESTART_RC:-0}"
		;;
	*)
		exit 2
		;;
esac
EOF
	chmod +x "$dst"
}

run_self_test() {
	local pass_cnt=0 fail_cnt=0 rb_err="" lock_err="" id_err="" promote_bin="" orig_path="$PATH"
	promote_bin="$(promote_selftest_bin)"
	SELFTEST_TMP="$(mktemp -d /tmp/esv_promote_selftest_XXXXXX)"
	local tmp="$SELFTEST_TMP"
	SW_SOCK_PID=""
	trap 'if [[ -n "${SW_SOCK_PID:-}" ]]; then kill -TERM "$SW_SOCK_PID" 2>/dev/null || :; wait "$SW_SOCK_PID" 2>/dev/null || :; fi; [[ -n "${SELFTEST_TMP:-}" ]] && rm -rf "$SELFTEST_TMP"; cleanup_fds' EXIT
	mkdir -p "${tmp}/bin" "${tmp}/src" "${tmp}/kernels" "${tmp}/mock_bin"
	write_hermetic_systemctl_show "${tmp}/mock_bin/systemctl"
	export PATH="${tmp}/mock_bin:${orig_path}"
	export MOCK_SYSTEMCTL_LOAD="not-found" MOCK_SYSTEMCTL_ACTIVE="0" MOCK_SYSTEMCTL_PID="0"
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

	# {boot_id, start_ticks} identity verification.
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

	# Hermetic --check/--diff tests (isolated from host systemctl).
	local dry_out="" dry_rc=0
	if bash "$promote_bin" --repo "$tmp" --check --swap >/dev/null 2>&1; then
		printf '[FAIL] self-test --check --swap conflict unexpectedly succeeded\n' >&2
		fail_cnt=$((fail_cnt + 1))
	else
		printf '[PASS] self-test --check --swap refused conflicting flags\n'
		pass_cnt=$((pass_cnt + 1))
	fi
	dry_out="$(bash "$promote_bin" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 1 )) && grep -qF '[DRY-RUN] read-only promotion preview' <<< "$dry_out" && grep -qF '[FAIL] PID identity mismatch' <<< "$dry_out" && [[ ! -e "${tmp}/bin/.rollback" ]]; then
		printf '[PASS] self-test --check --diff failed closed (rc=1) on PID identity mismatch\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff mismatch test unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	rm -f "$PID_FILE" "$ID_FILE" "${tmp}/.build_gate.receipt"
	dry_rc=0
	dry_out="$(bash "$promote_bin" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 1 )) && grep -qF '[DIFF] missing receipt:' <<< "$dry_out"; then
		printf '[PASS] self-test --check --diff failed closed (rc=1) on missing receipt\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff missing receipt unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	stamp_receipt "$tmp" >/dev/null
	mkdir -p "${tmp}/scripts/gates/release_integrity"
	printf '#!/usr/bin/env bash\n[[ "$*" == *"--phase pre-swap"* ]] || { echo "missing --phase pre-swap: $*" >&2; exit 3; }\nexit 0\n' > "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh"
	chmod +x "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh"
	dry_rc=0
	dry_out="$(bash "$promote_bin" --repo "$tmp" --check --diff 2>&1)" || dry_rc=$?
	if (( dry_rc == 0 )) && grep -qF '[OK] dry-run check passed' <<< "$dry_out" && grep -qF 'engine_sha256=' <<< "$dry_out"; then
		printf '[PASS] self-test --check --diff passed (rc=0) on valid receipt\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check --diff valid receipt unexpected (rc=%d): %s\n' "$dry_rc" "$dry_out" >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# Unit allowlist / injection / empty / weight-keeper / missing-systemctl / inactive-unit guards.
	local bad_u_ok=1 u_case="" u_rc=0
	for u_case in "" "../bad.service" "-Hhost.service" "unrelated.service" "engine-synthesis-weight-keeper.service"; do
		u_rc=0
		( SYSTEMD_UNIT_SET=1; SYSTEMD_UNIT="$u_case"; detect_systemd_unit >/dev/null 2>&1 ) || u_rc=$?
		(( u_rc == 2 )) || bad_u_ok=0
	done
	if (( bad_u_ok == 1 )); then
		printf '[PASS] self-test validate_systemd_unit_name rejected empty/path/option/unrelated/weight-keeper units\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test validate_systemd_unit_name failed to reject invalid unit\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	local exp_rc=0
	MOCK_SYSTEMCTL_LOAD="not-found" MOCK_SYSTEMCTL_ACTIVE="0" bash "$promote_bin" --repo "$tmp" --check --systemd-unit engine-synthesis-prod.service >/dev/null 2>&1 || exp_rc=$?
	local inact_rc=0
	MOCK_SYSTEMCTL_LOAD="loaded" MOCK_SYSTEMCTL_ACTIVE="0" bash "$promote_bin" --repo "$tmp" --check --systemd-unit engine-synthesis-prod.service >/dev/null 2>&1 || inact_rc=$?
	local auto_inact_rc=0
	( export MOCK_SYSTEMCTL_LOAD="loaded" MOCK_SYSTEMCTL_ACTIVE="0"; SYSTEMD_UNIT_SET=0; detect_systemd_unit >/dev/null 2>&1 ) || auto_inact_rc=$?
	local bus_err_rc=0
	( export MOCK_SYSTEMCTL_FAIL_SHOW="1"; SYSTEMD_UNIT_SET=0; detect_systemd_unit >/dev/null 2>&1 ) || bus_err_rc=$?
	local no_sc_rc=0
	( PATH="${tmp}/empty_bin"; SYSTEMD_UNIT_SET=1; SYSTEMD_UNIT="engine-synthesis-prod.service"; detect_systemd_unit >/dev/null 2>&1 ) || no_sc_rc=$?
	if (( exp_rc != 0 && inact_rc != 0 && auto_inact_rc == 2 && bus_err_rc == 2 && no_sc_rc == 2 )); then
		printf '[PASS] self-test systemd --user refused missing/inactive/loaded-idle/bus-error/no-systemctl\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test systemd --user refusals failed (exp=%d inact=%d auto=%d bus=%d nosc=%d)\n' "$exp_rc" "$inact_rc" "$auto_inact_rc" "$bus_err_rc" "$no_sc_rc" >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# Rollback metadata validation (valid, malformed, duplicate key, unknown key, symlink).
	mkdir -p "${tmp}/bin/.rollback"
	cp -f "${tmp}/bin/engine-synthesis" "${tmp}/bin/.rollback/engine-synthesis"
	cp -f "${tmp}/bin/libes_kernels.so" "${tmp}/bin/.rollback/libes_kernels.so"
	local rb_eng_s="" rb_lib_s=""
	rb_eng_s="$(sha256_file "${tmp}/bin/engine-synthesis")"
	rb_lib_s="$(sha256_file "${tmp}/bin/libes_kernels.so")"
	local valid_meta=""
	valid_meta="$(printf 'engine_sha256=%s\nkernels_sha256=%s\nkernels_dev=103:02\nkernels_inode=42\nlive_pid=%s\nboot_id=%s\nstart_ticks=%s\n\n' "$rb_eng_s" "$rb_lib_s" "$$" "$my_bid" "$my_ticks")"
	printf '%s' "$valid_meta" > "${tmp}/bin/.rollback/rollback.sha256"
	if verify_rollback_dir_files "${tmp}/bin/.rollback"; then
		printf '[PASS] self-test verify_rollback_dir_files accepted valid 7-key metadata and artifacts\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test verify_rollback_dir_files rejected valid metadata\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	printf '%s\nengine_sha256=%s\n' "$valid_meta" "$rb_eng_s" > "${tmp}/bin/.rollback/dup.sha256"
	printf '%s\nextra_key=1\n' "$valid_meta" > "${tmp}/bin/.rollback/unk.sha256"
	ln -sf "${tmp}/bin/.rollback/rollback.sha256" "${tmp}/bin/.rollback/sym.sha256"
	if ! read_rollback_meta "${tmp}/bin/.rollback/dup.sha256" && ! read_rollback_meta "${tmp}/bin/.rollback/unk.sha256" && ! read_rollback_meta "${tmp}/bin/.rollback/sym.sha256"; then
		printf '[PASS] self-test read_rollback_meta rejected duplicate/unknown/symlink metadata\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test read_rollback_meta accepted invalid metadata\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# Real wait_for_systemd_main_pid timeout must fail closed when only old_pid is returned;
	# cmdline parser must allow --weight-keeper-sock while rejecting weight-keeper/cat/wrong-port/tag-colon.
	local mock_fifo="${tmp}/mock_eng.fifo" mock_eng_pid="" timeout_rc=0
	mkfifo "$mock_fifo"
	bash -c 'exec -a engine-synthesis bash -c "cat \"\$1\" >/dev/null" _ "$1" --weight-keeper-sock "$2" --port 8888' _ "$mock_fifo" "${tmp}/weight-keeper.sock" </dev/null &
	mock_eng_pid=$!
	(
		READY_TIMEOUT_TICKS=2
		export MOCK_SYSTEMCTL_LOAD="loaded" MOCK_SYSTEMCTL_ACTIVE="1" MOCK_SYSTEMCTL_PID="$mock_eng_pid"
		wait_for_systemd_main_pid "engine-synthesis-prod.service" "$mock_eng_pid" "8888" >/dev/null 2>&1
	) || timeout_rc=$?
	local good_mpid="" wrong_port_rc=0
	good_mpid="$(MOCK_SYSTEMCTL_PID="$mock_eng_pid" systemd_unit_main_pid "engine-synthesis-prod.service" "8888" 2>/dev/null)" || good_mpid=""
	MOCK_SYSTEMCTL_PID="$mock_eng_pid" systemd_unit_main_pid "engine-synthesis-prod.service" "9999" >/dev/null 2>&1 || wrong_port_rc=$?
	timeout -k 1 1 sh -c 'printf "done\n" > "$1"' _ "$mock_fifo" 2>/dev/null || :
	wait "$mock_eng_pid" || :
	local cmd_neg_ok=1 neg_fifo="" neg_pid="" w_i=0 _a0=""
	wait_neg_exec() {
		local wp="$1" want="$2"
		for (( w_i = 0; w_i < 20; w_i++ )); do
			if [[ -r "/proc/${wp}/cmdline" ]]; then
				IFS= read -r -d '' _a0 < "/proc/${wp}/cmdline" || _a0=""
				[[ "${_a0##*/}" == "$want" ]] && return 0
			fi
			wait_tick 0.02
		done
		return 1
	}
	neg_fifo="${tmp}/neg_cmd.fifo"
	mkfifo "$neg_fifo"
	bash -c 'exec -a weight-keeper bash -c "cat \"\$1\" >/dev/null" _ "$1" --port 8888' _ "$neg_fifo" </dev/null &
	neg_pid=$!
	wait_neg_exec "$neg_pid" "weight-keeper" || cmd_neg_ok=0
	verify_engine_pid_cmdline "$neg_pid" "8888" && cmd_neg_ok=0
	timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "$neg_fifo" 2>/dev/null || :
	wait "$neg_pid" || :
	bash -c 'exec -a cat bash -c "cat \"\$1\" >/dev/null" _ "$1" /tmp/engine-synthesis.log' _ "$neg_fifo" </dev/null &
	neg_pid=$!
	wait_neg_exec "$neg_pid" "cat" || cmd_neg_ok=0
	verify_engine_pid_cmdline "$neg_pid" "" && cmd_neg_ok=0
	timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "$neg_fifo" 2>/dev/null || :
	wait "$neg_pid" || :
	bash -c 'exec -a engine-synthesis bash -c "cat \"\$1\" >/dev/null" _ "$1" --port 9999 --extra foo:8888' _ "$neg_fifo" </dev/null &
	neg_pid=$!
	wait_neg_exec "$neg_pid" "engine-synthesis" || cmd_neg_ok=0
	verify_engine_pid_cmdline "$neg_pid" "8888" && cmd_neg_ok=0
	timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "$neg_fifo" 2>/dev/null || :
	wait "$neg_pid" || :
	bash -c 'exec -a engine-synthesis bash -c "cat \"\$1\" >/dev/null" _ "$1" --tag v1:2' _ "$neg_fifo" </dev/null &
	neg_pid=$!
	wait_neg_exec "$neg_pid" "engine-synthesis" || cmd_neg_ok=0
	verify_engine_pid_cmdline "$neg_pid" "2" 1 && cmd_neg_ok=0
	verify_engine_pid_cmdline "$neg_pid" "8888" 0 || cmd_neg_ok=0
	timeout -k 1 1 sh -c 'printf "x\n" > "$1"' _ "$neg_fifo" 2>/dev/null || :
	wait "$neg_pid" || :
	if (( timeout_rc == 1 && wrong_port_rc == 1 && cmd_neg_ok == 1 )) && [[ "$good_mpid" == "$mock_eng_pid" ]]; then
		printf '[PASS] self-test wait_for_systemd_main_pid timeout + NUL argv cmdline/port/weight-keeper-sock checks\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test wait_for_systemd_main_pid/cmdline check failed (timeout=%d wrong_port=%d neg=%d good=%s)\n' "$timeout_rc" "$wrong_port_rc" "$cmd_neg_ok" "$good_mpid" >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# reuse_prior_lib identity matching: requires dev/inode AND {pid,boot,ticks} when dev/inode non-zero.
	read_rollback_meta "${tmp}/bin/.rollback/rollback.sha256"
	if rollback_prior_lib_identity_matches "103:02" "42" "$$" "$my_bid" "$my_ticks" \
		&& ! rollback_prior_lib_identity_matches "103:02" "42" "999" "$my_bid" "$my_ticks" \
		&& ! rollback_prior_lib_identity_matches "103:02" "43" "$$" "$my_bid" "$my_ticks" \
		&& rollback_prior_lib_identity_matches "00:00" "0" "$$" "$my_bid" "$my_ticks" \
		&& ! rollback_prior_lib_identity_matches "00:00" "0" "$$" "$my_bid" "$((my_ticks + 1))"; then
		printf '[PASS] self-test rollback_prior_lib_identity_matches enforced dev/inode AND {pid,boot,ticks}\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test rollback_prior_lib_identity_matches failed\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# rollback_and_restart: refuses missing, tampered, and symlinked rollback dir/artifact without touching bin/.
	local bin_eng_before=""
	bin_eng_before="$(sha256_file "${tmp}/bin/engine-synthesis")"
	printf 'mutated_bin\n' > "${tmp}/bin/engine-synthesis"
	local mut_sha=""
	mut_sha="$(sha256_file "${tmp}/bin/engine-synthesis")"
	rm -f "${tmp}/bin/.rollback/rollback.sha256"
	local miss_rb_rc=0
	(
		ACTIVE_SYSTEMD_UNIT="engine-synthesis-prod.service"
		export MOCK_SYSTEMCTL_LOG="${tmp}/systemctl_bad.log"
		rollback_and_restart "$tmp" "111" "" "" >/dev/null 2>&1
	) || miss_rb_rc=$?
	printf 'engine_sha256=bad\nkernels_sha256=%s\n' "$rb_lib_s" > "${tmp}/bin/.rollback/rollback.sha256"
	local tamper_rb_rc=0
	(
		ACTIVE_SYSTEMD_UNIT="engine-synthesis-prod.service"
		export MOCK_SYSTEMCTL_LOG="${tmp}/systemctl_bad.log"
		rollback_and_restart "$tmp" "111" "" "" >/dev/null 2>&1
	) || tamper_rb_rc=$?
	mv "${tmp}/bin/.rollback" "${tmp}/bin/.rollback_real"
	ln -s "${tmp}/bin/.rollback_real" "${tmp}/bin/.rollback"
	printf '%s' "$valid_meta" > "${tmp}/bin/.rollback_real/rollback.sha256"
	local symdir_rb_rc=0
	(
		ACTIVE_SYSTEMD_UNIT="engine-synthesis-prod.service"
		export MOCK_SYSTEMCTL_LOG="${tmp}/systemctl_bad.log"
		rollback_and_restart "$tmp" "111" "" "" >/dev/null 2>&1
	) || symdir_rb_rc=$?
	rm -f "${tmp}/bin/.rollback"
	mv "${tmp}/bin/.rollback_real" "${tmp}/bin/.rollback"
	mv "${tmp}/bin/.rollback/engine-synthesis" "${tmp}/bin/.rollback/engine-synthesis.real"
	ln -s "${tmp}/bin/.rollback/engine-synthesis.real" "${tmp}/bin/.rollback/engine-synthesis"
	local symart_rb_rc=0
	(
		ACTIVE_SYSTEMD_UNIT="engine-synthesis-prod.service"
		export MOCK_SYSTEMCTL_LOG="${tmp}/systemctl_bad.log"
		rollback_and_restart "$tmp" "111" "" "" >/dev/null 2>&1
	) || symart_rb_rc=$?
	rm -f "${tmp}/bin/.rollback/engine-synthesis"
	mv "${tmp}/bin/.rollback/engine-synthesis.real" "${tmp}/bin/.rollback/engine-synthesis"
	local bin_after_refuse=""
	bin_after_refuse="$(sha256_file "${tmp}/bin/engine-synthesis")"
	if (( miss_rb_rc == 1 && tamper_rb_rc == 1 && symdir_rb_rc == 1 && symart_rb_rc == 1 )) && [[ ! -s "${tmp}/systemctl_bad.log" && "$bin_after_refuse" == "$mut_sha" ]]; then
		printf '[PASS] self-test rollback_and_restart refused missing/tampered/symlink dir+artifact leaving bin/ untouched\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test rollback_and_restart failed guards (miss=%d tamper=%d symdir=%d symart=%d)\n' "$miss_rb_rc" "$tamper_rb_rc" "$symdir_rb_rc" "$symart_rb_rc" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	printf '%s' "$valid_meta" > "${tmp}/bin/.rollback/rollback.sha256"
	if (
		ACTIVE_SYSTEMD_UNIT="engine-synthesis-prod.service"
		export MOCK_SYSTEMCTL_LOG="${tmp}/systemctl.log"
		wait_for_systemd_main_pid() { printf '%s\n' "222"; }
		wait_for_health() { return 0; }
		rollback_and_restart "$tmp" "111" "" "" >/dev/null 2>&1
	) && grep -qF "restart -- engine-synthesis-prod.service" "${tmp}/systemctl.log" && [[ "$(sha256_file "${tmp}/bin/engine-synthesis")" == "$bin_eng_before" ]]; then
		printf '[PASS] self-test rollback_and_restart verified metadata, restored bin/, and ran systemctl --user restart -- unit\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test rollback_and_restart did not restore bin/ and invoke systemctl --user restart -- unit\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# Transactional swap_rollback_dir_atomic: success swaps cleanly; failed second mv restores prior rollback dir.
	local stg="${tmp}/bin/.rollback.new.test"
	mkdir -p "$stg"
	printf 'stage_ok\n' > "${stg}/marker"
	if swap_rollback_dir_atomic "$stg" "${tmp}/bin/.rollback" "${tmp}/bin" && [[ -f "${tmp}/bin/.rollback/marker" && ! -e "$stg" ]]; then
		local fail_swap_rc=0
		(
			swap_rollback_dir_atomic "${tmp}/bin/.rollback.nonexistent" "${tmp}/bin/.rollback" "${tmp}/bin" >/dev/null 2>&1
		) || fail_swap_rc=$?
		if (( fail_swap_rc != 0 )) && [[ -f "${tmp}/bin/.rollback/marker" ]]; then
			printf '[PASS] self-test swap_rollback_dir_atomic swapped cleanly & restored prior dir on failure\n'
			pass_cnt=$((pass_cnt + 1))
		else
			printf '[FAIL] self-test swap_rollback_dir_atomic did not restore prior dir on failure (rc=%d)\n' "$fail_swap_rc" >&2
			fail_cnt=$((fail_cnt + 1))
		fi
	else
		printf '[FAIL] self-test swap_rollback_dir_atomic failed\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi

	# Hermetic do_swap execution tests: pre-swap gate, --url <URL> --all, ESV_API_KEY->API_KEY env,
	# rollback on e2e exit 1, latest_e2e_receipt.json removal + rollback on Xid increase, missing verifier.
	local pre_swap_log="${tmp}/pre_swap_calls.log" swap_log="${tmp}/swap_calls.log" wk_sock="${tmp}/wk_test.sock"
	local sw_rc=0 miss_arg_rc=0
	cat > "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh" <<EOF
#!/usr/bin/env bash
printf 'RISK:%s\n' "\$*" >> "${pre_swap_log}"
[[ "\$*" == *"--phase pre-swap"* ]] || exit 3
exit 0
EOF
	chmod +x "${tmp}/scripts/gates/release_integrity/release_risk_gate.sh"
	if bash "$promote_bin" --repo "$tmp" --check >/dev/null 2>&1 && grep -qF -- '--phase pre-swap' "$pre_swap_log"; then
		printf '[PASS] self-test --check passed --phase pre-swap to release_risk_gate.sh\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test --check did not pass --phase pre-swap to release_risk_gate.sh\n' >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	bash "$promote_bin" --repo >/dev/null 2>&1 || miss_arg_rc=$?
	if (( miss_arg_rc == 2 )); then
		printf '[PASS] self-test missing value for --repo exited rc=2\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test missing value for --repo returned rc=%d (expected 2)\n' "$miss_arg_rc" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	miss_arg_rc=0
	bash "$promote_bin" --verifier-mode bogus --check --repo "$tmp" >/dev/null 2>&1 || miss_arg_rc=$?
	if (( miss_arg_rc == 2 )); then
		printf '[PASS] self-test invalid --verifier-mode exited rc=2\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test invalid --verifier-mode returned rc=%d (expected 2)\n' "$miss_arg_rc" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	cat > "${tmp}/scripts/e2e_verify.sh" <<EOF
#!/usr/bin/env bash
printf 'E2E:%s|API_KEY=%s\n' "\$*" "\${API_KEY:-}" >> "${swap_log}"
exit "\${MOCK_E2E_RC:-0}"
EOF
	chmod +x "${tmp}/scripts/e2e_verify.sh"
	mkdir -p "${tmp}/.reviews"
	if ! command -v socat >/dev/null 2>&1; then
		printf '[FAIL] self-test requires socat to create a hermetic UNIX socket for do_swap tests\n' >&2
		fail_cnt=$((fail_cnt + 1))
		export PATH="$orig_path"
		printf '=== promote_prod.sh self-test summary: PASS=%d FAIL=%d ===\n' "$pass_cnt" "$fail_cnt"
		return 1
	fi
	socat -t 10 UNIX-LISTEN:"${wk_sock}",fork EXEC:/bin/cat >/dev/null 2>&1 &
	SW_SOCK_PID=$!
	local sw_w=0
	for (( sw_w = 0; sw_w < 20; sw_w++ )); do
		[[ -S "$wk_sock" ]] && break
		wait_tick 0.05
	done
	run_mock_swap() {
		local e2e_rc="$1" xid_b="$2" xid_a="$3" vmode="${4:-all}"
		(
			export MOCK_E2E_RC="$e2e_rc" ESV_API_KEY="test-secret-key" API_KEY=""
			URL="http://127.0.0.1:18888"
			WK_SOCK="$wk_sock"
			VERIFIER_MODE="$vmode"
			LOCK_FILE="${tmp}/bin/.promote_swap.lock"
			ACTIVE_SYSTEMD_UNIT=""
			local xid_state="${tmp}/.xid_call"
			: > "$xid_state"
			find_live_engine_pid() { printf '%s\n' "$$"; }
			snapshot_live_for_rollback() { printf 'SNAP\n' >> "$swap_log"; }
			stop_engine_pid() { printf 'STOP\n' >> "$swap_log"; }
			launch_engine() { printf 'LAUNCH\n' >> "$swap_log"; printf '%s\n' "$$"; }
			wait_for_health() { return 0; }
			rollback_and_restart() { printf 'ROLLBACK\n' >> "$swap_log"; }
			snapshot_dmesg_xids() {
				if [[ ! -s "$xid_state" ]]; then printf '1\n' > "$xid_state"; printf '%s\n' "$xid_b"; else printf '%s\n' "$xid_a"; fi
			}
			do_swap "$tmp" >/dev/null 2>&1
		)
	}
	: > "$swap_log"
	if run_mock_swap 0 0 0 \
		&& grep -qF "E2E:--url http://127.0.0.1:18888 --all|API_KEY=test-secret-key" "$swap_log" \
		&& ! grep -qF "ROLLBACK" "$swap_log"; then
		printf '[PASS] self-test do_swap happy path ran --url <URL> --all with ESV_API_KEY->API_KEY env\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test do_swap happy path failed: %s\n' "$(cat "$swap_log")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	: > "$swap_log"
	sw_rc=0
	run_mock_swap 1 0 0 || sw_rc=$?
	if (( sw_rc != 0 )) && grep -qF "ROLLBACK" "$swap_log"; then
		printf '[PASS] self-test do_swap rolled back on e2e_verify.sh exit 1\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test do_swap e2e failure did not roll back (rc=%d): %s\n' "$sw_rc" "$(cat "$swap_log")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	: > "$swap_log"
	printf '{"verdict":"GREEN"}\n' > "${tmp}/.reviews/latest_e2e_receipt.json"
	sw_rc=0
	run_mock_swap 0 2 5 || sw_rc=$?
	if (( sw_rc != 0 )) && [[ ! -e "${tmp}/.reviews/latest_e2e_receipt.json" ]] && grep -qF "ROLLBACK" "$swap_log"; then
		printf '[PASS] self-test do_swap removed latest_e2e_receipt.json and rolled back on new Xids\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test do_swap Xid path failed (rc=%d, receipt=%d): %s\n' "$sw_rc" "$([[ -e "${tmp}/.reviews/latest_e2e_receipt.json" ]] && echo 1 || echo 0)" "$(cat "$swap_log")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	: > "$swap_log"
	printf '{"verdict":"GREEN"}\n' > "${tmp}/.reviews/latest_e2e_receipt.json"
	printf '{"verdict":"GREEN"}\n' > "${tmp}/.reviews/latest_e2e_prod_matrix_receipt.json"
	sw_rc=0
	run_mock_swap 0 2 5 "prod-matrix" || sw_rc=$?
	if (( sw_rc != 0 )) && [[ ! -e "${tmp}/.reviews/latest_e2e_prod_matrix_receipt.json" && -f "${tmp}/.reviews/latest_e2e_receipt.json" ]] && grep -qF "ROLLBACK" "$swap_log"; then
		printf '[PASS] self-test do_swap prod-matrix removed only prod-matrix receipt and rolled back on new Xids\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test do_swap prod-matrix Xid path failed (rc=%d): %s\n' "$sw_rc" "$(cat "$swap_log")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	rm -f "${tmp}/.reviews/latest_e2e_receipt.json"
	: > "$swap_log"
	rm -f "${tmp}/scripts/e2e_verify.sh"
	sw_rc=0
	run_mock_swap 0 0 0 || sw_rc=$?
	if (( sw_rc != 0 )) && grep -qF "ROLLBACK" "$swap_log"; then
		printf '[PASS] self-test do_swap failed closed and rolled back on missing repo e2e_verify.sh\n'
		pass_cnt=$((pass_cnt + 1))
	else
		printf '[FAIL] self-test do_swap missing verifier did not roll back (rc=%d): %s\n' "$sw_rc" "$(cat "$swap_log")" >&2
		fail_cnt=$((fail_cnt + 1))
	fi
	kill -TERM "$SW_SOCK_PID" 2>/dev/null || :
	wait "$SW_SOCK_PID" 2>/dev/null || :
	SW_SOCK_PID=""

	export PATH="$orig_path"
	printf '=== promote_prod.sh self-test summary: PASS=%d FAIL=%d ===\n' "$pass_cnt" "$fail_cnt"
	(( fail_cnt == 0 ))
}
