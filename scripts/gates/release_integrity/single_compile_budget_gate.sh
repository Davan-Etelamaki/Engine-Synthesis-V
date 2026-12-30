#!/usr/bin/env bash
# single_compile_budget_gate.sh — Compliance gate enforcing SINGLE-COMPILE-NO-LOOPS:
#   1. .agents/hooks.json registers single_compile_hook.sh enabled on run_command.
#   2. single_compile_hook.sh exists, is executable, and passes live isolated simulation.
#   3. Policy files contain SINGLE-COMPILE-NO-LOOPS.
#   4. scripts/fast_verify.sh enforces <= 120s ceiling with zero retry/cache-warming loops.
# Pure Bash + jq + git + awk (zero dynamic interpreters; zero swallowed errors; zero bypass envs).
set -euo pipefail

GATE_TMP_PATHS=()
cleanup_gate_tmp() {
    local p=""
    for p in "${GATE_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then rm -rf "${p}"; fi
    done
}
on_gate_err() {
    local rc=$?
    echo "ERROR: ${BASH_SOURCE[0]}:${BASH_LINENO[0]}: unexpected failure (rc=${rc}): ${BASH_COMMAND}" >&2
    exit "${rc}"
}
trap on_gate_err ERR
trap cleanup_gate_tmp EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
GEMINI_MD="${GEMINI_MD_PATH:-${HOME}/.gemini/config/GEMINI.md}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --gemini-md)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --gemini-md requires path" >&2; exit 2; }
            GEMINI_MD="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            echo "Usage: single_compile_budget_gate.sh [--repo <path>] [--gemini-md <path>] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

fail() {
    echo "FAIL [single_compile_budget_gate:$1] $2" >&2
    return 1
}

scan_code_pattern() {
    local file="$1" pat="$2"
    awk -v pat="${pat}" '
        function strip_comments(line,    i, n, ch, sq, dq, prev, out) {
            n = length(line)
            sq = 0
            dq = 0
            out = ""
            for (i = 1; i <= n; i++) {
                ch = substr(line, i, 1)
                if (sq) {
                    out = out ch
                    if (ch == "\047") sq = 0
                    continue
                }
                if (dq) {
                    out = out ch
                    if (ch == "\\" && i < n) {
                        i++
                        out = out substr(line, i, 1)
                        continue
                    }
                    if (ch == "\"") dq = 0
                    continue
                }
                if (ch == "\\" && i < n) { out = out ch substr(line, i + 1, 1); i++; continue }
                prev = (i > 1) ? substr(line, i - 1, 1) : " "
                if (ch == "#" && prev ~ /[ \t;&|()]/) break
                if (ch == "\047") sq = 1
                else if (ch == "\"") dq = 1
                out = out ch
            }
            return out
        }
        { if (strip_comments($0) ~ pat) { hit = 1; exit 0 } }
        END { exit (hit ? 0 : 1) }
    ' "${file}"
}

check_hook_config() {
    local repo_abs="$1" hooks_json="$1/.agents/hooks.json" hooks_dir="$1/.agents" rc=0
    command -v jq >/dev/null 2>&1 && command -v realpath >/dev/null 2>&1 || { fail hook "jq and realpath required"; return 1; }
    [[ -f "${hooks_json}" ]] || { fail hook "missing ${hooks_json}"; return 1; }
    jq empty "${hooks_json}" 2>/dev/null || rc=$?
    [[ "${rc}" -eq 0 ]] || { fail hook "invalid JSON in ${hooks_json}"; return 1; }
    rc=0
    jq -e '
      def matches_tool($t): (.matcher // "") as $m | ($m == "*" or $m == "" or ($t | test("^(" + $m + ")$")));
      def valid_h: (.type == "command") and (.timeout | type == "number" and . > 0 and . <= 5) and
        (.command | type == "string" and length > 0) and
        ((.command | test("[ \t\r\n;|&$`<>()\u0027\"\\\\*?\\[\\]{}!]")) | not);
      (."orchestrator-readonly" | type == "object" and .enabled == true) and
      (."single-compile-no-loops" | type == "object" and .enabled == true) and
      (."single-compile-no-loops".PreToolUse | type == "array" and length > 0) and
      (all(."single-compile-no-loops".PreToolUse[]; (.hooks | type == "array" and length > 0) and all(.hooks[]; valid_h))) and
      (any(."single-compile-no-loops".PreToolUse[]; matches_tool("run_command")))
    ' "${hooks_json}" >/dev/null 2>&1 || rc=$?
    [[ "${rc}" -eq 0 ]] || { fail hook "invalid single-compile-no-loops or orchestrator-readonly config"; return 1; }
    local expected_hook="${repo_abs}/scripts/gates/release_integrity/single_compile_hook.sh"
    [[ ! -L "${expected_hook}" && -f "${expected_hook}" && -x "${expected_hook}" ]] || { fail hook "hook missing/symlink/non-exec: ${expected_hook}"; return 1; }
    local cmds="" cmd_line="" resolved="" canon="" seen=0
    rc=0
    cmds="$(jq -r '."single-compile-no-loops".PreToolUse[] | .hooks[] | .command' "${hooks_json}")" || rc=$?
    [[ "${rc}" -eq 0 && -n "${cmds}" ]] || { fail hook "empty command list"; return 1; }
    while IFS= read -r cmd_line || [[ -n "${cmd_line}" ]]; do
        [[ -n "${cmd_line}" ]] || continue
        seen=$((seen + 1))
        [[ "${cmd_line}" != /home/* && "${cmd_line}" != /Users/* ]] || { fail hook "hardcoded personal path: ${cmd_line}"; return 1; }
        resolved="${cmd_line}"
        [[ "${resolved}" != /* ]] && resolved="${hooks_dir}/${cmd_line}"
        [[ ! -L "${resolved}" ]] || { fail hook "symlinked hook target: ${resolved}"; return 1; }
        rc=0
        canon="$(realpath -m -- "${resolved}" 2>/dev/null)" || rc=$?
        [[ "${rc}" -eq 0 && "${canon}" == "${expected_hook}" ]] || { fail hook "unexpected hook target '${canon}'"; return 1; }
    done <<< "${cmds}"
    [[ "${seen}" -gt 0 ]] || { fail hook "no handlers configured"; return 1; }
}

sim_expect() {
    local sim_repo="$1" sim_state="$2" hook_bin="$3" cmd="$4" want="$5" label="$6" payload="" out="" dec=""
    payload="$(jq -cn --arg cid "sim-conv" --arg cwd "${sim_repo}" --arg cmd "${cmd}" \
        '{conversationId:$cid,cwd:$cwd,toolCall:{name:"run_command",args:{CommandLine:$cmd}}}')" || return 1
    out="$(ESV_SINGLE_COMPILE_STATE_DIR="${sim_state}" bash "${hook_bin}" <<< "${payload}")" || { fail sim "${label}: hook failed"; return 1; }
    dec="$(jq -r '.decision // ""' <<< "${out}")"
    [[ "${dec}" == "${want}" ]] || { fail sim "${label}: expected ${want}, got ${out}"; return 1; }
}

run_hook_sim() {
    local repo_abs="$1"
    local hook_bin="${repo_abs}/scripts/gates/release_integrity/single_compile_hook.sh"
    local skip_rc=0 _sk='SK''IP_'
    scan_code_pattern "${hook_bin}" "(^|[^A-Za-z0-9_])${_sk}[A-Z0-9_]+" || skip_rc=$?
    [[ "${skip_rc}" -ne 0 ]] || { fail sim "forbidden bypass flag in ${hook_bin}"; return 1; }
    [[ "${skip_rc}" -eq 1 ]] || { fail sim "scan error (rc=${skip_rc}) on ${hook_bin}"; return 1; }
    local sim_root="" sim_repo="" sim_state="" hdoc_cmd=""
    sim_root="$(mktemp -d)"
    GATE_TMP_PATHS+=("${sim_root}")
    sim_repo="${sim_root}/repo"
    sim_state="${sim_root}/state"
    mkdir -p "${sim_repo}/src"
    printf 'module main\npub fn f() int { return 1 }\n' > "${sim_repo}/src/a.v"
    git -C "${sim_repo}" init -q
    git -C "${sim_repo}" config user.name "Gate Sim"
    git -C "${sim_repo}" config user.email "gate@example.org"
    git -C "${sim_repo}" add src/a.v
    git -C "${sim_repo}" commit -q -m "sim init"
    hdoc_cmd=$'cat <<EOF > /tmp/note.md\nmake build\nfast_verify.sh\nEOF'
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "allow" "(a) 1st state A" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "deny" "(b) 2nd state A" || return 1
    touch "${sim_repo}/src/a.v"
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "deny" "(t1) touch stays denied" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'git status --porcelain' "allow" "(d) non-compile" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'ssh user@host "make build"' "allow" "(f1) ssh remote" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash deploy_remote_prod.sh' "allow" "(f2) deploy_remote_prod" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'echo "$(date) fast_verify.sh"' "allow" "(f3) balanced subst" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" "${hdoc_cmd}" "allow" "(f4) heredoc body" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --self-test' "allow" "(f5) self-test exempt" || return 1
    printf 'module main\npub fn f() int { return 2 }\n' > "${sim_repo}/src/a.v"
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "allow" "(c) 1st state B" || return 1
    git -C "${sim_repo}" add src/a.v
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "deny" "(t2) git add stays denied" || return 1
    printf 'module main\npub fn u() int { return 1 }\n' > "${sim_repo}/src/u.v"
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "allow" "(u1) untracked add" || return 1
    printf 'module main\npub fn u() int { return 2 }\n' > "${sim_repo}/src/u.v"
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "allow" "(u2) untracked edit" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'make CUDA_ARCH=sm_89 build' "allow" "(m1) make sm_89" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'make CUDA_ARCH=sm_120 build' "allow" "(m2) make sm_120" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'make CUDA_ARCH=sm_89 build' "deny" "(m3) 2nd make sm_89" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'make build && make build' "deny" "(dup) duplicate in one cmd" || return 1
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'rm -rf /tmp/esv_single_compile_budget_1000' "deny" "(tamper) state dir rm" || return 1
    local slot_k=""
    for slot_k in "${sim_state}"/slot_*.json; do
        printf '{}' > "${slot_k}"
        break
    done
    sim_expect "${sim_repo}" "${sim_state}" "${hook_bin}" 'bash scripts/fast_verify.sh --required --build' "deny" "(corrupt) slot schema" || return 1
}

check_policy_marker() {
    local repo_abs="$1" gemini_md="$2" f="" grc=0
    local -a targets=("${repo_abs}/AGENTS.md" "${repo_abs}/.agents/rules/orchestrator-review.md" "${gemini_md}")
    for f in "${targets[@]}"; do
        [[ -f "${f}" ]] || { fail policy "missing policy file: ${f}"; return 1; }
        grc=0
        grep -Fq "SINGLE-COMPILE-NO-LOOPS" "${f}" || grc=$?
        [[ "${grc}" -eq 0 ]] || { fail policy "missing SINGLE-COMPILE-NO-LOOPS in ${f} (rc=${grc})"; return 1; }
    done
}

check_fast_verify_ceiling() {
    local fv="$1/scripts/fast_verify.sh" rc=0 loop_rc=0
    [[ -f "${fv}" ]] || { fail fast_verify "missing ${fv}"; return 1; }
    grep -Eq '^MAX_SEC=120$' "${fv}" || rc=$?
    [[ "${rc}" -eq 0 ]] || { fail fast_verify "MAX_SEC=120 default missing in ${fv}"; return 1; }
    rc=0
    grep -Fq '_fv_max_env_val > 120' "${fv}" || rc=$?
    [[ "${rc}" -eq 0 ]] || { fail fast_verify "env > 120 fail-closed ceiling guard missing in ${fv}"; return 1; }
    rc=0
    grep -Fq '_fv_max_arg_val > 120' "${fv}" || rc=$?
    [[ "${rc}" -eq 0 ]] || { fail fast_verify "arg > 120 fail-closed ceiling guard missing in ${fv}"; return 1; }
    scan_code_pattern "${fv}" '(for[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]+in.*(^|[^A-Za-z0-9_])(attempt|retry|warm)([^A-Za-z0-9_]|$)|while[[:space:]].*(^|[^A-Za-z0-9_])(retry|warm)([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])(retry_loop|max_retries|cache_warm_loop)([^A-Za-z0-9_]|$))' || loop_rc=$?
    [[ "${loop_rc}" -ne 0 ]] || { fail fast_verify "retry or cache-warming loop detected in ${fv}"; return 1; }
    [[ "${loop_rc}" -eq 1 ]] || { fail fast_verify "scan error (rc=${loop_rc}) on ${fv}"; return 1; }
}

run_gate() {
    local repo_abs=""
    repo_abs="$(cd "$1" && pwd -P)"
    check_hook_config "${repo_abs}" || return 1
    run_hook_sim "${repo_abs}" || return 1
    check_policy_marker "${repo_abs}" "$2" || return 1
    check_fast_verify_ceiling "${repo_abs}" || return 1
    echo "PASS [single_compile_budget_gate] hook=ok sim=ok policy=ok fast_verify_ceiling=120s"
}

assert_sabotage_red() {
    local gate_bin="$1" repo="$2" gem="$3" tag="$4" label="$5" out="" rc=0
    out="$(bash "${gate_bin}" --repo "${repo}" --gemini-md "${gem}" 2>&1)" || rc=$?
    if [[ "${rc}" -eq 0 || "${out}" != *"${tag}"* ]]; then
        echo "SELF-TEST FAIL: sabotage ${label} (rc=${rc}, expected '${tag}'): ${out}" >&2
        return 1
    fi
}

run_self_test() {
    local tmp_dir="" fx="" fx_gem="" gate_bin="${BASH_SOURCE[0]}" sab=""
    tmp_dir="$(mktemp -d)"
    GATE_TMP_PATHS+=("${tmp_dir}")
    fx="${tmp_dir}/clean"
    fx_gem="${tmp_dir}/GEMINI.md"
    mkdir -p "${fx}/.agents/rules" "${fx}/scripts/gates/release_integrity"
    cp "${DEFAULT_REPO_ROOT}/.agents/hooks.json" "${fx}/.agents/hooks.json"
    cp "${DEFAULT_REPO_ROOT}/scripts/gates/release_integrity/single_compile_hook.sh" "${fx}/scripts/gates/release_integrity/single_compile_hook.sh"
    chmod +x "${fx}/scripts/gates/release_integrity/single_compile_hook.sh"
    cp "${DEFAULT_REPO_ROOT}/AGENTS.md" "${fx}/AGENTS.md"
    cp "${DEFAULT_REPO_ROOT}/.agents/rules/orchestrator-review.md" "${fx}/.agents/rules/orchestrator-review.md"
    cp "${DEFAULT_REPO_ROOT}/scripts/fast_verify.sh" "${fx}/scripts/fast_verify.sh"
    printf 'SINGLE-COMPILE-NO-LOOPS\n' > "${fx_gem}"
    bash "${gate_bin}" --repo "${fx}" --gemini-md "${fx_gem}" >/dev/null 2>&1 || { echo "SELF-TEST FAIL: positive GREEN fixture failed" >&2; return 1; }

    local htag="FAIL [single_compile_budget_gate:hook]" stag="FAIL [single_compile_budget_gate:sim]"
    local ptag="FAIL [single_compile_budget_gate:policy]" ftag="FAIL [single_compile_budget_gate:fast_verify]"

    sab="${tmp_dir}/s_noh"; cp -r "${fx}" "${sab}"; jq 'del(."single-compile-no-loops")' "${fx}/.agents/hooks.json" > "${sab}/.agents/hooks.json"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "missing hook entry"
    sab="${tmp_dir}/s_oro"; cp -r "${fx}" "${sab}"; jq 'del(."orchestrator-readonly")' "${fx}/.agents/hooks.json" > "${sab}/.agents/hooks.json"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "missing orchestrator-readonly"
    sab="${tmp_dir}/s_ord"; cp -r "${fx}" "${sab}"; jq '."orchestrator-readonly".enabled = false' "${fx}/.agents/hooks.json" > "${sab}/.agents/hooks.json"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "disabled orchestrator-readonly"
    sab="${tmp_dir}/s_sym"; cp -r "${fx}" "${sab}"; rm -f "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    ln -s /bin/true "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "symlinked hook"
    sab="${tmp_dir}/s_nox"; cp -r "${fx}" "${sab}"; chmod -x "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "non-exec hook"
    sab="${tmp_dir}/s_to"; cp -r "${fx}" "${sab}"; jq '."single-compile-no-loops".PreToolUse[0].hooks[0].timeout = 6' "${fx}/.agents/hooks.json" > "${sab}/.agents/hooks.json"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "timeout > 5"
    sab="${tmp_dir}/s_mat"; cp -r "${fx}" "${sab}"; jq '."single-compile-no-loops".PreToolUse[0].matcher = "read_file"' "${fx}/.agents/hooks.json" > "${sab}/.agents/hooks.json"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${htag}" "wrong matcher"
    sab="${tmp_dir}/s_all"; cp -r "${fx}" "${sab}"
    printf '#!/usr/bin/env bash\necho '\''{"decision":"allow"}'\''\nexit 0\n' > "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    chmod +x "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${stag}" "always-allow hook"
    sab="${tmp_dir}/s_skp"; cp -r "${fx}" "${sab}"
    printf '\n%sTEST=1\n' 'SK''IP_' >> "${sab}/scripts/gates/release_integrity/single_compile_hook.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${stag}" "bypass flag in hook"
    sab="${tmp_dir}/s_pol"; cp -r "${fx}" "${sab}"; printf '# empty\n' > "${sab}/AGENTS.md"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${ptag}" "missing AGENTS.md marker"
    sab="${tmp_dir}/s_gem"; printf '# empty\n' > "${sab}"
    assert_sabotage_red "${gate_bin}" "${fx}" "${sab}" "${ptag}" "missing GEMINI.md marker"
    assert_sabotage_red "${gate_bin}" "${fx}" "${tmp_dir}/absent_GEMINI.md" "${ptag}" "missing explicit --gemini-md"
    sab="${tmp_dir}/s_max"; cp -r "${fx}" "${sab}"; sed -i 's/^MAX_SEC=120$/MAX_SEC=121/' "${sab}/scripts/fast_verify.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${ftag}" "MAX_SEC=121"
    sab="${tmp_dir}/s_ret"; cp -r "${fx}" "${sab}"
    printf '\nfor attempt in 1 2 3; do echo "$attempt"; done\n' >> "${sab}/scripts/fast_verify.sh"
    assert_sabotage_red "${gate_bin}" "${sab}" "${fx_gem}" "${ftag}" "retry loop"
    echo "=== single_compile_budget_gate.sh --self-test ==="
    echo "  [PASS] Positive GREEN + hook sim (ssh, deploy_remote_prod, balanced \$(date), heredoc, self-test, touch/git-add, untracked, CUDA_ARCH sm_89/sm_120, dup, tamper, corrupt slot)"
    echo "  [PASS] Sabotage RED (14 checks: hook config, orchestrator-readonly, symlink/non-exec, timeout>5, matcher, always-allow, bypass env, policy/gemini, MAX_SEC=121, retry loop)"
    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi
run_gate "${REPO_ROOT}" "${GEMINI_MD}"
